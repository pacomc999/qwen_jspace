"""Fit a Jacobian lens where layers may have different widths.

This is Anthropic's estimator from jlens/fitting.py, generalised in one way:
each J_l is [d_target, d_source_l] instead of a square [d_model, d_model].
Normal models (one residual stream of the same width everywhere) give exactly
the same result as jlens.fit. Qwen 4 needs the general form: inside the model
each layer carries 4 parallel "hyper-connection" streams (4 x 2048 = 8192
numbers), while the final layer that feeds the output is 2048 wide.

Estimator, per prompt: one forward pass on the prompt copied dim_batch times,
then ceil(d_target / dim_batch) backward passes. Backward pass k puts a one-hot
"which output direction" marker at every valid position at once, so it yields
dim_batch rows of J_l for every source layer l in one go. Rows are averaged
over the valid source positions, then over prompts.

Adapted from jlens/fitting.py, Copyright 2026 Anthropic PBC, Apache License 2.0.
What we changed: see THIRD_PARTY.md.
"""

import csv
import json
import math
import os
import time

import torch

from jlens.fitting import valid_position_mask
from jlens.hooks import ActivationRecorder
from jlens.lens import JacobianLens


class SumsPartlyUpdated(RuntimeError):
    """A prompt failed halfway after adding some rows into the running sums.

    The sums in memory are then wrong, so the run must stop (never save them).
    The checkpoint on disk still holds the last complete prompt, so a restart
    resumes safely. A RuntimeError on purpose: fit() skips ValueErrors
    (too-short prompts), and this one must never be skipped.
    """


def jacobian_for_prompt(model, prompt, source_layers, target_layer, dim_batch, max_seq_len,
                        max_passes=None, add_to=None):
    """All J_l for one prompt. Returns ({layer: [d_target, d_source] tensor}, seq_len).

    max_passes: stop early after this many backward passes (speed probes only:
    the remaining rows of J stay zero).
    add_to: running sums {layer: tensor} (may start empty). If given, each
    pass adds its rows straight into these sums instead of filling a separate
    table for this prompt, so one full copy of all J_l less sits in memory
    (2.7 GB for Qwen 4). The sums are returned. Same numbers either way.
    """
    input_ids = model.encode(prompt, max_length=max_seq_len)
    seq_len = input_ids.shape[1]
    # Raises ValueError for a too-short prompt, before anything is changed
    valid = valid_position_mask(seq_len).nonzero(as_tuple=True)[0]

    recorder = ActivationRecorder(
        model.layers, at=[*source_layers, target_layer], start_graph_at=min(source_layers)
    )
    with recorder, torch.enable_grad():
        # --- One forward pass; its graph is reused by every backward pass ---
        model.forward(input_ids.expand(dim_batch, -1))
        target = recorder.activations[target_layer]
        sources = [recorder.activations[layer] for layer in source_layers]
        d_target = target.shape[-1]

        # --- Where the rows go: a fresh table, or straight into the running sums ---
        if add_to is None:
            jacobians = {}
        else:
            jacobians = add_to
        for layer in source_layers:
            if layer not in jacobians:  # fresh table, or the very first prompt
                jacobians[layer] = torch.zeros(d_target, recorder.activations[layer].shape[-1])

        # --- Backward passes: each fills dim_batch rows of every J_l ---
        n_passes = math.ceil(d_target / dim_batch)
        if max_passes is not None:
            n_passes = min(n_passes, max_passes)
        batch = torch.arange(dim_batch)
        cotangent = torch.zeros_like(target)
        rows_added = False
        try:
            for pass_idx, row_start in enumerate(range(0, n_passes * dim_batch, dim_batch)):
                n_rows = min(dim_batch, d_target - row_start)
                cotangent.zero_()
                cotangent[batch[:n_rows, None], valid[None, :], row_start + batch[:n_rows, None]] = 1.0
                grads = torch.autograd.grad(
                    target, sources, grad_outputs=cotangent, retain_graph=pass_idx < n_passes - 1
                )
                for layer, grad in zip(source_layers, grads):
                    rows = grad[:n_rows, valid, :].float().mean(dim=1)
                    if add_to is None:
                        jacobians[layer][row_start : row_start + n_rows] = rows
                    else:
                        jacobians[layer][row_start : row_start + n_rows] += rows
                        rows_added = True
                _report_progress(pass_idx, n_passes)
        except BaseException as error:
            # Half-added sums must never be saved: stop the run with a clear error
            if rows_added:
                raise SumsPartlyUpdated(
                    "prompt failed after its rows were added to the running sums; "
                    "restart the job to resume from the last checkpoint"
                ) from error
            raise
    return jacobians, seq_len


_pass_clock = {"start": None}


def _report_progress(pass_idx, n_passes, every=16):
    """Every few backward passes, print the speed (useful for slow models)."""
    if pass_idx == 0:
        _pass_clock["start"] = time.time()
    if (pass_idx + 1) % every == 0 or pass_idx == n_passes - 1:
        per_pass = (time.time() - _pass_clock["start"]) / (pass_idx + 1)
        left_min = per_pass * (n_passes - pass_idx - 1) / 60
        print(f"  pass {pass_idx + 1}/{n_passes}: {per_pass:.1f}s per pass, {left_min:.0f} min left for this prompt", flush=True)


def _save_checkpoint(path, state):
    """Write to a temp file first, so a crash never leaves half a checkpoint."""
    tmp_path = f"{path}.tmp"
    torch.save(state, tmp_path)
    _flush_and_drop_cache(tmp_path)
    os.replace(tmp_path, path)


def _flush_and_drop_cache(path):
    """Make sure the file is really on disk, then let Linux forget its copy in RAM.

    Linux keeps recently written files cached in memory, and in a cluster job that
    cache counts against the job's memory limit (the checkpoint is 2.7 GB).
    fsync = wait until the bytes are on disk; posix_fadvise(DONTNEED) = the
    cached copy may be dropped. Only ever a hint: if it fails, the file is
    still fine, so we print a note and carry on. (Windows has no fadvise.)
    Nothing in here may ever stop the fit: every step is inside the try.
    """
    fd = None
    try:
        fd = os.open(path, os.O_RDWR)
        os.fsync(fd)
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError as error:
        print(f"  note: could not flush or drop the file cache ({error})", flush=True)
    finally:
        if fd is not None:
            os.close(fd)


def fit(model, prompts, out_dir, source_layers=None, dim_batch=8, max_seq_len=128,
        deadline=None):
    """Average J_l over prompts. Resumes from out_dir/checkpoint.pt if present.

    deadline: a time.time() value. Before each prompt, if the previous prompt's
    duration would run past it, stop early (the checkpoint keeps the work; for
    chains of short cluster jobs). out_dir/progress.json says how far it got.

    Progress goes to out_dir/timing.csv (one row per prompt) so we can see
    the speed of a running job and estimate the time left.
    """
    target_layer = model.n_layers - 1
    if source_layers is None:
        source_layers = list(range(target_layer))
    checkpoint_path = os.path.join(out_dir, "checkpoint.pt")
    timing_path = os.path.join(out_dir, "timing.csv")

    # --- Start fresh or resume ---
    if os.path.exists(checkpoint_path):
        state = torch.load(checkpoint_path, weights_only=True)
        print(f"Resuming after {state['next_idx']} prompts", flush=True)
    else:
        state = {"sums": None, "n_done": 0, "next_idx": 0, "source_layers": source_layers}
    if state["source_layers"] != source_layers:
        raise ValueError("checkpoint was made with different layers; delete it or match --layers")

    # --- Main loop over prompts ---
    last_seconds = None
    for idx in range(state["next_idx"], len(prompts)):
        if deadline and last_seconds and time.time() + 1.1 * last_seconds > deadline:
            print(f"stopping before prompt {idx + 1}: not enough time left in this job", flush=True)
            break
        started = time.time()
        if state["sums"] is None:
            state["sums"] = {}
        try:
            # Adds this prompt's Jacobians straight into the running sums
            _, seq_len = jacobian_for_prompt(
                model, prompts[idx], source_layers, target_layer, dim_batch, max_seq_len,
                add_to=state["sums"],
            )
        except ValueError as error:  # prompt too short (raised before any sum changed)
            print(f"skipping prompt {idx}: {error}", flush=True)
            state["next_idx"] = idx + 1
            continue
        state["n_done"] += 1
        state["next_idx"] = idx + 1
        _save_checkpoint(checkpoint_path, state)

        # Log speed: one CSV row per prompt
        seconds = last_seconds = time.time() - started
        with open(timing_path, "a", newline="") as f:
            csv.writer(f).writerow([idx, seq_len, round(seconds, 1), time.strftime("%Y-%m-%d %H:%M:%S")])
        print(f"prompt {idx + 1}/{len(prompts)} seq_len={seq_len} {seconds:.0f}s", flush=True)

    # --- How far we got (read by fit_lens.py and the cluster job) ---
    with open(os.path.join(out_dir, "progress.json"), "w") as f:
        json.dump({"next_idx": state["next_idx"], "n_done": state["n_done"],
                   "n_prompts": len(prompts),
                   "complete": state["next_idx"] >= len(prompts)}, f)

    # --- Mean over prompts = the lens ---
    if state["n_done"] == 0:
        raise ValueError("no prompts were long enough")
    means = {layer: total / state["n_done"] for layer, total in state["sums"].items()}
    return JacobianLens(jacobians=means, n_prompts=state["n_done"], d_model=model.d_model)
