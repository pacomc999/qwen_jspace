"""Test a fitted lens: has it settled, and does it read the model well?

Check 1, settling (lens files only, no model): per layer, how much J_l changed
between snapshots of the same fit (for example after 32, 70 and 100 prompts).
The snapshots are averages over nested prompt sets (the first 32 prompts are
inside the first 70), so the change also estimates how far the newest lens
still is from the lens infinitely many prompts would give (remaining_error).

Check 2, readout (needs the model): on prompts the fit never used, at each
layer and token position, is the lens's top word the word the model actually
predicts next? The plain logit lens (skip the remaining layers) is the
baseline. Also: how often two lens snapshots pick the same top word.

Example (big machine):
    python src/eval_lens.py qwen4-35b-a3b --model-dir $TMPDIR/Qwen4-35B-A3B \
        --dtype bfloat16 --lens n32=.../n32/lens.pt --lens n100=.../lens.pt \
        --out results/qwen4_eval
Settling only (seconds, no model):
    python src/eval_lens.py qwen4-35b-a3b --lens n32=a.pt --lens n70=b.pt --settling-only
"""

import argparse
import json
import math
import os
import time

import torch

import common
import resource_usage
from compare_lenses import TEST_PROMPTS as FACT_PROMPTS
from fit_lens import read_prompts
from jlens.fitting import valid_position_mask
from jlens.hooks import ActivationRecorder
from jlens.lens import JacobianLens

TOP_K = 5


# ---------------------------------------------------------------------------
# Check 1: settling
# ---------------------------------------------------------------------------

def matrix_change(older, newer):
    """Per layer: |J_newer - J_older| / |J_newer| (Frobenius norms)."""
    return {
        layer: float((newer.jacobians[layer] - older.jacobians[layer]).norm()
                     / newer.jacobians[layer].norm())
        for layer in newer.source_layers
    }


def remaining_error(change, n_older, n_newer):
    """How far the newer lens likely still is from the infinite-prompt lens.

    Both lenses average independent prompts, and the older prompts are inside
    the newer set. Then on average
        |newer - older|^2 = s^2 (1/n_older - 1/n_newer)
        |newer - truth|^2 = s^2 / n_newer
    (s = spread of single-prompt Jacobians). Dividing gives the factor below.
    """
    return change * math.sqrt((1 / n_newer) / (1 / n_older - 1 / n_newer))


def median(values):
    """Median of a list of numbers."""
    return float(torch.tensor(list(values)).median())


def settling(lenses):
    """Compare each snapshot with the next one (ordered by prompt count)."""
    ordered = sorted(lenses.items(), key=lambda item: item[1].n_prompts)
    results = []
    for (old_label, old), (new_label, new) in zip(ordered, ordered[1:]):
        change = matrix_change(old, new)
        results.append({
            "older": old_label, "newer": new_label,
            "n_older": old.n_prompts, "n_newer": new.n_prompts,
            "change_per_layer": change,
            "median_change": median(change.values()),
            "median_remaining_error": median(
                remaining_error(c, old.n_prompts, new.n_prompts) for c in change.values()),
        })
    return results


def print_settling(results):
    """One line per pair of snapshots."""
    print("\n=== Check 1: settling (relative change of J per layer, median over layers) ===")
    for r in results:
        print(f"{r['older']:>6} -> {r['newer']:<6} change {100 * r['median_change']:5.1f}%   "
              f"estimated distance of {r['newer']} from the infinite-prompt lens "
              f"{100 * r['median_remaining_error']:5.1f}%")
    if len(results) >= 2:
        # Pure prompt noise predicts how the two changes compare
        a, b = results[-2], results[-1]
        predicted = math.sqrt((1 / a["n_older"] - 1 / a["n_newer"]) / (1 / b["n_older"] - 1 / b["n_newer"]))
        print(f"ratio of the last two changes {a['median_change'] / b['median_change']:.2f} "
              f"(pure prompt noise predicts {predicted:.2f})")


# ---------------------------------------------------------------------------
# Check 2: readout
# ---------------------------------------------------------------------------

def logit_lens(model, residual):
    """Plain logit lens: what the output layer makes of this residual.

    Qwen 4 first mixes its 4 streams the way the model does after its last
    layer (model.logit_lens); normal models go straight to unembed.
    """
    if hasattr(model, "logit_lens"):
        return model.logit_lens(residual)
    return model.unembed(residual)


def lens_readout(model, lens, residual, layer):
    """Jacobian lens: carry the residual to the last layer with J_l, then unembed.
    Same steps as JacobianLens.apply."""
    return model.unembed(lens.transport(residual.float(), layer))


def record(model, input_ids, layers):
    """One forward pass; the residual at each requested layer, all positions."""
    final = model.n_layers - 1
    with torch.no_grad(), ActivationRecorder(model.layers, at=[*layers, final]) as recorder:
        model.forward(input_ids)
        return {layer: recorder.activations[layer][0].detach() for layer in [*layers, final]}


def empty_counts(methods, layers):
    """counts[method][layer] = hits of the model's word in top 1 and top 5."""
    return {m: {layer: {"top1": 0, f"top{TOP_K}": 0, "n": 0} for layer in layers} for m in methods}


def score_prompt(model, lenses, prompt, max_seq_len, counts, agreement):
    """Add one prompt's hits to counts and agreement (both changed in place)."""
    input_ids = model.encode(prompt, max_length=max_seq_len)
    positions = valid_position_mask(input_ids.shape[1]).nonzero(as_tuple=True)[0]
    layers = next(iter(lenses.values())).source_layers
    acts = record(model, input_ids, layers)
    model_word = model.unembed(acts[model.n_layers - 1][positions].float()).argmax(-1)

    labels = list(lenses)
    for layer in layers:
        residual = acts[layer][positions]
        top = {"logit lens": logit_lens(model, residual).topk(TOP_K).indices}
        for label, lens in lenses.items():
            top[label] = lens_readout(model, lens, residual, layer).topk(TOP_K).indices
        for method, ids in top.items():
            cell = counts[method][layer]
            cell["top1"] += int((ids[:, 0] == model_word).sum())
            cell[f"top{TOP_K}"] += int((ids == model_word[:, None]).any(-1).sum())
            cell["n"] += len(positions)
        for older, newer in zip(labels, labels[1:]):
            cell = agreement[f"{older} vs {newer}"][layer]
            cell["same"] += int((top[older][:, 0] == top[newer][:, 0]).sum())
            cell["n"] += len(positions)


def fact_readout(model, lens, prompt, every):
    """Top word at the last position, every few layers: logit lens vs our lens."""
    input_ids = model.encode(prompt)
    acts = record(model, input_ids, lens.source_layers)
    shown = lens.source_layers[::every]
    if lens.source_layers[-1] not in shown:
        shown.append(lens.source_layers[-1])  # always show the last layer

    def word(logits):
        return model.tokenizer.decode([int(logits[0].argmax())])

    rows = [{"layer": layer,
             "logit_lens": word(logit_lens(model, acts[layer][-1:])),
             "jacobian_lens": word(lens_readout(model, lens, acts[layer][-1:], layer))}
            for layer in shown]
    answer = word(model.unembed(acts[model.n_layers - 1][-1:].float()))
    return {"prompt": prompt, "model_says": answer, "layers": rows}


def percent(cells, key):
    """Hit rate in percent over a group of count cells."""
    total = sum(c["n"] for c in cells)
    return 100 * sum(c[key] for c in cells) / total if total else float("nan")


def print_readout(counts, agreement, layers):
    """Per-layer table, then the same summed over early / middle / late thirds."""
    methods = list(counts)
    print("\n=== Check 2: readout on held-out prompts ===")
    print("Top word equals the model's next word (%), per layer:")
    print("layer " + "".join(f"{m:>12}" for m in methods))
    for layer in layers:
        print(f"{layer:5d} " + "".join(f"{percent([counts[m][layer]], 'top1'):12.1f}" for m in methods))
    thirds = [layers[: len(layers) // 3], layers[len(layers) // 3: 2 * len(layers) // 3],
              layers[2 * len(layers) // 3:]]
    for key in ["top1", f"top{TOP_K}"]:
        print(f"\nModel's word in the {key.replace('top', 'top ')} (%), by thirds of the layers:")
        print("layers      " + "".join(f"{m:>12}" for m in methods))
        for group in thirds:
            print(f"{group[0]:>4} to {group[-1]:<4}" + "".join(
                f"{percent([counts[m][l] for l in group], key):12.1f}" for m in methods))
    print()
    for pair, per_layer in agreement.items():
        cells = list(per_layer.values())
        print(f"same top word, {pair}: {percent(cells, 'same'):.1f}% over all layers; "
              + ", ".join(f"{name} {percent([per_layer[l] for l in g], 'same'):.1f}%"
                          for name, g in zip(["early", "middle", "late"], thirds)))


def print_facts(facts):
    """The fact prompts as a small readable table."""
    print("\n=== Fact prompts: top word at the last position ===")
    for fact in facts:
        print(f"{fact['prompt']!r} -> model says {fact['model_says']!r}")
        for row in fact["layers"]:
            print(f"  layer {row['layer']:3d}  logit lens {row['logit_lens']!r:16} jacobian lens {row['jacobian_lens']!r}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_lens_args(items):
    """['n32=path', ...] -> {'n32': path} in the given order."""
    lenses = {}
    for item in items:
        label, path = item.split("=", 1)
        lenses[label] = path
    return lenses


def run_readout(args, lenses):
    """Load the model, score the held-out prompts, read the fact prompts."""
    model, _ = common.load_model(args.model, args.dtype, args.model_dir)
    resource_usage.report("after loading the model")
    layers = next(iter(lenses.values())).source_layers
    counts = empty_counts(["logit lens", *lenses], layers)
    labels = list(lenses)
    agreement = {f"{a} vs {b}": {layer: {"same": 0, "n": 0} for layer in layers}
                 for a, b in zip(labels, labels[1:])}

    prompts = read_prompts(args.corpus, args.eval_start, args.n_eval)
    for idx, prompt in enumerate(prompts):
        started = time.time()
        try:
            score_prompt(model, lenses, prompt, args.max_seq_len, counts, agreement)
        except ValueError as error:  # too short to have scored positions
            print(f"skipping held-out prompt {idx}: {error}", flush=True)
            continue
        print(f"held-out prompt {idx + 1}/{len(prompts)} {time.time() - started:.0f}s", flush=True)

    newest = lenses[labels[-1]]
    facts = [fact_readout(model, newest, p, args.fact_every) for p in FACT_PROMPTS]
    print_readout(counts, agreement, layers)
    print_facts(facts)
    return {"counts": counts, "agreement": agreement, "facts": facts}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="short name, e.g. qwen4-35b-a3b")
    parser.add_argument("--lens", action="append", required=True,
                        help="label=path/to/lens.pt; repeat, oldest snapshot first")
    parser.add_argument("--model-dir", help="local folder with the weights")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--corpus", default="data/wikitext_prompts.jsonl")
    parser.add_argument("--eval-start", type=int, default=900,
                        help="first held-out prompt (the fit used prompts 0-99)")
    parser.add_argument("--n-eval", type=int, default=40)
    parser.add_argument("--max-seq-len", type=int, default=64)
    parser.add_argument("--fact-every", type=int, default=4, help="show every Nth layer for fact prompts")
    parser.add_argument("--settling-only", action="store_true", help="skip check 2 (no model needed)")
    parser.add_argument("--out", help="folder for eval.json")
    args = parser.parse_args()
    print(f"Threads: {common.set_threads()}", flush=True)

    lenses = {label: JacobianLens.load(path) for label, path in parse_lens_args(args.lens).items()}
    for label, lens in lenses.items():
        print(f"{label}: {lens}", flush=True)
    results = {"args": vars(args), "n_prompts": {k: v.n_prompts for k, v in lenses.items()}}

    if len(lenses) >= 2:
        results["settling"] = settling(lenses)
        print_settling(results["settling"])
    if not args.settling_only:
        results["readout"] = run_readout(args, lenses)
        resource_usage.report("at the end")

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "eval.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
        print(f"\nSaved {os.path.join(args.out, 'eval.json')}", flush=True)


if __name__ == "__main__":
    main()
