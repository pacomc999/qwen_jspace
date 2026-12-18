"""Check src/eval_lens.py before it runs on the real Qwen 4 lens.

Mode "tiny" (laptop, about a minute): a random shrunk Qwen3.5.
    1. settling: zero change between a lens and itself; the change matches a
       hand computation; remaining_error recovers a known distance on
       synthetic data (random "prompt Jacobians" around a known mean)
    2. readout: hit counts equal those from Anthropic's JacobianLens.apply
       (Jacobian lens and plain logit lens), a lens agrees 100% with itself
    3. end to end: the command line on a saved tiny model writes eval.json
Mode "qwen4" (needs transformers main): the same
on a tiny random Qwen 4, plus: the Qwen 4 logit lens at the last decoder
layer must reproduce the model's own output exactly.
Mode "real" (laptop, a few minutes): real Qwen3.5-0.8B with the published
lens; the Jacobian lens must beat the logit lens in the middle layers (what
the paper reports), which shows the test can tell a good lens from a bad one.

Run:
    python tests/test_eval_lens.py tiny
    python tests/test_eval_lens.py real
    python tests/test_eval_lens.py qwen4
"""

import json
import os
import subprocess
import sys
import tempfile

import torch

TESTS = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(TESTS, "..", "src")
sys.path.insert(0, SRC)
sys.path.insert(0, TESTS)
import eval_lens  # noqa: E402
import rect_fit  # noqa: E402
from fit_lens import read_prompts  # noqa: E402
from jlens.fitting import valid_position_mask  # noqa: E402
from jlens.lens import JacobianLens  # noqa: E402

CORPUS = os.path.join(SRC, "..", "data", "wikitext_prompts.jsonl")
SEQ_LEN = 24
EVAL_PROMPTS = read_prompts(CORPUS, 900, 3)


def check(condition, message):
    """Print and stop on the first failure."""
    print(("ok    " if condition else "FAIL  ") + message, flush=True)
    if not condition:
        sys.exit(1)


# ---------------------------------------------------------------------------
# Building test models and nested lens snapshots
# ---------------------------------------------------------------------------

def tiny_model(kind):
    """(LensModel, hf_model, tokenizer) for a random shrunk Qwen3.5 or Qwen 4."""
    if kind == "qwen4":
        import transformers
        from qwen4_lens_model import Qwen4LensModel, tokenizer_source
        from test_qwen4_tiny import tiny_qwen4

        hf_model = tiny_qwen4().eval()
        tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_source())
        return Qwen4LensModel(hf_model, tokenizer), hf_model, tokenizer
    from test_fit_memory_fix import tiny_qwen35

    model = tiny_qwen35()
    return model, model._hf_model, model.tokenizer


def nested_lenses(model, folder, sizes):
    """Fit one lens and save a snapshot after each size (like n32, n70, n100)."""
    os.makedirs(folder, exist_ok=True)
    prompts = read_prompts(CORPUS, 0, max(sizes))
    paths = {}
    for n in sizes:  # resumes from the checkpoint, so the prompt sets are nested
        lens = rect_fit.fit(model, prompts[:n], folder, dim_batch=16, max_seq_len=SEQ_LEN)
        paths[f"n{n}"] = os.path.join(folder, f"lens_n{n}.pt")
        lens.save(paths[f"n{n}"])
    return {label: JacobianLens.load(path) for label, path in paths.items()}, paths


# ---------------------------------------------------------------------------
# 1. Settling
# ---------------------------------------------------------------------------

def check_settling(lenses):
    a, b = list(lenses.values())[:2]
    check(all(v == 0 for v in eval_lens.matrix_change(a, a).values()), "a lens has zero change against itself")
    layer = a.source_layers[0]
    by_hand = float(torch.linalg.norm(b.jacobians[layer] - a.jacobians[layer]) / torch.linalg.norm(b.jacobians[layer]))
    got = eval_lens.matrix_change(a, b)[layer]
    check(abs(got - by_hand) < 1e-6, f"change matches a hand computation ({got:.4f})")


def check_remaining_error():
    """Synthetic prompts around a known mean: the estimate must find the true distance."""
    torch.manual_seed(1)
    truth = torch.randn(64, 256)
    samples = truth + 3 * torch.randn(200, 64, 256)  # 200 noisy "prompt Jacobians"
    older, newer = samples[:70].mean(0), samples[:100].mean(0)  # nested, like n70 and n100
    change = float((newer - older).norm() / newer.norm())
    estimate = eval_lens.remaining_error(change, 70, 100)
    actual = float((newer - truth).norm() / newer.norm())
    check(abs(estimate / actual - 1) < 0.05,
          f"remaining_error {estimate:.4f} vs true distance {actual:.4f} on synthetic data")


# ---------------------------------------------------------------------------
# 2. Readout against Anthropic's JacobianLens.apply
# ---------------------------------------------------------------------------

def reference_hits(model, lens, prompt, use_jacobian):
    """Top-1 hits per layer computed with JacobianLens.apply only."""
    ids = model.encode(prompt, max_length=SEQ_LEN)
    positions = valid_position_mask(ids.shape[1]).nonzero(as_tuple=True)[0].tolist()
    lens_logits, model_logits, _ = lens.apply(model, prompt, positions=positions,
                                              max_seq_len=SEQ_LEN, use_jacobian=use_jacobian)
    model_word = model_logits.argmax(-1)
    return {layer: int((logits.argmax(-1) == model_word).sum()) for layer, logits in lens_logits.items()}


def our_counts(model, lenses, prompt):
    layers = next(iter(lenses.values())).source_layers
    counts = eval_lens.empty_counts(["logit lens", *lenses], layers)
    labels = list(lenses)
    agreement = {f"{a} vs {b}": {l: {"same": 0, "n": 0} for l in layers} for a, b in zip(labels, labels[1:])}
    eval_lens.score_prompt(model, lenses, prompt, SEQ_LEN, counts, agreement)
    return counts, agreement


def check_readout(model, lens, kind):
    prompt = EVAL_PROMPTS[0]
    counts, agreement = our_counts(model, {"a": lens, "b": lens}, prompt)
    ours = {layer: cell["top1"] for layer, cell in counts["a"].items()}
    check(ours == reference_hits(model, lens, prompt, True),
          f"Jacobian lens hits equal JacobianLens.apply: {ours}")
    if kind != "qwen4":  # apply() cannot do Qwen 4's logit lens (it needs the mixer)
        base = {layer: cell["top1"] for layer, cell in counts["logit lens"].items()}
        check(base == reference_hits(model, lens, prompt, False),
              f"logit lens hits equal JacobianLens.apply(use_jacobian=False): {base}")
    same = [cell["same"] == cell["n"] > 0 for cell in agreement["a vs b"].values()]
    check(all(same), "a lens agrees 100% with itself")

    # A random tiny model mostly repeats the current word, so every method hits
    # everywhere. A lens of random matrices gives uneven counts that must still match.
    torch.manual_seed(2)
    noise = JacobianLens({l: torch.randn_like(J) for l, J in lens.jacobians.items()},
                         n_prompts=1, d_model=lens.d_model)
    counts, agreement = our_counts(model, {"fitted": lens, "random": noise}, prompt)
    ours = {layer: cell["top1"] for layer, cell in counts["random"].items()}
    n = next(iter(counts["random"].values()))["n"]
    check(ours == reference_hits(model, noise, prompt, True) and min(ours.values()) < n,
          f"random lens: uneven hits {ours} of {n}, equal to JacobianLens.apply")
    disagree = [cell["same"] < cell["n"] for cell in agreement["fitted vs random"].values()]
    check(any(disagree), "a fitted and a random lens disagree somewhere")
    cells = [cell for method in counts.values() for cell in method.values()]
    check(all(c["top1"] <= c["top5"] <= c["n"] for c in cells), "top-1 <= top-5 <= positions")


def check_qwen4_logit_lens(model, hf_model, lens):
    """At the last decoder layer the Qwen 4 logit lens IS the model's output."""
    ids = model.encode(EVAL_PROMPTS[0], max_length=SEQ_LEN)
    last = lens.source_layers[-1]
    acts = eval_lens.record(model, ids, [last])
    with torch.no_grad():
        own = hf_model(input_ids=ids, use_cache=False).logits[0]
        ours = eval_lens.logit_lens(model, acts[last])
    check(torch.allclose(own, ours, atol=1e-4), "Qwen 4 logit lens at the last decoder layer = model output")
    counts, _ = our_counts(model, {"a": lens}, EVAL_PROMPTS[0])
    cell = counts["logit lens"][last]
    check(cell["top1"] == cell["n"], f"so it finds the model's word at every position ({cell['top1']}/{cell['n']})")


# ---------------------------------------------------------------------------
# 3. End to end through the command line
# ---------------------------------------------------------------------------

def check_command_line(hf_model, tokenizer, paths, short_name, folder):
    model_dir = os.path.join(folder, "model")
    hf_model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    out = os.path.join(folder, "eval")
    command = [sys.executable, os.path.join(SRC, "eval_lens.py"), short_name, "--model-dir", model_dir,
               "--corpus", CORPUS, "--n-eval", "3", "--max-seq-len", str(SEQ_LEN), "--out", out]
    for label, path in paths.items():
        command += ["--lens", f"{label}={path}"]
    result = subprocess.run(command, capture_output=True, text=True)
    print(result.stdout[-2500:], result.stderr[-2500:], sep="\n")
    check(result.returncode == 0, "command line run finished")
    with open(os.path.join(out, "eval.json"), encoding="utf-8") as f:
        saved = json.load(f)
    n_settling = len(saved["settling"])
    check(n_settling == len(paths) - 1, f"eval.json has {n_settling} settling comparisons")
    first_layer = next(iter(saved["readout"]["counts"]["logit lens"].values()))
    check(first_layer["n"] > 0, f"eval.json has readout counts ({first_layer['n']} positions per layer)")


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def run_tiny(kind):
    torch.manual_seed(0)
    model, hf_model, tokenizer = tiny_model(kind)
    with tempfile.TemporaryDirectory() as folder:
        lenses, paths = nested_lenses(model, os.path.join(folder, "fit"), [2, 3, 4])
        print("\n--- 1. settling")
        check_settling(lenses)
        check_remaining_error()
        print("\n--- 2. readout")
        check_readout(model, lenses["n4"], kind)
        if kind == "qwen4":
            check_qwen4_logit_lens(model, hf_model, lenses["n4"])
        if kind == "qwen4":
            # The shrunk Qwen 4 config cannot be saved (transformers rejects its
            # layer types on save), so the command line is checked in tiny mode only
            print("\n--- 3. command line: skipped for the tiny Qwen 4 (cannot be saved to disk)")
            return
        print("\n--- 3. command line")
        check_command_line(hf_model, tokenizer, paths, "tiny", folder)


def run_real():
    """Published Qwen3.5-0.8B lens: the test must see it beat the logit lens."""
    import common

    model, _ = common.load_model("qwen3.5-0.8b")
    lens = common.load_lens("qwen3.5-0.8b")
    check_readout(model, lens, "real")  # real models give uneven counts: a sharp comparison
    layers = lens.source_layers
    counts = eval_lens.empty_counts(["logit lens", "published"], layers)
    for prompt in read_prompts(CORPUS, 900, 8):
        eval_lens.score_prompt(model, {"published": lens}, prompt, 64, counts, {})
    eval_lens.print_readout(counts, {}, layers)
    middle = layers[len(layers) // 3: 2 * len(layers) // 3]
    jac = eval_lens.percent([counts["published"][l] for l in middle], "top1")
    base = eval_lens.percent([counts["logit lens"][l] for l in middle], "top1")
    check(jac > base, f"middle layers: Jacobian lens {jac:.1f}% beats logit lens {base:.1f}%")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "tiny"
    run_real() if mode == "real" else run_tiny(mode)
    print(f"\nPASS ({mode})")
