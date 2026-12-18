"""Check fit_lens.py --shuffle-tokens (the scrambled-text control lens).

On a random shrunk Qwen3.5 (seconds, laptop):
    1. scrambling only reorders: the same tokens, the same count, a new order
    2. the order depends only on the text: a fresh wrapper (a resumed job)
       scrambles every prompt exactly the same way
    3. a fit stopped after 2 prompts and resumed gives the same lens, bit for
       bit, as one uninterrupted fit (what a chain of cluster jobs does)
    4. the scrambled lens differs from the real lens
    5. the command line: --shuffle-tokens is recorded in summary.json and its
       lens equals the in-process scrambled fit
Run:
    python tests/test_shuffle_tokens.py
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
import rect_fit  # noqa: E402
from fit_lens import read_prompts, shuffle_tokens  # noqa: E402
from jlens.lens import JacobianLens  # noqa: E402
from test_fit_memory_fix import tiny_qwen35  # noqa: E402

CORPUS = os.path.join(SRC, "..", "data", "wikitext_prompts.jsonl")
SEQ_LEN, DIM_BATCH = 24, 16
PROMPTS = read_prompts(CORPUS, 0, 4)


def check(condition, message):
    """Print and stop on the first failure."""
    print(("ok    " if condition else "FAIL  ") + message, flush=True)
    if not condition:
        sys.exit(1)


def same_lens(a, b):
    """Bit-identical Jacobians at every layer."""
    return a.source_layers == b.source_layers and all(
        torch.equal(a.jacobians[l], b.jacobians[l]) for l in a.source_layers)


def check_reordering():
    model = tiny_qwen35()
    plain = [model.encode(p, max_length=SEQ_LEN) for p in PROMPTS]
    shuffle_tokens(model)
    mixed = [model.encode(p, max_length=SEQ_LEN) for p in PROMPTS]
    check(all(a.shape == b.shape for a, b in zip(plain, mixed)), "same number of tokens")
    check(all(torch.equal(a.sort().values, b.sort().values) for a, b in zip(plain, mixed)),
          "the same tokens (sorted lists equal)")
    check(all(not torch.equal(a, b) for a, b in zip(plain, mixed)), "a different order in every prompt")

    again = tiny_qwen35()
    shuffle_tokens(again)
    check(all(torch.equal(a, again.encode(p, max_length=SEQ_LEN)) for a, p in zip(mixed, PROMPTS)),
          "a fresh wrapper (resumed job) gives the same order")
    check(torch.equal(tiny_qwen35().encode(PROMPTS[0], max_length=SEQ_LEN), plain[0]),
          "other model objects are not affected")


def scrambled_fit(prompts, folder):
    model = tiny_qwen35()
    shuffle_tokens(model)
    os.makedirs(folder, exist_ok=True)
    return rect_fit.fit(model, prompts, folder, dim_batch=DIM_BATCH, max_seq_len=SEQ_LEN)


def check_resume(folder):
    whole = scrambled_fit(PROMPTS, os.path.join(folder, "whole"))
    scrambled_fit(PROMPTS[:2], os.path.join(folder, "resumed"))  # first job stops after 2
    resumed = scrambled_fit(PROMPTS, os.path.join(folder, "resumed"))  # next job resumes
    check(resumed.n_prompts == whole.n_prompts == 4, "both fits used 4 prompts")
    check(same_lens(whole, resumed), "stopped and resumed = uninterrupted, bit for bit")

    os.makedirs(os.path.join(folder, "real"))
    real = rect_fit.fit(tiny_qwen35(), PROMPTS, os.path.join(folder, "real"),
                        dim_batch=DIM_BATCH, max_seq_len=SEQ_LEN)
    layer = real.source_layers[0]
    gap = float((real.jacobians[layer] - whole.jacobians[layer]).norm() / real.jacobians[layer].norm())
    check(gap > 0.01, f"scrambled lens differs from the real lens (layer {layer}: {100 * gap:.0f}%)")
    return whole


def check_command_line(folder, in_process):
    model = tiny_qwen35()
    model_dir = os.path.join(folder, "model")
    model._hf_model.save_pretrained(model_dir)
    model.tokenizer.save_pretrained(model_dir)
    out = os.path.join(folder, "cli")
    command = [sys.executable, os.path.join(SRC, "fit_lens.py"), "tiny", "--model-dir", model_dir,
               "--corpus", CORPUS, "--n-prompts", "4", "--max-seq-len", str(SEQ_LEN),
               "--dim-batch", str(DIM_BATCH), "--shuffle-tokens", "--out", out]
    result = subprocess.run(command, capture_output=True, text=True)
    print(result.stdout[-800:], result.stderr[-800:], sep="\n")
    check(result.returncode == 0, "command line fit finished")
    with open(os.path.join(out, "summary.json"), encoding="utf-8") as f:
        check(json.load(f)["shuffle_tokens"] is True, "summary.json records shuffle_tokens: true")
    saved_as_fp16 = JacobianLens({l: J.half() for l, J in in_process.jacobians.items()},
                                 n_prompts=4, d_model=in_process.d_model)
    check(same_lens(JacobianLens.load(os.path.join(out, "lens.pt")), saved_as_fp16),
          "its lens equals the in-process scrambled fit (after the fp16 save)")


if __name__ == "__main__":
    print("--- 1, 2. reordering")
    check_reordering()
    with tempfile.TemporaryDirectory() as folder:
        print("\n--- 3, 4. fitting")
        whole = check_resume(folder)
        print("\n--- 5. command line")
        check_command_line(folder, whole)
    print("\nPASS")
