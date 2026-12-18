"""Check that our rectangular fit (rect_fit.py) matches Anthropic's jlens fit.

On a normal model both must give the same Jacobians up to rounding.
Uses Qwen3.5-0.8B, one short prompt and two layers, so it runs on a laptop
in a few minutes:
    python tests/test_rect_fit.py
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import common  # noqa: E402
import rect_fit  # noqa: E402
from jlens.fitting import jacobian_for_prompt as jlens_jacobian  # noqa: E402

PROMPT = (
    "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, "
    "France. It is named after the engineer Gustave Eiffel."
)
LAYERS = [8, 16]
SEQ_LEN = 24
DIM_BATCH = 128


def main():
    common.set_threads()
    model, _ = common.load_model("qwen3.5-0.8b")
    target = model.n_layers - 1

    # --- Same prompt, same layers, both implementations ---
    theirs, _, _ = jlens_jacobian(model, PROMPT, LAYERS, dim_batch=DIM_BATCH, max_seq_len=SEQ_LEN)
    ours, _ = rect_fit.jacobian_for_prompt(model, PROMPT, LAYERS, target, DIM_BATCH, SEQ_LEN)

    # --- Compare: the largest difference relative to the matrix size ---
    for layer in LAYERS:
        diff = (theirs[layer] - ours[layer]).norm() / theirs[layer].norm()
        print(f"layer {layer}: shape {tuple(ours[layer].shape)}, relative difference {diff:.2e}")
        assert diff < 1e-4, "rect_fit does not match jlens"
    print("PASS: rect_fit matches jlens")


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
