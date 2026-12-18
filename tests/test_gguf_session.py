"""Checks for the laptop play tool (llama.cpp + lens pack), no PyTorch needed.

Run from the project root:
    .venv/Scripts/python tests/test_gguf_session.py          # Qwen3.5-4B, under a minute
    .venv/Scripts/python tests/test_gguf_session.py qwen4    # Qwen 4, several minutes

Uses the model and lens pack of src/play.py's MODELS.

What it checks:
  1. Every layer is caught, one row per prompt token (Qwen 4: all 4 streams, 8192 wide).
  2. Our numpy readout of the last layer gives the same scores llama.cpp gives
     (so the norm, or Qwen 4's stream mixer, and the word matrix in the pack are right).
  3. An edit that changes nothing keeps the answer; a destructive edit changes it
     (so edits really reach the model).
  4. (shown, not checked) the J-lens's top words at a few layers.

Earlier, on Qwen3.5-0.8B, llama.cpp's layer outputs were also compared with
PyTorch's: cosine 0.997 or more on all 24 layers (see laptop/README.md). The 4B
is too big for PyTorch on this laptop, and llama.cpp runs both through the same code.
"""

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gguf_session import GGUFSession  # noqa: E402
from play import MODELS, Lens  # noqa: E402

PROMPT = "Fact: The capital of the country where the Eiffel Tower stands is"


def cosine(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "4b"
    sys.stdout.reconfigure(encoding="utf-8")
    start = time.time()
    session = GGUFSession(MODELS[model]["gguf"])
    lens = Lens(MODELS[model]["pack"])
    print(f"loaded {model} in {time.time() - start:.0f} s: {session.n_layer} layers, "
          f"{session.n_streams} stream(s) of {session.n_embd}")
    start = time.time()
    run = session.run(PROMPT, max_new_tokens=6)
    n_tokens = len(run.prompt_tokens)
    print(f"read {n_tokens} tokens and wrote 6 in {time.time() - start:.0f} s")

    # --- 1. Every layer caught ---
    assert sorted(run.residuals) == list(range(session.n_layer)), "missing layers"
    for layer in range(session.n_layer - 1):
        assert run.residuals[layer].shape == (n_tokens, session.width)
    print(f"1. caught all {session.n_layer} layers for {n_tokens} tokens, {session.width} wide")

    # --- 2. Readout of the last layer = llama.cpp's own scores ---
    last = run.residuals[session.n_layer - 1][-1]
    ours = lens.readout(lens.to_final(last[None]))[0]
    cos = cosine(ours, run.first_logits)
    same = int(np.argmax(ours)) == int(np.argmax(run.first_logits))
    print(f"2. readout vs llama.cpp: cosine {cos:.5f}, same top word {same} "
          f"({session.piece(int(np.argmax(ours)))!r})")
    assert cos > 0.999 and same

    # --- 3. Edits reach the model ---
    middle = session.n_layer // 2
    unchanged = session.run(PROMPT, 6, edits={middle: lambda h, pos: h})
    wiped = session.run(PROMPT, 6, edits={middle: lambda h, pos: h * 0})
    print(f"3. answer {run.text!r}; no-op edit {unchanged.text!r}; "
          f"wiped layer {middle} {wiped.text!r}")
    assert unchanged.text == run.text and wiped.text != run.text

    # --- 4. What the J-lens sees at the last prompt token (information only) ---
    layers = [l for l in lens.layers if l % 4 == 0 or l == lens.layers[-1]]
    scores = lens.readout(np.stack([lens.J(l) @ run.residuals[l][-1] for l in layers]))
    print("4. J-lens top words at the last token:")
    for layer, row in zip(layers, scores):
        print(f"   layer {layer:>2}: {', '.join(repr(session.piece(int(i))) for i in np.argsort(-row)[:5])}")
    print("PASS")


if __name__ == "__main__":
    main()
