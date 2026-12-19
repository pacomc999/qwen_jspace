"""Checks for the concept swap and the planted thought, on made-up numbers (no model, under a second).

    .venv/Scripts/python tests/test_swap.py

The bug this guards against: swapping the current amounts at every layer makes each
layer undo the one before, so an even number of layers changed almost nothing.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from play import swap_edits  # noqa: E402
from report_tests import inject_edits  # noqa: E402

WIDTH, WORDS = 16, 5
rng = np.random.default_rng(0)


class FakeLens:
    """Two concept directions (words 0 and 1), the same at every layer."""
    vectors = rng.normal(size=(2, WIDTH))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

    def concept(self, layer, token):
        return self.vectors[token]


def amounts(h):
    return h @ np.linalg.pinv(FakeLens.vectors.T).T


def through_layers(h, edits, positions):
    """Layers that pass everything on unchanged: only the edits act."""
    for layer in sorted(edits):
        h = edits[layer](h, positions)
    return h


def main():
    lens, h = FakeLens(), rng.normal(size=(WORDS, WIDTH))
    positions = list(range(WORDS))
    for n_layers in (1, 2, 3, 10, 11):
        clean = {layer: h for layer in range(n_layers)}
        edits = swap_edits(lens, 0, 1, range(n_layers), clean)
        out = through_layers(h, edits, positions)
        assert np.allclose(amounts(out), amounts(h)[:, ::-1]), f"not swapped after {n_layers} layers"
        outside = lambda x: x - amounts(x) @ lens.vectors
        assert np.allclose(outside(out), outside(h)), "changed something besides the two words"
    print("ok    prompt words: swapped once, however many layers")

    # --- New words: one with more "from", one with more "to" ---
    for scale in (1.0, 2.0):
        edits = swap_edits(lens, 0, 1, range(10), {layer: h for layer in range(10)}, scale)
        more_from = np.array([[3.0, 1.0]]) @ lens.vectors
        expected = np.array([[3 - 2 * scale, 1 + 2 * scale]])
        assert np.allclose(amounts(through_layers(more_from, edits, [WORDS])), expected)
        more_to = np.array([[1.0, 3.0]]) @ lens.vectors
        assert np.allclose(through_layers(more_to, edits, [WORDS]), more_to)
    print("ok    new words: swapped once, and never back")

    # --- The last layer hands over only the final prompt word ---
    edits = swap_edits(lens, 0, 1, [0, 1], {0: h, 1: h[-1:]})
    assert np.allclose(amounts(edits[1](h[-1:], [WORDS - 1])), amounts(h[-1:])[:, ::-1])
    print("ok    last layer (one row) works")

    # --- Planting a thought: only at the chosen words, at the asked strength ---
    edit = inject_edits(lens, 0, [0], {0: h}, np.array([1, 2]), strength=0.5)[0]
    change = np.linalg.norm(edit(h, positions) - h, axis=1)
    size = 0.5 * np.linalg.norm(h[[1, 2]], axis=1).mean()
    assert np.allclose(change, [0, size, size, 0, 0])
    assert np.allclose(edit(h[:1], [WORDS]), h[:1]), "must not touch new words"
    print("ok    a planted thought changes only the chosen words\nPASS")


if __name__ == "__main__":
    main()
