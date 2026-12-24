"""Checks for the concept swap and the planted thought, on made-up numbers (no model, under a second).

    .venv/Scripts/python tests/test_swap.py

The bug this guards against: swapping the current amounts at every layer makes each
layer undo the one before, so an even number of layers changed almost nothing.
"""

import re
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from play import swap_edits  # noqa: E402
import report_tests  # noqa: E402
from report_tests import inject_edits, scramble  # noqa: E402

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


class FakeSession:
    """Stands in for a model: one token per word or symbol, made-up numbers at each layer."""
    n_streams = 4

    def __init__(self):
        self.words, self.edited_runs = [], 0

    def tokenize(self, text):
        found = re.findall(r"<[^>]*>| ?\w+|\n+|[^\w\s]| ", text)
        for word in found:
            if word not in self.words:
                self.words.append(word)
        return [self.words.index(word) for word in found]

    def piece(self, token):
        return self.words[token] if token < len(self.words) else "?"

    def state(self, n_tokens):
        return np.random.default_rng(1).normal(size=(n_tokens, WIDTH)).astype(np.float32)

    def run(self, prompt):
        h = self.state(len(self.tokenize(prompt)))
        return Namespace(residuals={layer: h for layer in range(40)})

    def run_two_parts(self, first, second, edits=None):
        h = self.state(len(first) + len(second))
        for edit in (edits or {}).values():
            h = edit(h, list(range(len(h))))
        self.edited_runs += bool(edits)
        table = np.random.default_rng(2).normal(size=(5000, WIDTH))
        return table @ h[:len(first)].sum(0), table @ h.sum(0)


class ManyWordsLens:
    """A different made-up direction for every word and layer."""
    layers = list(range(40))

    def concept(self, layer, token):
        v = np.random.default_rng([layer, token]).normal(size=WIDTH)
        return v / np.linalg.norm(v)


def check_doses():
    """The finer planted-thought test, start to end: control, saving, resuming, settings."""
    # --- The random direction: same size in every stream, another direction, layers alike ---
    a, b = rng.normal(size=(2, 4096))
    ra, rb = scramble(a, 4, seed=3), scramble(b, 4, seed=3)
    size = lambda v: np.linalg.norm(v.reshape(4, -1), axis=1)
    assert np.allclose(size(ra), size(a)) and np.isclose(ra @ rb, a @ b)
    assert abs(ra @ a) / (a @ a) < 0.1, "the random direction must not point at the word"

    args = Namespace(test="inject", model="qwen4", band="paper", strengths=[0.0, 0.01, 0.02],
                     space=False, concepts=2, random_control=True, tag="",
                     skip=0, n_ctx=1024)
    old_root = report_tests.ROOT
    with tempfile.TemporaryDirectory() as folder:
        report_tests.ROOT = Path(folder)       # never touch the real results
        try:
            name = report_tests.results_name(args)
            session, lens = FakeSession(), ManyWordsLens()
            trials = report_tests.Trials(name)
            report_tests.inject_doses(session, lens, args, trials)
            # 2 words x (nothing + 2 strengths x word and random), and the settings line
            assert len(trials.rows) == 1 + 2 * 5 and session.edited_runs == 8

            # --- A stopped run: drop the last 3 lines, continue, get the same file ---
            text = trials.path.read_text(encoding="utf-8")
            trials.path.write_text("".join(text.splitlines(True)[:-3]), encoding="utf-8")
            session.edited_runs = 0
            again = report_tests.Trials(name)
            report_tests.inject_doses(session, lens, args, again)
            strip = lambda rows: [{k: v for k, v in r.items() if k != "seconds"} for r in rows]
            assert session.edited_runs == 3 and strip(again.rows) == strip(trials.rows)
            report_tests.inject_doses_summary(again.rows)

            # --- Other settings must not be added to the same file ---
            args.strengths = [0.0, 0.05]
            try:
                report_tests.inject_doses(session, lens, args, report_tests.Trials(name))
            except SystemExit:
                pass
            else:
                raise AssertionError("mixed two settings in one file")
        finally:
            report_tests.ROOT = old_root

    # --- Skipping: the words after the first ones, in a file of their own ---
    args.skip, args.strengths = 1, [0.0, 0.01]
    with tempfile.TemporaryDirectory() as folder:
        report_tests.ROOT = Path(folder)
        try:
            skipped = report_tests.Trials(report_tests.results_name(args))
            report_tests.inject_doses(FakeSession(), ManyWordsLens(), args, skipped)
            words = {r["word"] for r in skipped.rows if "word" in r}
            assert len(words) == 2 and "lightning" not in words and "skip1" in skipped.path.name
            assert skipped.rows[0]["skip"] == 1
        finally:
            report_tests.ROOT = old_root

    # --- File names: the old command keeps its old file, new settings get new files ---
    args.skip = 0
    args.random_control, args.strengths = False, sorted(report_tests.STRENGTHS)
    assert report_tests.results_name(args) == "inject_qwen4_paper"
    args.strengths = [0.0, 0.01]
    assert report_tests.results_name(args) == "inject_qwen4_paper_s0.01"


def check_dose_rule():
    """The rule for planted thoughts, on made-up results for 20 words."""
    words = [f"w{i}" for i in range(20)]

    def results(gain, everywhere, start_rank, random_rank=500):
        """The planted word gains `gain`; every word gains `everywhere` whatever is planted."""
        rows = []
        for w in words:
            base = {v: -10.0 for v in words}
            rows.append({"word": w, "kind": "word", "strength": 0.0, "name_logprob_all": base,
                         "name": {"rank": 900, "logprob": -10.0}, "start": {"rank": 900, "logprob": -10.0}})
            for kind in ("word", "random"):
                scores = {v: -10.0 + everywhere for v in words}
                if kind == "word":
                    scores[w] = -10.0 + gain
                near = kind == "word" and gain > 5
                rows.append({"word": w, "kind": kind, "strength": 0.01, "name_logprob_all": scores,
                             "name": {"rank": (1 if gain > 8 else 3) if near else random_rank, "logprob": scores[w]},
                             "start": {"rank": start_rank, "logprob": -10.0}})
        return {(r["word"], r["kind"], r["strength"]): r for r in rows}

    rule = lambda *a: report_tests.dose_verdict(report_tests.dose_numbers(results(*a), words, 0.01))
    assert rule(9, 0, 500) == "REPLICATED"
    assert rule(6, 0, 500) == "PARTLY"
    assert rule(6, 0, 2) == "GENERAL PUSH"
    assert rule(6, 6, 500) == "FAILED"         # every word rises, whatever we plant
    assert rule(6, 0, 500, 2) == "FAILED"      # the random direction does it as well
    assert rule(1, 0, 500) == "FAILED"
    report_tests.inject_doses_summary(list(results(6, 0, 500).values()))
    print("ok    the rule for planted thoughts gives each verdict where it should")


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
    print("ok    a planted thought changes only the chosen words")

    check_doses()
    check_dose_rule()
    print("ok    weak strengths with a random control: saves, resumes, never mixes settings\nPASS")


if __name__ == "__main__":
    main()
