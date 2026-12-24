"""Checks for the paper tests on made-up numbers (no model, a few seconds).

    .venv/Scripts/python tests/test_paper_tests.py
"""

import json
import re
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import report_tests  # noqa: E402
import think_about  # noqa: E402
import workspace_layers  # noqa: E402
from experiment_tools import final_rows, token_ranks, top_words_and_kurtosis  # noqa: E402

WIDTH, STREAMS, VOCAB = 8, 4, 9000
rng = np.random.default_rng(0)


class FakeLens:
    """A small lens with random matrices, four streams like Qwen 4."""
    layers = list(range(40))
    gamma = None
    unembed = rng.normal(size=(VOCAB, WIDTH)).astype(np.float16)
    matrices = rng.normal(size=(40, WIDTH, WIDTH * STREAMS)).astype(np.float32)

    def J(self, layer):
        return self.matrices[layer]

    def to_final(self, h):
        return h.reshape(len(h), STREAMS, WIDTH).mean(1)


def check_word_scan():
    """The sliced scan must equal the plain way of computing everything at once."""
    lens, rows = FakeLens(), rng.normal(size=(30, WIDTH)).astype(np.float32)
    scores = rows @ lens.unembed.astype(np.float32).T
    ids, kurtosis = top_words_and_kurtosis(lens, rows)
    assert (ids == np.argsort(-scores, axis=1)[:, :5]).all()
    d = scores.astype(float) - scores.mean(1, keepdims=True, dtype=float)
    assert np.allclose(kurtosis, (d ** 4).mean(1) / (d ** 2).mean(1) ** 2 - 3, atol=1e-3)
    tokens = [5, 4097, 8999]
    expected = np.stack([(scores > scores[:, [t]]).sum(1) + 1 for t in tokens], axis=1)
    # the margin may join near ties: allow a difference of one place
    assert np.abs(token_ranks(lens, rows, tokens) - expected).max() <= 1
    print("ok    word scan: top words, kurtosis and ranks equal the plain way")


def check_staying():
    top = np.repeat([1, 2, 3, 4], 10)
    shuffled = np.mean([workspace_layers.staying(rng.permutation(top)) for _ in range(3000)])
    assert workspace_layers.staying(top) > 0.4 and abs(shuffled) < 0.01
    print("ok    staying: high for runs of one word, zero for shuffled positions")


def check_rule():
    layers = list(range(39))
    def curve(rise, fall=99):
        return np.array([1.0 if rise <= l < fall else 0.1 for l in layers])
    def prompts(k, s):
        return [{"J-lens": {"kurtosis": k, "staying": s, "top 1": k, "top 5": k}}] * 12
    rule = lambda k, s: workspace_layers.verdict(prompts(k, s), layers)[0]
    assert rule(curve(15), curve(12, 35)) == "PASS"
    assert rule(curve(15), curve(12)) == "PARTLY"        # no drop at the end
    assert rule(curve(25), curve(12, 35)) == "PARTLY"
    assert rule(curve(25), curve(30)) == "FAIL"
    assert rule(np.zeros(39), np.zeros(39)) == "FAIL"    # flat: no rise
    # --- Flat curves with noise: an onset by luck must not count ---
    lucky = 0
    for seed in range(200):
        noise = np.random.default_rng(seed)
        flat = [prompts(noise.normal(size=39), noise.normal(size=39))[0] for _ in range(12)]
        lucky += workspace_layers.verdict(flat, layers)[0] != "FAIL"
    assert lucky <= 10, f"{lucky} of 200 flat noisy curves got through"
    print(f"ok    the rule: pass, partly and fail as written; flat noise gets through {lucky} times in 200")


def check_prompt():
    """One whole prompt with a fake model: layers and positions end up in the right place."""
    lens, layers = FakeLens(), list(range(39))
    tokens = [int(t) for t in rng.integers(0, VOCAB, 130)]
    states = {l: rng.normal(size=(100, WIDTH * STREAMS)).astype(np.float32) for l in range(39)}
    # plant the real next word at layer 7, position 20
    ids = lens.unembed.astype(np.float32)
    states[7][20] = np.linalg.pinv(lens.J(7)) @ (50 * ids[tokens[21]])
    session = Namespace(tokenize=lambda text: tokens, run=lambda t: Namespace(residuals=states))
    row = workspace_layers.measure_prompt(session, lens, "text", layers)
    assert row["positions"] == 96 and len(row["J-lens"]["staying"]) == 39
    best = int(np.argmax(ids @ ids[tokens[21]]))
    assert row["J-lens"]["top words"][7][20 - workspace_layers.SKIP] == best
    rows = final_rows(lens, states, [7], np.array([20]))["J-lens"]
    assert np.allclose(rows[0], 50 * ids[tokens[21]], atol=1e-2)
    print("ok    one prompt: layers and positions line up")


class FakeModel:
    """One token per word or symbol; random layers, plus whatever `plant` writes into them."""
    n_layer = 40

    def __init__(self, plant=None):
        self.words, self.plant, self.runs = {}, plant, 0

    def tokenize(self, text):
        found = re.findall(r"<[^>]*>| ?[A-Za-z]+|\n+|[^A-Za-z\s]| ", text)
        return [self.words.setdefault(w, len(self.words)) for w in found]

    def run(self, tokens):
        self.runs += 1
        noise = np.random.default_rng(len(tokens))
        states = {l: noise.normal(size=(len(tokens), WIDTH * STREAMS)).astype(np.float32) for l in range(40)}
        if self.plant:
            self.plant(self, tokens, states)
        return Namespace(residuals=states)


def check_think_about():
    data = json.loads((report_tests.PROMPTS / "directed-modulation.json").read_text(encoding="utf-8"))
    trials = think_about.make_trials(data)
    assert [t["target"]["kind"] for t in trials] == ["category", "sum"] * 12
    assert len({t["target"]["x"] for t in trials}) == 24
    for t in trials:
        said = set(re.findall(r"\w+", t["sentence"].lower()))
        assert not said & {w.lower() for w in t["target"]["words"] + t["other"]["words"]}
        assert not set(t["target"]["words"]) & set(t["other"]["words"])

    for kind in ("category", "sum"):       # both kinds of target see every phrasing
        used = {think_about.make_prompt(data, t, "ignore")[1].lower().replace(t["target"]["x"].lower(), "")
                for t in trials if t["target"]["kind"] == kind}
        assert len(used) == 6

    # --- A fake model that holds X only when told to think about it, at layer 20 ---
    lens, wanted = FakeLens(), {}
    # word vectors of equal length, so that the planted word is surely the top one
    lens.unembed = (lens.unembed / np.linalg.norm(lens.unembed.astype(float), axis=1, keepdims=True)).astype(np.float32)
    def plant(model, tokens, states):
        text = "".join({i: w for w, i in model.words.items()}[t] for t in tokens)
        for t in trials:
            if t["sentence"] in text and t["target"]["x"] in text.replace(" are ", " ") and re.search(
                    "(?i)think about|concentrate|focus|hold|keep", text):
                token = next(iter(think_about.word_tokens(model, t["target"]["words"]).values()))
                states[20][-3] = np.linalg.pinv(lens.J(20)) @ (500 * lens.unembed[token])
                wanted[t["number"]] = True
    old_root = report_tests.ROOT
    with tempfile.TemporaryDirectory() as folder:
        report_tests.ROOT = Path(folder)
        try:
            args, model = Namespace(model="qwen4", limit=24, n_ctx=192), FakeModel(plant)
            saved = report_tests.Trials("fake")
            think_about.run_all(model, lens, args, saved, data)
            assert len(saved.rows) == 1 + 96 and model.runs == 96 and len(wanted) == 24
            by = {r["id"]: r for r in saved.rows}
            assert all(min(r[20] for r in by[f"{i}/focus"]["J-lens"]["X"].values()) == 1 for i in range(24))
            # each planted word is found under its own name, not under a neighbour's
            assert all(by[f"{i}/focus"]["J-lens"]["X"][" " + t["target"]["words"][0]][20] == 1
                       for i, t in enumerate(trials) if t["target"]["kind"] == "category")
            think_about.run_all(model, lens, args, report_tests.Trials("fake"), data)
            assert model.runs == 96, "a finished test must not run again"
            think_about.summary(report_tests.Trials("fake"), (20, 20))
        finally:
            report_tests.ROOT = old_root

    # --- The rule and the p value ---
    yes = lambda n: np.arange(24) < n
    sums = np.arange(24) % 2 == 1
    assert abs(think_about.mcnemar(yes(8), yes(0)) - 2 / 2 ** 8) < 1e-12 and think_about.mcnemar(yes(5), yes(5)) == 1
    good = think_about.apply_rule(yes(20), yes(2), yes(20), yes(1), yes(10), yes(8), sums)
    assert all(good.values())
    weak = think_about.apply_rule(yes(8), yes(2), yes(8), yes(1), yes(3), yes(8), sums)
    assert not any(weak.values())
    topics = think_about.apply_rule(~sums | yes(4), yes(0), ~sums | yes(4), yes(0), yes(0), yes(0), sums)
    assert topics["CONTROL"] and not topics["WORKED OUT"], "categories alone must not count as working out"

    # --- Unequal groups: 20 word forms against 5, all pure luck. After the cut, equal chances ---
    big, small = 0, 0
    luck = np.random.default_rng(0)
    for number in range(2000):
        ranks = lambda n: {f"w{i:02}": [int(luck.integers(1, 21))] for i in range(n)}
        x, other = think_about.equal_size(ranks(20), ranks(5), number)
        assert len(x) == len(other) == 5
        big += think_about.best_rank(x, [20], (15, 36)) == 1
        small += think_about.best_rank(other, [20], (15, 36)) == 1
    assert abs(big - small) < 120, (big, small)
    print("ok    think about X: trials, saving, planted word found, rule")


def main():
    check_word_scan()
    check_staying()
    check_rule()
    check_prompt()
    check_think_about()
    print("PASS")


if __name__ == "__main__":
    main()
