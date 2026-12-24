"""Checks for the paper tests on made-up numbers (no model, a few seconds).

    .venv/Scripts/python tests/test_paper_tests.py
"""

import itertools
import json
import re
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import language_swap  # noqa: E402
import active_words  # noqa: E402
import j_against_logit  # noqa: E402
import list_capacity  # noqa: E402
import many_functions  # noqa: E402
import play  # noqa: E402
import prefix_test  # noqa: E402
import remove_jspace  # noqa: E402
import report_tests  # noqa: E402
import swap_layer_scan  # noqa: E402
import think_about  # noqa: E402
import tiny_push  # noqa: E402
import workspace_layers  # noqa: E402
from experiment_tools import (answer_starts, final_rows, log_probability, logit_directions, plain, recorded,  # noqa: E402
                              replay, shuffled_replay, token_ranks, top_words_and_kurtosis,
                              survival_wording, without_words)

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

    def concept(self, layer, token):
        v = self.J(layer).T @ self.unembed[token].astype(np.float32)
        return v / np.linalg.norm(v)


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


def check_without_mean():
    """The mean comes from the other prompts only, and what all prompts share disappears."""
    lens, layers, texts = FakeLens(), list(range(39)), {}
    shared = 30 * rng.normal(size=(39, 1, WIDTH * STREAMS))       # the same in every prompt and position
    old_root = report_tests.ROOT
    with tempfile.TemporaryDirectory() as folder:
        report_tests.ROOT = Path(folder)
        try:
            trials, own = report_tests.Trials("fake"), {}
            files = trials.path.with_suffix("")
            files.mkdir()
            for number in range(912, 924):
                tokens = [int(t) for t in rng.integers(0, VOCAB, 130)]
                noise = rng.normal(size=(39, 100, WIDTH * STREAMS))
                states = dict(enumerate((noise + shared).astype(np.float32)))
                session = Namespace(tokenize=lambda text: tokens, run=lambda t: Namespace(residuals=states))
                keep = {}
                row = workspace_layers.measure_prompt(session, lens, "text", layers, keep)
                assert row == workspace_layers.measure_prompt(session, lens, "text", layers), "old rows changed"
                assert np.allclose(keep["mean_state"][5], states[5][4:100].mean(0), atol=1e-4)
                trials.add({"id": f"prompt {number}", **row})
                np.savez(files / f"prompt_{number}.npz", **keep)
                own[number] = keep["rows"]
            workspace_layers.without_mean(lens, trials, files, range(912, 924))
        finally:
            report_tests.ROOT = old_root
    row = next(r for r in trials.rows if r["id"] == "without mean 915")
    assert 915 not in row["mean from"] and len(row["mean from"]) == 11
    others = np.mean([own[n][7].mean(0) for n in own if n != 915], axis=0)
    scores = (own[915][7] - others) @ lens.unembed.astype(np.float32).T
    assert np.mean(scores.argmax(1) == np.array(row["without mean"]["top words"][7])) > 0.95
    raw = next(r for r in trials.rows if r["id"] == "prompt 915")
    different = lambda words: np.mean([len(set(w)) for w in words])
    assert different(row["without mean"]["top words"]) > 2 * different(raw["J-lens"]["top words"])

    # --- The confirmation rule ---
    curve = lambda late: {"J-lens": {"staying": [late if l >= 24 else 0.02 for l in layers]}}
    assert workspace_layers.later_is_higher([curve(0.04)] * 10 + [curve(0.01)] * 2, layers) == 10
    print("ok    mean state: taken from the other prompts only; the confirmation rule")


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


class ThinkingModel(FakeModel):
    """Answers two-step questions only while a hidden word is the lens's top word at layer 20."""
    n_streams = STREAMS
    hidden = VOCAB - 1                              # the word it must think of

    def __init__(self, lens, answers):
        super().__init__()
        self.lens, self.answers = lens, answers

    def piece(self, token):
        return {i: w for w, i in self.words.items()}.get(token, f"w{token}")

    def run(self, prompt, max_new_tokens=0, edits=None, edit_new_tokens=True):
        tokens = self.tokenize(prompt) if isinstance(prompt, str) else list(prompt)
        assert not (edits and edit_new_tokens), "edits must stay on the prompt"
        noise = np.random.default_rng(len(tokens))
        states = {l: noise.normal(size=(len(tokens), WIDTH * STREAMS)).astype(np.float32) for l in range(40)}
        wanted = self.lens.unembed[self.hidden]
        states[20][-1] = np.linalg.pinv(self.lens.J(20)) @ (50 * wanted)
        clean = {l: h.copy() for l, h in states.items()}
        for layer, edit in (edits or {}).items():
            states[layer] = edit(states[layer], list(range(len(tokens))))
            assert (states[layer][0] == clean[layer][0]).all(), "the first word must never be edited"
            one_new_word = np.ones((1, WIDTH * STREAMS), np.float32)
            assert (edit(one_new_word, [len(tokens)]) == one_new_word).all()
        thinking = wanted @ (self.lens.J(20) @ states[20][-1]) > 25
        text = prompt if isinstance(prompt, str) else ""
        kind, answer = self.answers.get(text.rstrip(), ("text", "words"))
        said = answer if thinking or kind == "one-step" else "nothing"
        # like Qwen: a bare space first, then the digit
        top = " " if said[0].isdigit() and not text.endswith(" ") else said if text.endswith(" ") else " " + said
        first = np.zeros(VOCAB, np.float32)
        first[self.tokenize(top)[0]] = 20
        return Namespace(prompt_tokens=tokens, residuals=clean, first_logits=first, text=f" {said}.")


def check_answers():
    """Spellings of an answer, and the bare space before digits."""
    model = ThinkingModel(None, {})
    pieces = lambda answer: {model.piece(t) for t in answer_starts(model, answer)}
    assert pieces("Paris") == {"Paris", " Paris", "paris", " paris"}
    assert {"8", "eight", " eight", "Eight", " Eight"} == pieces("8") == pieces("eight")
    assert plain(" Eight") == plain("8") and plain(" Paris") == plain("paris")
    scores = np.log(np.array([0.5, 0.2, 0.2, 0.1], np.float32))
    assert abs(log_probability(scores, [1, 2]) - np.log(0.4)) < 1e-6
    print("ok    answers: spellings, first tokens and probability")


def check_remove_jspace():
    # --- The second score: the answer counts anywhere in the text, as a whole word ---
    assert remove_jspace.mentions(" called Ottawa.", "Ottawa") and remove_jspace.mentions(" has 8 legs", "eight")
    assert not remove_jspace.mentions(" Parisian", "Paris")

    lens = FakeLens()
    lens.unembed = (lens.unembed / np.linalg.norm(lens.unembed.astype(float), axis=1, keepdims=True)).astype(np.float32)
    # --- After the edit nothing is left along the removed directions, and the rest is untouched ---
    h = rng.normal(size=(7, WIDTH * STREAMS)).astype(np.float32)
    words = rng.integers(0, VOCAB, (1, 6, 3))
    changes = {}
    edits = recorded(remove_jspace.removal_edits(lens, [5], words), changes)
    out = edits[5](h, list(range(7)))
    assert (out[0] == h[0]).all(), "the first word must never be edited"
    for p in range(6):
        directions = lens.unembed[words[0, p]] @ lens.J(5)
        assert np.abs(directions @ out[p + 1]).max() < 1e-4 * np.linalg.norm(directions) * np.linalg.norm(h[p + 1])
        inside = np.linalg.lstsq(directions.T, out[p + 1] - h[p + 1], rcond=None)[1]
        assert inside.size == 0 or inside.max() < 1e-6, "changed something outside the directions"
    # --- The shuffled twin: same size per word and stream, no longer the same direction ---
    twin = shuffled_replay(changes, STREAMS, seed=1)[5](h, list(range(7))) - h
    size = lambda x: np.linalg.norm(x.reshape(7, STREAMS, WIDTH), axis=2)
    assert np.allclose(size(twin), size(changes[5]), atol=1e-4) and not np.allclose(twin, changes[5], atol=1e-2)
    assert (twin[0] == 0).all()

    # --- Another spelling of the answer is never removed, however high the lens ranks it ---
    model = ThinkingModel(lens, {})
    paris, spaced = model.tokenize("Paris")[0], model.tokenize(" Paris")[0]
    state = np.stack([np.linalg.pinv(lens.J(5)) @ (50 * lens.unembed[t]) for t in (paris, paris, spaced)])
    clean = Namespace(prompt_tokens=[1, 2, 3], residuals={5: state.astype(np.float32)})
    gone = remove_jspace.words_to_remove(model, lens, clean, [5], 10, keep=[spaced])
    assert gone.shape == (1, 2, 10) and not set(gone.ravel().tolist()) & {paris, spaced}
    assert paris in remove_jspace.words_to_remove(model, lens, clean, [5], 10, keep=[7])[0, 0]

    # --- Start to end with a model that needs the hidden word for two-step questions only ---
    prompts = remove_jspace.load_prompts()
    assert not any(i["name"].startswith("first_letter") for i in prompts["one-step"])
    answers = {i["prompt"]: (kind, i["answer"]) for kind, items in prompts.items() if kind != "text" for i in items}
    args = Namespace(model="qwen4", band=(18, 22), top=3, n_ctx=128, limit=8)
    old_root = report_tests.ROOT
    with tempfile.TemporaryDirectory() as folder:
        report_tests.ROOT = Path(folder)
        try:
            remove_jspace.run_all(ThinkingModel(lens, answers), lens, args, report_tests.Trials("fake"))
            rows = report_tests.Trials("fake").rows
            assert len(rows) == 1 + 3 * 8 and not any("skip" in r for r in rows)
            two = [r for r in rows if r.get("kind") == "two-step"]
            assert any(r["prompt"].endswith(" ") for r in two), "digits: the space must join the prompt"
            assert not any(remove_jspace.is_right(r, "real") for r in two)
            assert sum(remove_jspace.is_right(r, "random words") for r in two) >= 5
            assert all(remove_jspace.is_right(r, "real") for r in rows if r.get("kind") == "one-step")
            assert all(r["clean"]["log-probability of answer"] > r["real"]["log-probability of answer"] for r in two)
            for r in two:       # real and shuffled changes are equally large at every layer
                assert all(abs(r["real"]["change"][l] - v) < 0.01 for l, v in r["shuffled"]["change"].items())
            remove_jspace.run_all(None, lens, args, report_tests.Trials("fake"))    # all done: no model needed
            remove_jspace.summary(rows)
        finally:
            report_tests.ROOT = old_root

    # --- The rule ---
    yes = lambda n, size: np.arange(size) < n
    edits = lambda real, control, size: {"real": yes(real, size), "random words": yes(control, size),
                                         "shuffled": yes(control, size)}
    def rule(two, one, two_second=None, one_second=None):
        return remove_jspace.apply_rule(edits(*two, 30), edits(*one, 20), edits(*(two_second or two), 30),
                                        edits(*(one_second or one), 20))
    assert rule((6, 28), (18, 20)) == "PASS"
    assert rule((6, 28), (18, 20), (27, 30), (19, 20)) == "PARTLY"
    assert rule((6, 28), (5, 20)) == "GENERAL DAMAGE"
    assert rule((6, 10), (18, 20)) == "FAIL"          # controls hurt nearly as much
    assert rule((25, 30), (20, 20)) == "FAIL"         # hardly any effect
    print("ok    removing the J-space: the edit, its twin, protected answers, saving, resuming, the rule")


def check_list_capacity():
    # --- Counting: words 0 and 2 of the list are shown at every comma, control word 1 as well ---
    ranks = np.full((4, 8), 100)
    ranks[:, [0, 2, 5]] = 25
    c = list_capacity.counts(ranks, 4)
    assert c["read"] == [1, 1, 2, 2] and c["control"] == [0, 1, 1, 1]
    assert c["first half"] == [1, 1, 1, 1] and c["second half"] == [0, 0, 1, 1]
    assert c["share of unread shown"][:3] == [1 / 3, 1 / 2, 0] and c["share of unread shown"][3] is None

    # --- A fake model that holds the last 3 words read, at layer 20 ---
    lens = FakeLens()
    lens.unembed = (lens.unembed / np.linalg.norm(lens.unembed.astype(float), axis=1, keepdims=True)).astype(np.float32)
    def plant(model, tokens, states):
        for h in states.values():
            h *= 0.01
        for position in range(3, len(tokens), 2):
            read = [tokens[p] for p in range(position - 1, 1, -2)][:3]
            # one word per layer, so that each is the top word somewhere in the band
            for layer, token in zip((20, 21, 22), read):
                states[layer][position] = np.linalg.pinv(lens.J(layer)) @ (50 * lens.unembed[token])
    old_root = report_tests.ROOT
    with tempfile.TemporaryDirectory() as folder:
        report_tests.ROOT = Path(folder)
        try:
            model, args = FakeModel(plant), Namespace(model="qwen4", limit=3, n_ctx=128)
            lists = list_capacity.make_lists(list_capacity.word_pools(model))
            assert len(lists) == 16 and all(len(x["words"]) == len(x["control"]) == 40 for x in lists)
            assert not any(set(x["words"]) & set(x["control"]) for x in lists)
            list_capacity.run_all(model, lens, args, report_tests.Trials("fake"))
            rows = report_tests.Trials("fake").rows
            assert len(rows) == 4 and model.runs == 3
            with np.load(Path(folder) / "results/report_tests/fake/unrelated_0.npz") as saved:
                ranks, layers = saved["J_lens"], list(saved["layers"])
            for comma in range(3, 40):       # the word just read, the one before, and one more
                assert [ranks[layers.index(l), comma, comma - k] for k, l in enumerate((20, 21, 22))] == [1, 1, 1]
            list_capacity.run_all(model, lens, args, report_tests.Trials("fake"))
            assert model.runs == 3, "finished lists must not run again"
            list_capacity.summary(rows, Path(folder) / "results/report_tests/fake")
        finally:
            report_tests.ROOT = old_root

    # --- The two wording controls ---
    ranks = np.full((40, 80), 100)
    ranks[19, :10] = ranks[24, :4] = 1                    # 10 old words shown at comma 20, 4 at comma 25
    assert list_capacity.fading([ranks]) == (10, 4)
    own, other = np.full((40, 80), 100), np.full((40, 80), 100)
    own[9:20, 20:40], other[9:20, 20:30] = 1, 1           # words 21 to 40 all shown, and half of them
    shares = list_capacity.shown_before_reading([own], [other])
    assert 0.7 < shares[0] < 1 and shares[1] == 0.5, "words 11 to 20 are unread too, but not shown"

    # --- The rule ---
    flat, nothing = np.minimum(np.arange(1, 41), 6.0), np.zeros(40)
    evicted = np.r_[np.arange(1, 21), np.maximum(20 - 3 * np.arange(1, 21), 0)].astype(float)
    kept = np.r_[np.arange(1, 21), np.full(20, 20)].astype(float)
    everything = np.arange(1, 41).astype(float)
    rule = lambda *a: list(list_capacity.apply_rule(*a).values())
    assert rule(flat, nothing, everything, evicted) == ["yes", "yes", "yes"]
    assert rule(everything, nothing, everything, kept) == ["no", "no", "no"]
    assert rule(nothing, nothing, everything, nothing) == ["nothing held", "no", "cannot be judged"]
    assert rule(flat, flat, flat, evicted) == ["nothing held", "no", "yes"]        # no more than control
    print("ok    list capacity: lists, commas, counting, saving, the rule")


class SwapModel(ThinkingModel):
    """Holds the hidden word at layer 20; its answer follows whichever swap word is stronger there."""

    def __init__(self, lens, questions, prefix_gain):
        super().__init__(lens, {})
        self.questions, self.gain, self.edited = questions, prefix_gain, set()

    def run(self, prompt, max_new_tokens=0, edits=None, edit_new_tokens=True):
        tokens = self.tokenize(prompt)
        question = next(q for q in self.questions if q["prompt"].rstrip() in prompt)
        first = len(tokens) - len(self.tokenize(prompt[prompt.index(question["prompt"].rstrip()):]))
        assert not (edits and edit_new_tokens), "edits must stay on the prompt"
        src, dst = (self.lens.unembed[self.tokenize(" " + question[k])[0]] for k in ("intermediate", "swap_to"))
        noise = np.random.default_rng(len(tokens))
        states = {l: noise.normal(size=(len(tokens), WIDTH * STREAMS)).astype(np.float32) for l in range(40)}
        states[20][-1] = np.linalg.pinv(self.lens.J(20)) @ (10 * src)
        clean = {l: h.copy() for l, h in states.items()}
        for layer, edit in (edits or {}).items():
            states[layer] = np.asarray(edit(states[layer], list(range(len(tokens)))))
            changed = np.where((states[layer] != clean[layer]).any(1))[0]
            assert not len(changed) or changed[0] >= first + 1, "only the question may change, without Fact"
            if np.abs(states[layer] - clean[layer]).max() > 1e-3:      # more than leftover rounding
                assert changed[0] == first + 1, "every word of the question must change"
        reading = self.lens.J(20) @ states[20][-1]
        lead = float(reading @ (dst - src)) * (self.gain if first else 1.0)
        answer = question["answer"]
        bare = answer[0].isdigit() and not prompt.endswith(" ")
        form = (lambda w: w) if prompt.endswith(" ") else (lambda w: " " + w)
        scores = np.zeros(VOCAB, np.float32)
        if bare:
            scores[self.tokenize(" ")[0]] = 30
        else:
            scores[self.tokenize(form(answer))[0]] = 20
            scores[self.tokenize(form(question["swap_answer"]))[0]] = 20 + lead
        return Namespace(prompt_tokens=tokens, residuals=clean, first_logits=scores, text=" text")


def check_prefix_test():
    lens = FakeLens()
    lens.unembed = (lens.unembed / np.linalg.norm(lens.unembed.astype(float), axis=1, keepdims=True)).astype(np.float32)
    questions, old_root = prefix_test.load_questions(), report_tests.ROOT
    words = {}
    for gain in (1.0, 3.0):
        with tempfile.TemporaryDirectory() as folder:
            report_tests.ROOT = Path(folder)
            try:
                args = Namespace(model="qwen4", limit=12, n_ctx=128)
                model = SwapModel(lens, questions, gain)
                prefix_test.run_all(model, lens, args, report_tests.Trials("fake"))
                rows = report_tests.Trials("fake").rows
                used = [r for r in rows if "plain" in r]
                assert len(used) == 12 and all(r["prefix"]["first"] >= 24 for r in used)
                # the question is the same in both versions, digits with the bare space in both
                assert all(r["prefix"]["prompt"].endswith(r["plain"]["prompt"]) for r in used)
                assert any(r["plain"]["prompt"].endswith(" ") for r in used)
                prefix_test.run_all(model, lens, args, report_tests.Trials("fake"))
                assert len(report_tests.Trials("fake").rows) == len(rows)
                prefix_test.summary(rows)
                words[gain] = [np.mean([prefix_test.effect(r, v) for r in used]) for v in prefix_test.VERSIONS]
            finally:
                report_tests.ROOT = old_root
    assert words[1.0][0] > 0 and words[3.0][1] > 2 * words[3.0][0], "a prefix that helps must show"

    # --- The rule, and the two statistics behind it ---
    noise = np.random.default_rng(5).normal(size=40)
    noise -= noise.mean()
    word = lambda mean, spread, margin: prefix_test.judge(mean + spread * noise, margin)[0]
    assert word(2, 1, 1) == "MATTERS" and word(0, 1, 1) == "DOES NOT MATTER"
    assert word(0.5, 0.5, 1) == "REAL BUT TOO SMALL TO MATTER" and word(0.3, 4, 1) == "OPEN"
    print("ok    prefix test: only the question is edited, both versions match, the rule")


def check_logit_direction():
    """The gradient must match small steps through the real mix_streams formula."""
    pick, low = np.random.default_rng(1), 5
    lens = Namespace(eps=1e-6, unembed=pick.normal(size=(20, WIDTH)), mixer={
        "norm": pick.normal(size=(STREAMS, WIDTH)), "down": pick.normal(size=(low, STREAMS * WIDTH)),
        "up": pick.normal(size=(STREAMS * WIDTH, low))})
    states, token, step = pick.normal(size=(6, STREAMS * WIDTH)) * 3, 7, 1e-5
    found = logit_directions(lens, states, [3, token])[1]
    score = lambda h: play.Lens.mix_streams(lens, h) @ lens.unembed[token]
    slopes = np.array([(score(states + step * e) - score(states - step * e)) / (2 * step)
                       for e in np.eye(STREAMS * WIDTH)]).mean(1)
    assert np.allclose(found, slopes / np.linalg.norm(slopes), atol=1e-4)
    print("ok    logit direction: equals small steps through the mixer")


def check_without_words():
    """Nothing is left along the answers' directions, nothing else is touched, nothing is worked out again."""
    lens = FakeLens()
    changes = {l: rng.normal(size=(6, WIDTH * STREAMS)).astype(np.float32) for l in (5, 9)}
    changes[5][0] = 0
    tokens = [11, 12, 11]                       # one word twice: spellings may point the same way
    trimmed = without_words(lens, changes, tokens)
    for layer in changes:
        directions = np.stack([lens.concept(layer, t) for t in (11, 12)])
        assert np.abs(trimmed[layer] @ directions.T).max() < 1e-4
        taken = changes[layer] - trimmed[layer]
        rest = taken - (taken @ np.linalg.pinv(directions)) @ directions
        assert np.abs(rest).max() < 1e-4, "took away more than the answers' directions"
    assert (trimmed[5][0] == 0).all()
    h, edit = rng.normal(size=(6, WIDTH * STREAMS)).astype(np.float32), replay(trimmed)[5]
    assert np.allclose(edit(h, list(range(6))), h + trimmed[5]) and (edit(h[:1], [6]) == h[:1]).all()
    print("ok    answer part: only the answers' directions leave the recorded change")


def check_j_against_logit():
    lens = FakeLens()
    lens.unembed = (lens.unembed / np.linalg.norm(lens.unembed.astype(float), axis=1, keepdims=True)).astype(np.float32)
    pick = np.random.default_rng(2)
    lens.eps, lens.mixer = 1e-6, {"norm": np.ones((STREAMS, WIDTH)), "down": pick.normal(size=(5, STREAMS * WIDTH)) * 0.1,
                                  "up": pick.normal(size=(STREAMS * WIDTH, 5)) * 0.1}
    questions = prefix_test.load_questions()

    class Model(SwapModel):
        def run(self, prompt, *more, **named):
            if isinstance(prompt, str):
                return super().run(prompt, *more, **named)
            return Namespace(residuals={l: np.random.default_rng(l).normal(size=(len(prompt), WIDTH * STREAMS))
                                        .astype(np.float32) for l in range(40)})     # a WikiText prompt

    old_root = report_tests.ROOT
    with tempfile.TemporaryDirectory() as folder:
        report_tests.ROOT = Path(folder)
        try:
            for limit in (2, 6):
                args = Namespace(model="qwen4", limit=limit, n_ctx=128, prompts=8)
                j_against_logit.run_all(Model(lens, questions, 1.0), lens, args, report_tests.Trials("fake"))
            rows = report_tests.Trials("fake").rows
            j_against_logit.summary(rows)
        finally:
            report_tests.ROOT = old_root
    used = [r for r in rows if "versions" in r and "skip" not in r]
    assert len(used) == 6 and all(r["place"] % 2 == 1 for r in used)
    size = lambda r, version: np.array(list(r["versions"][version]["change"].values()))
    for r in used:
        assert np.allclose(size(r, "logit, equal length"), size(r, "J"), rtol=0.01)
        for version in j_against_logit.VERSIONS:
            if version.endswith("shuffled"):
                assert np.allclose(size(r, version), size(r, version.removesuffix(", shuffled")), atol=0.02)
    assert np.mean([j_against_logit.score(r, "J") for r in used]) > 10

    # --- The rule on made-up numbers ---
    noise = np.random.default_rng(3).normal(size=(20, 12)) * 0.3
    def rule(j, as_is, equal, j_rest=2, logit_rest=0):
        means = {"J": j, "logit": as_is, "logit, equal length": equal, "J, answers removed": j_rest,
                 "logit, answers removed, equal length": logit_rest}
        rows = [{"clean": {"log p new": 0, "log p old": 0}, "versions": {
            v: {"log p new": means.get(v, 0) + noise[i, k], "log p old": 0}
            for k, v in enumerate(j_against_logit.VERSIONS)}} for i in range(20)]
        return j_against_logit.apply_rule(rows)[:2]
    assert rule(3, 0, 0) == ("J MORE CAUSAL", True) and rule(0, 3, 3, 0, 2) == ("LOGIT MORE CAUSAL", False)
    assert rule(3, 0, 3)[0].startswith("PARTLY") and rule(3, 3, 3)[0] == "NO DIFFERENCE SHOWN"
    assert rule(3, 0, 6)[0].startswith("DEPENDS ON LENGTH")
    print("ok    J against logit: halves, equal lengths, twins, saving, the rule")


def check_active_words():
    pick = np.random.default_rng(4)
    # --- Weights: as good as trying every group of directions ---
    for _ in range(50):
        A, target = pick.normal(size=(6, 5)), pick.normal(size=6)
        found = active_words.best_weights(A.T @ A, A.T @ target, np.zeros(5))
        best = np.sum(target ** 2)
        for size in range(1, 6):
            for group in map(list, itertools.combinations(range(5), size)):
                w = np.linalg.lstsq(A[:, group], target, rcond=None)[0]
                if w.min() >= 0:
                    best = min(best, np.sum((A[:, group] @ w - target) ** 2))
        assert found.min() >= 0 and np.sum((A @ found - target) ** 2) < best + 1e-9

    # --- Random set: directions of length one, and best() finds the best of them ---
    random = active_words.RandomSet(150, 64)
    everything = random.directions(np.arange(150))
    assert np.allclose(np.linalg.norm(everything, axis=1), 1, atol=1e-5)
    x = pick.normal(size=(9, 64))
    ids, fit = random.best(x)
    assert (ids == (x @ everything.T).argmax(1)).all() and np.allclose(fit, (x @ everything.T).max(1), atol=1e-5)

    # --- Word set: the same directions and fits as working in the full space of h ---
    matrices = {l: pick.normal(size=(40, 160)).astype(np.float32) for l in (5, 10)}
    big = Namespace(unembed=pick.normal(size=(3000, 40)).astype(np.float16), J=lambda layer: matrices[layer])
    full = {l: big.unembed.astype(float) @ matrices[l] for l in matrices}
    full = {l: v / np.linalg.norm(v, axis=1, keepdims=True) for l, v in full.items()}
    words = active_words.WordSet(big, (5, 10), big.unembed)
    # plant 3 words in layer 5, pure noise in layer 10
    planted = pick.choice(3000, 3, replace=False)
    h = np.stack([pick.uniform(4, 6, (4, 3)) @ full[5][planted], pick.normal(size=(4, 160))]).astype(np.float32)
    x, total = words.coordinates(h), (h.astype(float) ** 2).sum(-1).reshape(-1)
    ids, fit = words.best(x)
    expected = np.concatenate([h[i] @ full[l].T for i, l in enumerate((5, 10))])
    assert (ids == expected.argmax(1)).all() and np.allclose(fit, expected.max(1), atol=1e-2)
    shares, ids = active_words.pursue(words, x, total, 12)
    assert (np.diff(shares, axis=1) > -1e-6).all() and shares.max() < 1 + 1e-6
    assert shares[:4, -1].min() > 0.95 and shares[4:, -1].max() < 0.5
    # a greedy search may miss a planted word now and then, but not often
    assert np.mean([len(set(planted) & set(row)) for row in ids[:4]]) >= 2
    # --- The same picks as the plainest version: full space, all directions at once ---
    for row, start, vectors in ((0, h[0, 0], full[5]), (5, h[1, 1], full[10])):
        missing, picks = start.astype(float), []
        for _ in range(8):
            picks.append(int((vectors @ missing).argmax()))
            V = vectors[picks]
            missing = start - active_words.best_weights(V @ V.T, V @ start, np.zeros(len(picks))) @ V
        assert picks == list(ids[row][:8])

    # --- Mixes: other vectors with the same spread ---
    with tempfile.TemporaryDirectory() as folder:
        stretched = big.unembed * np.arange(1, 41, dtype=np.float16)
        mixes = active_words.random_mixes(stretched, Path(folder) / "m.npy")
        assert np.corrcoef(np.array(mixes, float).std(0), np.arange(1, 41))[0, 1] > 0.99
        del mixes

    # --- The mean comes from the other prompts ---
    states, means = np.zeros((1, 3, 2, 4)), np.arange(3.0).reshape(1, 3, 1) * np.ones((1, 3, 4))
    assert (active_words.take_mean_away(states, means)[0, :, 0, 0] == [-1.5, -1.0, -0.5]).all()

    # --- Occupancy and the rule ---
    steps = lambda n: np.cumsum(np.r_[np.full(n, 0.004), np.full(64 - n, 0.0005)])
    control = np.full(64, 0.001).cumsum()
    assert active_words.occupancy(steps(25), control) == 26 and active_words.occupancy(steps(64), control) == 64
    one_dip = np.cumsum(np.r_[0.004, 0.0005, np.full(20, 0.004), np.full(42, 0.0005)])
    assert active_words.occupancy(one_dip, control) == 23, "a single weak word does not end it"
    layer = active_words.compare(np.tile(steps(25), (100, 1)), np.tile(control, (100, 1)))
    assert layer[0] == 26 and 0.07 < layer[2] < 0.08
    good, few, much = (25, 0.1, 0.05, 0.04, 0.06), (2, 0.1, 0.05, 0.04, 0.06), (25, 0.5, 0.3, 0.2, 0.4)
    assert active_words.apply_rule([good] * 4 + [few], [good] * 5) == ("REPLICATES", "REPLICATES")
    assert active_words.apply_rule([good] * 5, [few] * 5)[0].startswith("PARTLY")
    assert active_words.apply_rule([few] * 5, [few] * 5)[0] == "FAILED"
    assert active_words.apply_rule([good] * 4 + [much], [good] * 5)[1] == "FAILED"

    # --- Start to end, saving and resuming ---
    lens, old_root, closed = FakeLens(), report_tests.ROOT, []

    class Model(FakeModel):
        def close(self):
            closed.append(True)
    with tempfile.TemporaryDirectory() as folder:
        report_tests.ROOT = Path(folder)
        try:
            args = Namespace(model="qwen4", most=5, n_ctx=128)
            for _ in range(2):
                active_words.run_all(Model, lens, args, report_tests.Trials("fake"))
            rows = report_tests.Trials("fake").rows
            assert len(rows) == 7 and len(closed) == 1, "a finished test must not open the model again"
            assert not (Path(folder) / "results/report_tests/fake/random_mixes.npy").exists()
            active_words.summary(rows)
        finally:
            report_tests.ROOT = old_root
    print("ok    active words: weights, the three sets, planted words found, occupancy, the rule")


def check_layer_scan():
    lens = FakeLens()
    lens.unembed = (lens.unembed / np.linalg.norm(lens.unembed.astype(float), axis=1, keepdims=True)).astype(np.float32)
    old_root = report_tests.ROOT
    with tempfile.TemporaryDirectory() as folder:
        report_tests.ROOT = Path(folder)
        try:
            # the model's hidden word sits at layer 20, so only ranges with layer 20 may work
            model = SwapModel(lens, prefix_test.load_questions(), 1.0)
            args = Namespace(model="qwen4", limit=2, n_ctx=128, prefix=False)
            swap_layer_scan.run_all(model, lens, args, report_tests.Trials("fake"))
            rows = report_tests.Trials("fake").rows
            assert "(choice)" not in {r["id"] for r in rows} and len(swap_layer_scan.used_rows(rows, "choose")) == 2
            args.limit = None
            swap_layer_scan.run_all(model, lens, args, report_tests.Trials("fake"))
            rows = report_tests.Trials("fake").rows
        finally:
            report_tests.ROOT = old_root
    first, second = (swap_layer_scan.used_rows(rows, half) for half in ("choose", "confirm"))
    assert len(first) > 30 and len(second) > 30
    assert all(r["place"] % 2 == 0 for r in first) and all(r["place"] % 2 == 1 for r in second)
    choice = next(r for r in rows if r["id"] == "(choice)")
    (start, end), (a, b) = (swap_layer_scan.WINDOWS[choice[k]] for k in ("winner", "rival"))
    assert start <= 20 <= end and (b < start or a > end)
    assert abs(swap_layer_scan.gain(first, "4-11")).max() < 1e-3, "layer 20 was not touched"
    # the choice uses the first half only, and the band is not part of it
    assert all("15-36" not in r["ranges"] for r in first)
    assert max(rows.index(r) for r in first) < rows.index(choice) < min(rows.index(r) for r in second)
    for r in second:
        assert r["unrelated word"].lower() not in r["prompt"].lower().split()
        for runs in r["ranges"].values():       # each twin is as large as the change it is made from
            for twin, of in (("shuffled", "real"), ("answer removed, shuffled", "answer removed")):
                if twin in runs:
                    assert all(abs(runs[twin]["change"][l] - v) < 0.02 for l, v in runs[of]["change"].items())
    swap_layer_scan.summary(rows)

    # --- The rule on made-up numbers ---
    noise = np.random.default_rng(3).normal(size=(30, 12)) * 0.3
    def made(real=3, unrelated=0, rival=0, band=1, removed=2, only_old_falls=False):
        def run(gain, i, j):
            moved = gain + noise[i, j]
            return {"log p new": -5 + (0 if only_old_falls else moved), "log p old": -1 - (moved if only_old_falls else 0)}
        versions = lambda gain, i, j: {"real": run(gain, i, j), "shuffled": run(0, i, j + 1), "unrelated": run(unrelated, i, j + 2),
                                       "answer removed": run(removed, i, j + 3), "answer removed, shuffled": run(0, i, j + 4)}
        rows = [{"clean": {"log p new": -5, "log p old": -1}, "ranges": {
            "20-27": versions(real, i, 0), "4-11": versions(rival, i, 5), "15-36": versions(band, i, 6)}} for i in range(30)]
        return {k: all(t[-1] for t in v) for k, v in swap_layer_scan.apply_rule(rows, "20-27", "4-11").items()}
    assert all(made().values())
    assert not made(unrelated=3)["WORKS"] and not made(only_old_falls=True)["WORKS"]
    assert not made(rival=3)["LOCATED"] and not made(band=3)["FITS BETTER"]
    assert not made(removed=0)["REASONS ON"] and made(removed=0)["WORKS"]
    print("ok    layer scan: halves kept apart, the choice comes first, the right layers win, the rule")


def check_tiny_push():
    # --- Size: about one rounding step, the wanted length, new numbers for a new seed ---
    h, moved = rng.normal(size=(5, WIDTH * STREAMS)).astype(np.float32) * 100, []
    changes = [tiny_push.push(seed, moved)[1](h, range(5)).astype(float) - h for seed in (0, 1)]
    ratio = np.linalg.norm(changes[0], axis=1) / np.linalg.norm(h, axis=1)
    assert 0.5e-7 < ratio.min() and ratio.max() < 2e-7 and min(moved) > 0.3
    assert not np.allclose(changes[0], changes[1], atol=0)

    class Wobbly(SwapModel):
        """Any push at all moves the answer's score by a random amount of size 0.5."""
        def run(self, prompt, max_new_tokens=0, edits=None, edit_new_tokens=True):
            run = super().run(prompt)
            for edit in (edits or {}).values():
                state = edit(run.residuals[1], list(range(len(run.prompt_tokens))))
                seed = int(np.abs(state.astype(float) - run.residuals[1]).sum() * 1e12) % 2 ** 32
                run.first_logits[run.first_logits.argsort()[-2]] += np.random.default_rng(seed).normal() * 0.5
            return run

    lens, old_root = FakeLens(), report_tests.ROOT
    with tempfile.TemporaryDirectory() as folder:
        report_tests.ROOT = Path(folder)
        try:
            args = Namespace(model="qwen4", limit=20, seeds=2, n_ctx=128)
            for _ in range(2):       # the second time everything is done already
                tiny_push.run_all(Wobbly(lens, prefix_test.load_questions(), 1.0), args, report_tests.Trials("fake"))
            rows = report_tests.Trials("fake").rows
        finally:
            report_tests.ROOT = old_root
    assert len(rows) == 1 + 20 * 3 + 5
    tiny_push.summary(rows)
    print("ok    tiny push: size, saving, resuming")


class LanguageModel(ThinkingModel):
    """Reads the language at layer 20 for author, hello and name; continues and compares without it."""
    says = {"name": {c: c for c in language_swap.CYCLE}, "hello": {c: w[0] for c, w in language_swap.HELLO.items()},
            "author": {"French": "Hugo", "German": "Goethe", "Spanish": "Cervantes", "Italian": "Dante"},
            "continue": {"French": "et elle était dans la maison", "German": "und er war mit dem Hund",
                         "Spanish": "y el perro era muy viejo", "Italian": "e il cane era nella casa"}}

    def __init__(self, lens, data):
        super().__init__(lens, {})
        self.data = data

    def run(self, prompt, max_new_tokens=0, edits=None, edit_new_tokens=True):
        tokens = self.tokenize(prompt)
        assert not (edits and edit_new_tokens)
        start = lambda p: p["text"].split(". ", 1)[0]
        passage = next(p for p in self.data["passages"] if start(p) in prompt)
        languages = {c: self.lens.unembed[self.tokenize(" " + c)[0]] for c in language_swap.CYCLE}
        states = {l: np.random.default_rng(l).normal(size=(len(tokens), WIDTH * STREAMS)).astype(np.float32)
                  for l in range(40)}
        states[20][-1] = np.linalg.pinv(self.lens.J(20)) @ (50 * languages[passage["category"]])
        clean = {l: h.copy() for l, h in states.items()}
        end_of_passage = len(self.tokenize(prompt[:prompt.index(passage["text"][-15:]) + 15]))
        for layer, edit in (edits or {}).items():
            states[layer] = np.asarray(edit(states[layer], list(range(len(tokens)))))
            changed = np.where((states[layer] != clean[layer]).any(1))[0]
            assert not len(changed) or changed[0] >= end_of_passage, "the passage must not be edited"
        reading = self.lens.J(20) @ states[20][-1]
        held = max(languages, key=lambda c: float(reading @ languages[c]))
        questions = {"name": "Which language", "author": "famous author", "hello": "word for hello",
                     "continue": "Continue it", "oddity": "Is one sentence"}
        task = next(t for t, words in questions.items() if words in prompt)
        if task == "oddity":
            text = "Yes" if any(odd in prompt for odd in language_swap.ODD_SENTENCES.values()) else "No"
        else:
            text = self.says[task][passage["category"] if task == "continue" else held]
        first = np.zeros(VOCAB, np.float32)
        first[self.tokenize(text)[0]] = 20
        return Namespace(prompt_tokens=tokens, residuals=clean, first_logits=first, text=text)


def check_language_swap():
    data = json.loads((report_tests.PROMPTS / "selectivity-language.json").read_text(encoding="utf-8"))
    # --- The judge knows every passage and every sentence we put in ---
    third = {"fr": "Spanish", "de": "Italian", "es": "French", "it": "German"}
    for p in data["passages"]:
        assert language_swap.language_of(p["text"]) == p["category"]
        assert language_swap.language_of(language_swap.ODD_SENTENCES[p["key"]]) == third[p["key"][:2]]
    judge = lambda task, text: language_swap.judge(task, text, "Spanish", "Italian", data["authors"])
    assert judge("author", "Garcia Marquez") == judge("author", "García Márquez") == "old"
    assert judge("author", "Dante Alighieri") == "new" and judge("author", "Shakespeare") == "neither"
    assert judge("hello", "**Hola**") == "old" and judge("hello", "Ciao!") == "new"
    assert judge("oddity", "Yes.") == "old" and judge("oddity", "Not sure") == "neither"
    assert judge("continue", "zzz qqq") == "neither"

    lens = FakeLens()
    lens.unembed = (lens.unembed / np.linalg.norm(lens.unembed.astype(float), axis=1, keepdims=True)).astype(np.float32)
    old_root = report_tests.ROOT
    with tempfile.TemporaryDirectory() as folder:
        report_tests.ROOT = Path(folder)
        try:
            args = Namespace(model="qwen4", limit=None, n_ctx=256)
            for _ in range(2):          # the second time everything is done already
                language_swap.run_all(LanguageModel(lens, data), lens, args, report_tests.Trials("fake"))
            rows = report_tests.Trials("fake").rows
        finally:
            report_tests.ROOT = old_root
    assert len(rows) == 1 + 40 and not any("skip" in r for r in rows)
    size = lambda change: np.linalg.norm(list(change.values()))
    for r in rows[1:]:
        assert ("answer removed" in r) == (r["task"] in language_swap.FOLLOW)
        assert "answer removed" not in r or size(r["answer removed"]["change"]) < size(r["change"])
    assert all(r["real"]["fits"] == ("old" if r["task"] in language_swap.STAY else "new") for r in rows[1:])
    language_swap.summary(rows)

    # --- The rule ---
    def rule(author, hello, stay, twin, moved=1.0):
        some = lambda n, word, other: [word] * n + [other] * (8 - n)
        real = {"name": some(8, "new", "old"), "author": some(author, "new", "old"),
                "hello": some(hello, "new", "neither"), "continue": some(stay, "old", "new"),
                "oddity": some(8, "old", "new")}
        return language_swap.apply_rule({t: {"real": r, "shuffled": some(twin, "old", "neither")}
                                         for t, r in real.items()}, moved, 0.5)[0]
    assert rule(4, 4, 7, 8) == "PASS" and rule(3, 8, 8, 8) == "FAIL"
    assert rule(8, 8, 6, 8) == "FAIL" and rule(8, 8, 8, 7) == "FAIL"
    assert rule(8, 8, 8, 8, moved=0.5) == "CANNOT BE JUDGED"
    say = lambda *numbers: survival_wording(*numbers, "it reasons")
    assert say(4, 8, 0.1).startswith("it reasons") and say(4, 8, 0.9).startswith("it reasons")
    assert say(3, 8, 0.1).startswith("mostly a direct push") and "cannot be judged" in say(3, 8, 0.3)
    print("ok    language swap: the judge, only the question is edited, saving, the rule")


class FunctionModel(ThinkingModel):
    """Holds the argument at layer 20 on the last word, and answers for whichever argument is there."""
    stopped_after = None                 # to act out a run that breaks off

    def run(self, prompt, max_new_tokens=0, edits=None, edit_new_tokens=True):
        assert not (edits and edit_new_tokens)
        self.runs += 1
        if self.stopped_after and self.runs > self.stopped_after:
            raise KeyboardInterrupt
        tokens = self.tokenize(prompt)
        function, arg = next((f, a) for f in many_functions.load_functions() for a in f["args"]
                             if prompt.rstrip().endswith(f["template"].replace("{arg}", a)))
        first = len(tokens) - len(self.tokenize(function["template"].replace("{arg}", arg)
                                                + (" " if prompt.endswith(" ") else "")))
        vectors = {a: self.lens.unembed[self.tokenize(" " + a)[0]] for a in function["args"]}
        states = {l: np.random.default_rng(l).normal(size=(len(tokens), WIDTH * STREAMS)).astype(np.float32)
                  for l in range(40)}
        states[20][-1] = np.linalg.pinv(self.lens.J(20)) @ (50 * vectors[arg])
        clean = {l: h.copy() for l, h in states.items()}
        for layer, edit in (edits or {}).items():
            states[layer] = np.asarray(edit(states[layer], list(range(len(tokens)))))
            changed = np.where((states[layer] != clean[layer]).any(1))[0]
            assert not len(changed) or changed[0] >= max(first, 1), "never the very first word, nor the prefix"
            if np.abs(states[layer] - clean[layer]).max() > 1e-3:      # more than leftover rounding
                assert changed[0] == max(first, 1), "every word of the question must change"
        reading = self.lens.J(20) @ states[20][-1]
        held = max(vectors, key=lambda a: float(reading @ vectors[a]))
        # this model does not know what sharks live in
        answer = "water" if (function["name"], arg) == ("habitat", "shark") else function["answers"][held]
        answer = many_functions.SAME_NUMBER.get(answer, answer)
        top = answer if prompt.endswith(" ") else " " if answer[0].isdigit() else " " + answer
        scores = np.zeros(VOCAB, np.float32)
        scores[self.tokenize(top)[0]] = 20
        return Namespace(prompt_tokens=tokens, residuals=clean, first_logits=scores, text=f" {answer}.")


def check_many_functions():
    assert many_functions.begins_with(" 25. So", "twenty") and many_functions.begins_with(" Four", "4")
    assert many_functions.begins_with(" Valentine's Day", "Valentine") and not many_functions.begins_with("", "two")
    assert abs(many_functions.rank_correlation([1, 2, 3, 4], [1, 4, 9, 16]) - 1) < 1e-9
    assert many_functions.rank_correlation([1, 2, 3], [5, 5, 5]) == 0

    lens = FakeLens()
    lens.unembed = (lens.unembed / np.linalg.norm(lens.unembed.astype(float), axis=1, keepdims=True)).astype(np.float32)
    old_root, tables = report_tests.ROOT, {}
    for name, stop in (("whole", None), ("broken off", 50)):
        with tempfile.TemporaryDirectory() as folder:
            report_tests.ROOT = Path(folder)
            try:
                args = Namespace(model="qwen4", limit=None, n_ctx=128)
                model = FunctionModel(lens, {})
                model.stopped_after = stop
                try:
                    many_functions.run_all(model, lens, args, report_tests.Trials("fake"))
                except KeyboardInterrupt:
                    model.stopped_after = None
                    many_functions.run_all(model, lens, args, report_tests.Trials("fake"))
                tables[name] = report_tests.Trials("fake").rows
            finally:
                report_tests.ROOT = old_root
    rows = tables["whole"]
    strip = lambda rows: sorted((r["id"], r.get("text")) for r in rows)
    assert strip(rows) == strip(tables["broken off"]), "a run that broke off must end up the same"
    count = lambda kind: sum(r.get("kind") == kind for r in rows)
    # 63 right answers; pairs: 15 functions x 12, and 6 for the one with three right arguments
    assert count("normal") == 64 and count("swap") == count("answer removed") == 186 and count("shuffled") == 63
    assert all(r["gives new answer"] for r in rows if r.get("kind") == "swap")
    many_functions.summary(rows)

    # only the two questions that start with the argument get the neutral text
    long = {r["function"] for r in rows if r.get("kind") == "normal" and "\n" in r["prompt"]}
    assert long == {"continent", "square"}
    # the digits of the bigger numbers count as starts of the answer
    digit = lambda answer, n: model.tokenize(n)[0] in many_functions.starts_of(model, answer)
    assert digit("twenty", "2") and digit("eighteen", "1") and digit("eighty", "8") and digit("six", "6")

    # --- The rule ---
    yes = lambda n: np.arange(48) < n
    def rule(*works, twin=0):
        names = ("countries", "months", "animals", "numbers")
        return many_functions.apply_rule(dict(zip(names, map(yes, works))), np.arange(64) < twin)
    assert rule(30, 25, 25, 2) == "PASS" and rule(30, 25, 25, 2, twin=4) == "IN BETWEEN"
    assert rule(35, 5, 5, 0) == "PARTLY" and rule(10, 5, 5, 5) == "FAIL" and rule(48, 48, 5, 5) == "IN BETWEEN"
    print("ok    many functions: pairs, twins, breaking off, both prompt versions, the rule")


def main():
    check_word_scan()
    check_staying()
    check_rule()
    check_prompt()
    check_without_mean()
    check_think_about()
    check_answers()
    check_remove_jspace()
    check_list_capacity()
    check_prefix_test()
    check_logit_direction()
    check_without_words()
    check_layer_scan()
    check_j_against_logit()
    check_active_words()
    check_tiny_push()
    check_language_swap()
    check_many_functions()
    print("PASS")


if __name__ == "__main__":
    main()
