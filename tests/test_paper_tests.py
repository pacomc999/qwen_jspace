"""Checks for the paper tests on made-up numbers (no model, a few seconds).

    .venv/Scripts/python tests/test_paper_tests.py
"""

import contextlib
import io
import itertools
import json
import re
import sys
import tempfile
import zlib
from argparse import Namespace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import language_swap  # noqa: E402
import active_words  # noqa: E402
import arithmetic_order  # noqa: E402
import asked_or_not  # noqa: E402
import asking_loads  # noqa: E402
import asking_pairs  # noqa: E402
import avoid_or_name  # noqa: E402
import concept_parts  # noqa: E402
import english_words  # noqa: E402
import experiment_tools  # noqa: E402
import four_streams  # noqa: E402
import ignition  # noqa: E402
import imagine_property  # noqa: E402
import j_against_logit  # noqa: E402
import list_capacity  # noqa: E402
import list_second_run  # noqa: E402
import logit_large_set  # noqa: E402
import many_functions  # noqa: E402
import middle_before_answer  # noqa: E402
import middle_step_parts  # noqa: E402
import one_layer_swap  # noqa: E402
import play  # noqa: E402
import protein_lens  # noqa: E402
import prefix_test  # noqa: E402
import remove_jspace  # noqa: E402
import repeat_switch  # noqa: E402
import report_tests  # noqa: E402
import rhyme_swap  # noqa: E402
import line_length  # noqa: E402
import name_templates  # noqa: E402
import scenario_reading  # noqa: E402
import search_results  # noqa: E402
import small_tasks  # noqa: E402
import strategy_from_other  # noqa: E402
import swap_layer_scan  # noqa: E402
import think_about  # noqa: E402
import tiny_push  # noqa: E402
import trim_control  # noqa: E402
import two_step_normal  # noqa: E402
import two_step_swaps  # noqa: E402
import two_tasks  # noqa: E402
import where_it_acts  # noqa: E402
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
    place = -1                                      # at which prompt word it does so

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
        states[20][self.place] = np.linalg.pinv(self.lens.J(20)) @ (50 * wanted)
        clean = {l: h.copy() for l, h in states.items()}
        for layer, edit in (edits or {}).items():
            states[layer] = edit(states[layer], list(range(len(tokens))))
            assert (states[layer][0] == clean[layer][0]).all(), "the first word must never be edited"
            one_new_word = np.ones((1, WIDTH * STREAMS), np.float32)
            assert (edit(one_new_word, [len(tokens)]) == one_new_word).all()
        thinking = wanted @ (self.lens.J(20) @ states[20][self.place]) > 25
        text = prompt if isinstance(prompt, str) else ""
        kind, answer = self.answers.get(text.rstrip(), ("text", "words"))
        said = answer if thinking or kind == "one-step" else "nothing"
        # like Qwen: a bare space first, then the digit
        top = " " if said[0].isdigit() and not text.endswith(" ") else said if text.endswith(" ") else " " + said
        first = np.zeros(VOCAB, np.float32)
        first[self.tokenize(top)[0]] = 20
        return Namespace(prompt_tokens=tokens, residuals=clean, first_logits=first, text=f" {said}.", new_tokens=[0] * 3)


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
    lens.unembed[[11, 12]] = lens.unembed[[10, 10]]             # 11: exactly the answer again
    lens.unembed[12] += 0.3 * lens.unembed[13]                  # 12: nearly the answer, like " skies" for " sky"
    lens.unembed[12] /= np.linalg.norm(lens.unembed[12])

    # --- The edit empties the words' directions but never touches the answer's score ---
    h = rng.normal(size=(7, WIDTH * STREAMS)).astype(np.float32)
    words, answer = rng.integers(20, VOCAB, (6, 3)), [10, 14]
    at_layer = {5: remove_jspace.Directions(lens, 5, answer)}
    changes = {}
    out = recorded(remove_jspace.removal_edits(at_layer, {5: words}, True), changes)[5](h, list(range(7)))
    assert (out[0] == h[0]).all(), "the first word must never be edited"
    before, after = ((x @ lens.J(5).T) @ lens.unembed[answer].T for x in (h, out))
    assert np.abs(before - after).max() < 1e-4, "the lens must read the answer as strongly as before"
    assert remove_jspace.answer_moved(at_layer, changes) < 1e-5
    for p in range(6):
        apart = at_layer[5].apart(words[p])
        assert np.abs(apart @ out[p + 1]).max() < 1e-4 * np.linalg.norm(h[p + 1])
        inside = np.linalg.lstsq(apart.T, out[p + 1] - h[p + 1], rcond=None)[1]
        assert inside.size == 0 or inside.max() < 1e-6, "changed something outside the directions"
    # the same word twice must not invent a new direction, which could touch the answer
    twice = recorded(remove_jspace.removal_edits(at_layer, {5: words[:, [0, 1, 1]]}, True), {})[5](h, list(range(7)))
    once = recorded(remove_jspace.removal_edits(at_layer, {5: words[:, [0, 1]]}, True), {})[5](h, list(range(7)))
    assert np.allclose(twice, once, atol=1e-4)
    # KEPT skips words that are mostly the answer, without inventing a direction; PAPER removes them as they are
    assert at_layer[5].usable([10, 11, 12]).tolist() == [False] * 3
    mostly = words.copy()
    mostly[0], mostly[1, 0] = [11, 12, 11], 12
    kept, as_paper = (remove_jspace.removal_edits(at_layer, {5: mostly}, k)[5](h, list(range(7))) for k in (True, False))
    assert (kept[1] == h[1]).all(), "nothing usable: nothing may change"
    rest = remove_jspace.removal_edits(at_layer, {5: mostly[:, 1:]}, True)[5](h, list(range(7)))
    assert np.allclose(kept[2], rest[2], atol=1e-4)
    assert np.abs(at_layer[5].unit(mostly[1]) @ as_paper[2]).max() < 1e-4 * np.linalg.norm(h[2])
    assert (as_paper[0] == h[0]).all() and not np.allclose(as_paper[1], h[1])
    # --- The shuffled twin: same size per word and stream, no longer the same direction ---
    twin = shuffled_replay(changes, STREAMS, seed=1)[5](h, list(range(7))) - h
    size = lambda x: np.linalg.norm(x.reshape(7, STREAMS, WIDTH), axis=2)
    assert np.allclose(size(twin), size(changes[5]), atol=1e-4) and not np.allclose(twin, changes[5], atol=1e-2)
    assert (twin[0] == 0).all()

    # --- Another spelling of the answer is never chosen, however high the lens ranks it ---
    model = ThinkingModel(lens, {})
    paris, spaced = model.tokenize("Paris")[0], model.tokenize(" Paris")[0]
    state = np.stack([np.linalg.pinv(lens.J(5)) @ (50 * lens.unembed[t]) for t in (paris, paris, spaced)])
    clean = {5: state[1:].astype(np.float32)}
    gone = remove_jspace.words_to_remove(model, lens, clean, [5], 10, keep=[spaced])[5]
    assert gone.shape == (2, 10) and not set(gone.ravel().tolist()) & {paris, spaced}
    mine = remove_jspace.words_to_remove(model, lens, clean, [5], 10, keep=[7])
    assert paris in mine[5][0]
    # was a word removed, in any spelling, before the last prompt word?
    found = remove_jspace.hidden_word_removed(model, at_layer, mine, "Paris")
    assert found["layers"] == {"PAPER": [5], "KEPT": [5]} and 0 < found["direction left without the answer"] <= 1
    assert remove_jspace.hidden_word_removed(model, at_layer, {5: mine[5][1:]}, "Paris")["layers"]["PAPER"] == []
    is_answer = {5: remove_jspace.Directions(lens, 5, [paris, spaced])}
    assert remove_jspace.hidden_word_removed(model, is_answer, mine, "Paris")["layers"] == {"PAPER": [5], "KEPT": []}

    # --- The main score ---
    first = remove_jspace.first_word_right
    assert first("\n\nFour legs", "4", True) and first(' "Paris', "Paris", True) and first(" Tallah", "Tallahassee", True)
    assert not first(" P", "Paris", True) and first(" F.", "F", True) and not first(" the Paris", "Paris", True)

    # --- Start to end with a model that needs the hidden word for two-step questions only ---
    items = remove_jspace.load_items()
    by_kind = lambda name: [i for i in items if i["kind"] == name]
    counted = by_kind("capital")[:9] + by_kind("calling code")[:9] + by_kind("founder")[:4]
    normal_rows = [{"id": i["name"], "log p answer": -n} for n, i in enumerate(items)]
    normal_rows.append({"id": "(counted)", "names": [i["name"] for i in counted]})
    chosen = remove_jspace.questions(items, normal_rows, False)
    assert {i["name"] for i in chosen} == {i["name"] for i in counted} and chosen != counted
    assert chosen == remove_jspace.questions(items, normal_rows, False), "always the same order"
    nearest = remove_jspace.questions(items, normal_rows, True)
    assert len(nearest) == len(items) - len(counted) and not {i["name"] for i in nearest} & {i["name"] for i in counted}

    answers = {i["prompt"]: ("two-step", i["answer"]) for i in items}
    copied = {i["name"]: remove_jspace.with_answer(i)["prompt"] for i in items}
    assert copied[items[0]["name"]] == f"The answer is {items[0]['answer']}.\n{items[0]['prompt']}"
    answers |= {copied[i["name"]]: ("one-step", i["answer"]) for i in items}    # the answer can be copied
    broken = chosen[1]["name"]                                                  # one twin goes wrong
    answers[copied[broken]] = ("one-step", "nonsense")
    answers[nearest[0]["prompt"]] = ("one-step", "nonsense")                    # wrong without an edit
    model = ThinkingModel(lens, answers)
    model.place = -2                                                            # an inner word holds the hidden word
    # with 8 numbers per stream, several answer spellings would fill nearly the whole space. So all
    # answers share one direction, at a right angle to the hidden word's direction at layer 20
    hidden_side = lens.J(20) @ lens.J(20).T @ lens.unembed[model.hidden]
    one = np.random.default_rng(4).normal(size=WIDTH)
    one -= hidden_side * (one @ hidden_side) / (hidden_side @ hidden_side)
    for i in items:
        lens.unembed[answer_starts(model, i["answer"])] = one / np.linalg.norm(one)
    settings = lambda limit: Namespace(model="qwen4", top=3, n_ctx=128, limit=limit)
    old_root, old_layers, old_wanted = report_tests.ROOT, remove_jspace.LAYERS, remove_jspace.WANTED
    remove_jspace.LAYERS, remove_jspace.WANTED = (18, 22), {"two-step": 10, "text": 4}  # the hidden word sits at layer 20
    old_stage, remove_jspace.FIRST_STAGE = remove_jspace.FIRST_STAGE, 6
    def shown(rows):
        """What the summary prints."""
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            remove_jspace.summary(rows)
        return text.getvalue()
    with tempfile.TemporaryDirectory() as folder:
        report_tests.ROOT = Path(folder)
        try:
            remove_jspace.run_all(model, lens, settings(None), report_tests.Trials("fake"), normal_rows)
            rows = report_tests.Trials("fake").rows
            kinds = {k: [r for r in rows if r.get("kind") == k and "skip" not in r] for k in remove_jspace.RUNS}
            assert [len(kinds[k]) for k in remove_jspace.RUNS] == [10, 10, 4]
            assert [r["id"] for r in rows if "skip" in r] == [f"two-step/{broken}"]
            two, right = kinds["two-step"], remove_jspace.is_right
            assert max(sum(r["question kind"] == k for r in two) for k in ("capital", "calling code", "founder")) <= 4
            assert any(r["prompt"].endswith(" ") for r in two), "digits: the space must join the prompt"
            assert not any(right(r, "PAPER") or right(r, "KEPT") for r in two)
            assert all(right(r, "PAPER, shuffled") for r in two)
            assert all(right(r, "PAPER") and right(r, "KEPT") for r in kinds["answer given"])
            for r in two:       # the edit and its shuffled twin are equally large at every layer
                assert len(r["PAPER"]["change"]) == 5 and r["KEPT"]["share along the answer"] < 1e-4
                assert all(abs(r["PAPER"]["change"][l] - v) < 0.01 for l, v in r["PAPER, shuffled"]["change"].items())
            assert max(r["PAPER"]["share along the answer"] for r in two) > 0.01, "PAPER does not protect the answer"
            remove_jspace.run_all(None, lens, settings(None), report_tests.Trials("fake"), normal_rows)  # all done
            remove_jspace.summary(rows)

            # --- Two stages: first only two-step rows, then the decision, then the rest ---
            ids = [r["id"] for r in rows]
            place = ids.index("(stage 1)")
            assert next(r for r in rows if r["id"] == "(stage 1)")["decision"] == "goes on" and ids[-1] == "(complete)"
            assert all(i.startswith("two-step/") for i in ids[1:place]) and len(rows[place]["questions"]) == 6
            assert "RULE" in shown(rows)
            for cut in (4, place, place + 1, place + 5, len(rows) - 1):     # broken off anywhere: no result, same end
                assert "not complete" in shown(rows[:cut]) and "%" not in shown(rows[:cut])
                part = report_tests.Trials(f"cut {cut}")
                for r in rows[:cut]:
                    part.add(r)
                remove_jspace.run_all(model, lens, settings(None), report_tests.Trials(f"cut {cut}"), normal_rows)
                assert [r["id"] for r in report_tests.Trials(f"cut {cut}").rows] == ids
            # --- The repeat: new questions and texts, no numbers, fewer runs, the same edits ---
            tried = {i.split("/", 1)[1] for i in ids if "/" in i}
            again = lambda: report_tests.Trials("again")
            remove_jspace.run_all(model, lens, settings(None), again(), normal_rows, tried)
            new = again().rows
            asked = [r for r in new if r.get("kind") == "two-step" and "skip" not in r]
            assert asked and not {r["id"].split("/", 1)[1] for r in new if "/" in r["id"]} & tried
            assert not any(c.isdigit() for r in asked for c in r["answer"])
            assert sum(r.get("kind") == "answer given" for r in new) == len(asked) and new[-1]["id"] == "(complete)"
            for r in new:
                if "kind" in r and "skip" not in r:
                    assert [e for e in ("PAPER", "PAPER, shuffled", "KEPT") if e in r] == list(remove_jspace.WORD_RUNS[r["kind"]])
            assert "(stage 1)" not in {r["id"] for r in new} and "RULE, repeat with word answers" in shown(new)
            assert "repeat is not complete" in shown(new[:5]) and "%" not in shown(new[:5])
            remove_jspace.run_all(None, lens, settings(None), again(), normal_rows, tried)       # all done
            # the edits are the same: an old question gives the same row under the fewer runs
            old_row = next(r for r in rows if r["id"] == ids[1])
            item = next(i for i in items if f"two-step/{i['name']}" == ids[1])
            same = remove_jspace.try_prompt(model, lens, item, "two-step", 3, False, remove_jspace.WORD_RUNS)
            assert all(same[e] == old_row[e] for e in ("PAPER", "KEPT")), "the repeat must not change the edits"
            # a model that does not need the hidden word: stopped, and it stays stopped
            easy = ThinkingModel(lens, {prompt: ("one-step", answer) for prompt, (_, answer) in answers.items()})
            remove_jspace.run_all(easy, lens, settings(None), report_tests.Trials("easy"), normal_rows)
            stopped = report_tests.Trials("easy").rows
            assert stopped[-1]["decision"] == "stopped" and {r["kind"] for r in stopped if "kind" in r} == {"two-step"}
            remove_jspace.run_all(None, lens, settings(None), report_tests.Trials("easy"), normal_rows)
            assert len(report_tests.Trials("easy").rows) == len(stopped), "a stopped run must stay stopped"
            assert "FAILED: two step answers fall by less than 40 points (stopped after 6)" in shown(stopped)
            print(shown(stopped))
            # a quick try: questions that do not count, also when they are wrong without an edit
            remove_jspace.run_all(model, lens, settings(2), report_tests.Trials("try"), normal_rows)
            rows = report_tests.Trials("try").rows
            assert [r["id"] for r in rows if r.get("kind") == "two-step"] == [f"two-step/{i['name']}" for i in nearest[:2]]
            assert [bool(r["wrong without an edit"]) for r in rows if r.get("kind") == "two-step"] == [True, False]
            remove_jspace.summary(rows, True)
        finally:
            report_tests.ROOT, remove_jspace.LAYERS, remove_jspace.WANTED = old_root, old_layers, old_wanted
            remove_jspace.FIRST_STAGE = old_stage

    # --- The rule: how many of n are still right ---
    def rule(paper, twin, given, text, kept, n=40):
        yes = lambda right: np.arange(n) < right
        return remove_jspace.apply_rule({"PAPER": yes(paper), "PAPER, shuffled": yes(twin), "KEPT": yes(kept)},
                                        {"PAPER": yes(given), "KEPT": yes(n)}, {"PAPER": np.arange(20) < text})
    assert rule(10, 38, 36, 18, 20).endswith("REPLICATED") and rule(10, 38, 36, 18, 25).endswith("REPLICATED")
    assert "PARTLY" in rule(10, 38, 36, 18, 26) and "PARTLY" in rule(10, 38, 36, 18, 40)
    assert "less than 40 points" in rule(25, 40, 40, 20, 0) and "REPLICATED" in rule(24, 40, 40, 20, 24)
    assert "shuffled twin" in rule(10, 19, 36, 18, 10) and "GENERAL DAMAGE" in rule(10, 38, 19, 18, 10)
    assert rule(10, 38, 36, 9, 10) == "FINDING 21 FAILED: text breaks as well"
    no_twin = lambda paper, kept: remove_jspace.apply_rule(
        {"PAPER": np.arange(40) < paper, "KEPT": np.arange(40) < kept}, {"PAPER": np.arange(40) < 36},
        {"PAPER": np.arange(20) < 18})
    assert no_twin(10, 20).endswith("REPLICATED") and "PARTLY" in no_twin(10, 38) and "FAILED" in no_twin(30, 38)
    assert rule(18, 20, 20, 20, 0, n=20).startswith("CANNOT BE JUDGED") and "REPLICATED" in rule(2, 20, 20, 20, 2, n=20)
    print("ok    removing the J-space: the edit, its twin, the answer's score, pairs, saving, resuming, the rule")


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
        stretched = big.unembed * np.arange(1, 41, dtype=np.float16) + np.float16(20)
        mixes = active_words.random_mixes(stretched, Path(folder) / "m.npy")
        assert np.corrcoef(np.array(mixes, float).std(0), np.arange(1, 41))[0, 1] > 0.99
        assert np.abs(np.array(mixes, float).mean(0) - 20).max() < 3, "the common mean must stay"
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
            assert len(rows) == 8 and len(closed) == 1, "a finished test must not open the model again"
            assert not (Path(folder) / "results/report_tests/fake/random_mixes.npy").exists()
            active_words.summary(rows)
            streams = next(r for r in rows if r["id"] == "(streams)")["share of h per stream"]
            assert np.shape(streams) == (7, STREAMS) and np.allclose(np.sum(streams, axis=1), 1, atol=1e-3)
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
    # the fake model's answer follows the swap at layer 20: every version has a prediction per edited layer
    for r in first + second:
        for name, runs in r["ranges"].items():
            assert all(list(run["predicted push"]) == list(run["change"]) for run in runs.values())
    small = lambda run: max(abs(x) for x in run["predicted push"].values())
    assert max(small(r["ranges"]["15-36"]["answer removed"]) for r in second) < 1e-2 < min(
        small(r["ranges"]["15-36"]["real"]) for r in second), "without the answers no direct push is left"
    swap_layer_scan.summary(rows)

    # --- The prediction by hand, and words in replies ---
    pick = np.random.default_rng(8)
    change = {20: pick.normal(size=(3, WIDTH * STREAMS)).astype(np.float32)}
    seen = lens.unembed.astype(float) @ (lens.J(20) @ change[20][-1])
    ways = experiment_tools.push_directions(lens, [20], [5, 6], [7])
    assert abs(experiment_tools.predicted_push(ways, change)["20"] - (seen[[5, 6]].mean() - seen[7])) < 1e-3
    holds = experiment_tools.holds_word
    assert holds(" Indian Rupee.", "rupee") and holds("4. What", "four") and not holds(" Darwinian", "Darwin")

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
    made = [{"task": "hello", "old": "French", "new": "German", "answer removed": {"text": t}} for t in ("Hola", "Ciao", "Hallo", "Salut", "hm")]
    assert language_swap.hits_on_others(made) == 2
    beats = experiment_tools.beats_other_targets
    assert beats(6, 16, 4, 32) and not beats(5, 16, 4, 32) and beats(1, 16, 0, 32) and not beats(0, 16, 0, 32)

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
    assert survival_wording(4, 8, 0.1, "it reasons", False).endswith("a favourite other answer could explain it")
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
    # a model that always falls back on the same answer hits its target by luck, one that follows the swap does not
    functions = many_functions.load_functions()
    removed = [r for r in rows if r.get("kind") == "answer removed"]
    def beats(give):
        answers = {f["name"]: f["answers"] for f in functions}
        runs = [{**r, "text": " " + answers[r["function"]][give(r)]} for r in removed]
        own = sum(many_functions.begins_with(r["text"], answers[r["function"]][r["to"]]) for r in runs)
        return experiment_tools.beats_other_targets(own, len(runs), *many_functions.hits_on_others(runs, functions))
    favourite = {f["name"]: f["args"][0] for f in functions}
    assert beats(lambda r: r["to"]) and not beats(lambda r: r["from"]) and not beats(lambda r: favourite[r["function"]])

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


class StreamModel(SwapModel):
    """For reading: the hidden word sits only in stream 1, the next word of a text only in stream 3."""

    def close(self):
        pass

    def run(self, prompt, *more, **named):
        out = None if isinstance(prompt, list) else super().run(prompt, *more, **named)
        tokens = prompt if out is None else out.prompt_tokens
        noise = np.random.default_rng(sum(tokens))
        states = {l: noise.normal(size=(len(tokens), WIDTH * STREAMS)).astype(np.float32) for l in range(40)}
        for l in range(40):
            block = lambda s: np.linalg.pinv(self.lens.J(l)[:, s * WIDTH:(s + 1) * WIDTH].astype(float))
            if out is None:
                for p, word in enumerate(tokens[1:]):
                    states[l][p, 2 * WIDTH:3 * WIDTH] += block(2) @ (200 * self.lens.unembed[word])
            else:
                question = next(q for q in self.questions if q["prompt"].rstrip() in prompt)
                word = self.lens.unembed[self.tokenize(" " + question["intermediate"])[0]]
                states[l][-1, :WIDTH] += block(0) @ (200 * word)
        if out is None:
            return Namespace(residuals=states)
        out.residuals = states
        return out


def check_four_streams():
    lens = FakeLens()
    lens.unembed = (lens.unembed / np.linalg.norm(lens.unembed.astype(float), axis=1, keepdims=True)).astype(np.float32)
    questions = prefix_test.load_questions()

    # --- The four parts add up to the lens output, and ranks match a full sort ---
    pick = np.random.default_rng(5)
    n = len(four_streams.READ_LAYERS)
    h, mean = (pick.normal(size=shape).astype(np.float32) for shape in ((n, 6, 32), (n, 32)))
    rows, parts = four_streams.lens_readings(lens, h, mean)
    truth = np.concatenate([x @ lens.J(l).T for l, x in zip(four_streams.READ_LAYERS, h)])
    assert np.allclose(rows["all four"], truth, atol=1e-4) and np.allclose(np.sum(parts, axis=1), 1, atol=1e-4)
    moved = [h.reshape(n, 6, 4, 8).copy() for _ in range(2)]
    moved[0][:, :, 1] = mean.reshape(n, 1, 4, 8)[:, :, 1]                       # stream 2 at its mean
    moved[1][:, :, [0, 2, 3]] = mean.reshape(n, 1, 4, 8)[:, :, [0, 2, 3]]       # all but stream 2
    for x, name in zip(moved, ("stream 2, dropped", None)):
        truth = np.concatenate([y.reshape(6, 32) @ lens.J(l).T for l, y in zip(four_streams.READ_LAYERS, x)])
        if name:
            assert np.allclose(rows[name], truth, atol=1e-4)
        else:                                       # the mean of all four, plus stream 2's own part
            assert np.allclose(rows["all four at their mean"] + rows["stream 2, on its own"], truth, atol=1e-4)
    small, targets = 1e-3 * truth, pick.integers(0, VOCAB, (len(truth), 3))
    order = np.argsort(np.argsort(-(small @ lens.unembed.T), axis=1), axis=1)
    gap = np.take_along_axis(order, targets, 1) + 1 - four_streams.ranks_of(lens, small, targets)
    assert gap.min() >= 0 and gap.max() <= 3 and (gap == 0).mean() > 0.8, np.unique(gap)    # ties count as equal

    # --- Both parts, stopped and continued ---
    old_root = report_tests.ROOT
    with tempfile.TemporaryDirectory() as folder:
        report_tests.ROOT = Path(folder)
        try:
            args = Namespace(model="qwen4", limit=None, n_ctx=128)
            four_streams.read_all(lambda: StreamModel(lens, questions, 1.0), lens, args, report_tests.Trials("read"))
            read = report_tests.Trials("read").rows
            file = report_tests.Trials("read").path
            file.write_text("\n".join(file.read_text(encoding="utf-8").splitlines()[:-3]) + "\n", encoding="utf-8")
            def no_model():
                raise AssertionError("the model must not be loaded again")
            four_streams.read_all(no_model, lens, args, report_tests.Trials("read"))
            again = report_tests.Trials("read").rows
            for limit in (2, 5):
                args = Namespace(model="qwen4", limit=limit, n_ctx=128)
                model = SwapModel(lens, questions, 1.0)
                model.close = lambda: None
                four_streams.write_all(lambda: model, lens, args, report_tests.Trials("write"))
            write = report_tests.Trials("write").rows
            four_streams.read_summary(read)
            four_streams.write_summary(write)
        finally:
            report_tests.ROOT = old_root
    ranks = lambda rows: {r["id"]: r["log2 rank"] for r in rows if r["id"].startswith("ranks")}
    assert ranks(read) == ranks(again)
    kinds = [[r for r in read if r["id"].startswith("ranks") and r["kind"] == k] for k in ("question", "text")]
    holds, _, splits = four_streams.read_rule(*kinds)
    assert 1 in holds and (1, 3) in splits and len(splits) == 1, (holds, splits)

    # --- Slices: they add up, equal shares are equal, twins have the same size ---
    used = [r for r in write if "versions" in r]
    assert len(used) == 5 and all(r["place"] % 2 == 1 and len(r["versions"]) == 22 for r in used)
    for r in used:
        v = r["versions"]
        share = lambda name: np.array(list(v[name]["share per stream"].values()))
        for s in range(1, 5):
            alone, equal = share(f"stream {s}"), share(f"stream {s}, equal share")
            assert np.allclose(alone[:, s - 1], share("full")[:, s - 1], atol=1e-3)
            assert np.allclose(equal[:, s - 1], share("full").max(1), atol=1e-3)
            assert np.allclose(np.delete(equal, s - 1, axis=1), 0) and np.allclose(share(f"without stream {s}")[:, s - 1], 0)
            assert np.allclose(equal, share(f"stream {s}, equal share, shuffled"), atol=1e-3)

    # --- The rule for writing on made-up numbers ---
    noise = np.random.default_rng(3).normal(size=(20, 22)) * 0.2
    def rule(alone, equal, without, full=4):
        means = {"full": full}
        for s in range(4):
            means |= {f"stream {s + 1}": alone[s], f"stream {s + 1}, equal share": equal[s],
                      f"without stream {s + 1}": without[s]}
        names = [n for k in four_streams.TWINNED for n in (k, f"{k}, shuffled")] + list(four_streams.LEFT_OUT)
        rows = [{"clean": {"log p new": 0, "log p old": 0}, "versions": {
            name: {"log p new": means.get(name, 0) + noise[i, k], "log p old": 0}
            for k, name in enumerate(names)}} for i in range(20)]
        return {s: (r["works"], r["carrier"], r["needed"]) for s, r in four_streams.write_rule(rows)[2].items()}
    out = rule([3, 0, 0, 1], [3, 0, 0, 1], [1, 4, 4, 3])
    assert out[1] == ("WORKS", "MAIN CARRIER", "NEEDED") and out[2] == ("not shown", "no", "not shown")
    assert out[4] == ("WORKS", "no", "not shown")
    assert rule([3, 0, 0, 1], [2, 2, 2, 2], [4, 4, 4, 4])[1] == ("WORKS", "the lens puts most of the edit there", "not shown")
    assert rule([3, 0, 0, 0], [3, 0, 0, 0], [0, 0, 0, 0], full=0)[1][1:] == ("cannot be judged",) * 2
    print("ok    four streams: sum of parts, ranks, states kept, slices, equal shares, the rules")


def check_where_it_acts():
    lens = FakeLens()
    lens.unembed = (lens.unembed / np.linalg.norm(lens.unembed.astype(float), axis=1, keepdims=True)).astype(np.float32)
    questions, old_root = prefix_test.load_questions(), report_tests.ROOT
    with tempfile.TemporaryDirectory() as folder:
        report_tests.ROOT = Path(folder)
        try:
            model = SwapModel(lens, questions, 1.0)         # one model: each numbers its words differently
            for limit in (1, 4):                            # stopped and continued
                args = Namespace(model="qwen4", limit=limit, n_ctx=128)
                where_it_acts.run_all(model, lens, args, report_tests.Trials("fake"))
            rows = report_tests.Trials("fake").rows
            # the scan itself, asked for the same questions, must give the same numbers
            theirs = [swap_layer_scan.ask(model, lens, questions[r["place"]], r["place"],
                                          {"16-23": swap_layer_scan.FULL, "4-11": swap_layer_scan.BASIC,
                                           "28-35": swap_layer_scan.FULL, "15-36": swap_layer_scan.FULL},
                                          swap_layer_scan.word_pools(model)["concepts"], False) for r in rows if "clean" in r]
            where_it_acts.summary(rows, theirs)
        finally:
            report_tests.ROOT = old_root
    used = swap_layer_scan.used_rows(rows, "confirm")
    assert len(used) == 4 and all(r["place"] % 2 == 1 and list(r["ranges"]) == list(where_it_acts.PLAN) for r in used)
    shared, gap = where_it_acts.compare_with_scan(used, theirs)
    assert shared == 4 * (1 + 4 + 1 + 4 + 1) and gap < 1e-6     # normal run, 16-23, 4-11, 28-35, "unrelated" of the band
    theirs[0]["clean"]["log p new"] += 1
    assert where_it_acts.compare_with_scan(used, theirs)[1] > 0.9
    assert all(0 < where_it_acts.share_of_h(r, "16-23", "real") < 2 for r in used)
    # the trimmed unrelated swap is smaller than the whole one and pushes neither answer directly
    push = lambda run: max(abs(x) for x in run["predicted push"].values())
    for r in used:
        for name in where_it_acts.WITH_NEW_WORD + ("15-36",):
            whole, trimmed = (r["ranges"][name][v] for v in where_it_acts.NEW_WORD)
            assert push(trimmed) < 1e-2 < push(whole)
            assert all(trimmed["change"][l] <= size + 1e-2 for l, size in whole["change"].items())
    assert list(used[0]["ranges"]["15-36"]) == ["unrelated", "unrelated, answer removed"]

    # --- The rule on made-up numbers ---
    pick = np.random.default_rng(6)
    def made(early=0, middle=0, late=0, late_left=0.9, middle_left=0.9, trimmed=(0, 0, 0), old_falls=False):
        """trimmed: what the trimmed unrelated swap does early, in the middle and late."""
        groups = [(name, {"4-11": 0, "31-38": 2}.get(name, 1)) for name in swap_layer_scan.RANGES]
        left = (0.9, middle_left, late_left)
        def run(x, size):
            x += 0.3 * pick.normal()
            return {"log p new": 0 if old_falls else x, "log p old": -x if old_falls else 0, "change": {"1": size}, "text": "hm"}
        versions = lambda k: {"real": run(9, 1), "answer removed": run((early, middle, late)[k], left[k]),
                              "answer removed, shuffled": run(0, left[k]), "unrelated": run(5, 1),
                              "unrelated, answer removed": run(trimmed[k], left[k])}
        return [{"id": str(i), "half": "confirm", "clean": {"log p new": 0, "log p old": 0},
                 "ranges": {name: versions(k) for name, k in groups}} for i in range(20)]
    rule = lambda *numbers, **more: where_it_acts.apply_rule(made(*numbers, **more))[0]
    assert rule(0, 3, 1).startswith("HUMP") and rule(0, 3, 1, 0.6) == "MIDDLE ACTS, and it is above EARLY; LATE cannot be judged"
    assert rule(0, 1, 3).endswith("but no hump") and rule(0, 0, 3) == "LATE STRONGER: the swap acts mostly near the output"
    assert rule(0, 2, 2) == rule(2, 2, 0) == "acts from the middle on, no hump shown" and rule(0, 0, 0) == "NOT SHOWN"
    # taking the old word out does it all; only the old answer falls; the hump is not the new word's
    only_old = "in the middle, taking the old word out acts there; the new word is not shown to"
    assert rule(0, 3, 1, trimmed=(0, 3, 1)) == rule(0, 3, 1, old_falls=True) == only_old
    assert rule(0, 3, 1, trimmed=(-3, 0, -2)) == "acts from the middle on, no hump shown"
    assert rule(0, 1, 3, trimmed=(0, 0, 3)) == "acts from the middle on, no hump shown"
    assert rule(0, 0, 0, middle_left=0.6).startswith("NOT SHOWN (cannot be judged")

    # --- The scan's last line, joined with its rows ---
    def reasons(rows):
        ours = [{**r, "ranges": {"15-36": {v: r["ranges"]["15-36"][v] for v in where_it_acts.NEW_WORD}}} for r in rows]
        scans = [{**r, "ranges": {"15-36": {v: r["ranges"]["15-36"][v] for v in swap_layer_scan.FULL if v != "shuffled"}}} for r in rows]
        return where_it_acts.reasons_on(ours, scans, "15-36")
    count, verdict, tests = reasons(made(0, 3, 0))
    assert count == 20 and verdict.startswith("REASONS ON") and len(tests) == 3
    assert reasons(made(0, 3, 0, trimmed=(0, 3, 0)))[1].startswith("taking the old word out")
    assert reasons(made(0, 3, 0, old_falls=True))[1].startswith("taking the old word out")
    assert reasons(made())[1] == "may only push the answer itself" and "cannot" in reasons(made(middle_left=0.6))[1]
    assert reasons(made(0, 3, 0)[:14])[1].startswith("CANNOT BE JUDGED")

    # --- The whole table, with enough questions for every line ---
    rows = [{**r, "id": q["name"], "size of h": {"1": 10}} for r, q in zip(made(0, 3, 1), questions[1::2])]
    where_it_acts.summary(rows, [{"id": "(choice)", "winner": "28-35"}] + rows)
    print("ok    where it acts: same numbers as the scan, both controls, sizes, the rule")


def check_two_tasks():
    load = lambda name: json.loads((report_tests.PROMPTS / name).read_text(encoding="utf-8"))
    data, more = load("dual-task.json"), load("directed-modulation.json")["carrier_sentences"]
    tasks, pairs = two_tasks.load_tasks(data), two_tasks.load_pairs(data)
    assert tasks["sum citrus"]["ask"] == "evaluating 3^2 - 2" and tasks["sum citrus"]["words"] == ["7", "seven"]
    assert {n for n, t in tasks.items() if t.get("stands in the sum")} == {
        "sum " + k for k in ("farm", "gems", "body", "vegetables", "cards", "trees", "emotions")}
    sentences = two_tasks.choose_sentences(data, more, tasks)
    assert len(sentences) == 3 and sentences[0] == data["carrier_sentence"] and len(set(sentences)) == 3
    runs = two_tasks.list_runs(pairs, 3)
    assert len(runs) == 3 * (1 + 21 + 21 + 42 + 20) == len({two_tasks.run_name(*x) for x in runs})

    # --- A model that puts a concept on tokens 0 to 5, a sum on 4 to 7 alone but on 6 and 7 with a concept ---
    lens = FakeLens()
    lens.unembed = (lens.unembed / np.linalg.norm(lens.unembed.astype(float), axis=1, keepdims=True)).astype(np.float32)

    def plant(model, tokens, states):
        text = "".join({i: w for w, i in model.words.items()}[t] for t in tokens)
        reply = max(i for i, t in enumerate(tokens) if t == model.words["\n\n"]) + 1
        asked = text.split("Concentrate on")[1] if "Concentrate on" in text else ""
        here = [n for n, task in tasks.items() if f" {task['ask']} " in asked]
        for name in here:
            is_sum = name.startswith("sum")
            places = range(0, 6) if not is_sum else range(6, 8) if len(here) > 1 else range(4, 8)
            layer = 28 if name == min(here) else 32            # each task has its own layer
            word = lens.unembed[model.tokenize(tasks[name]["words"][0])[0]]
            states[layer][[reply + p for p in places]] = np.linalg.pinv(lens.J(layer)) @ (99 * word)

    old_root = report_tests.ROOT
    with tempfile.TemporaryDirectory() as folder:
        report_tests.ROOT = Path(folder)
        try:
            args = Namespace(model="qwen4", limit=None, n_ctx=192)
            model, trials = FakeModel(plant), lambda: report_tests.Trials("fake")
            two_tasks.run_all(model, lens, args, trials(), data, more)
            first = trials().rows
            trials().path.write_text("\n".join(trials().path.read_text(encoding="utf-8").splitlines()[:-5]) + "\n", encoding="utf-8")
            two_tasks.run_all(model, lens, args, trials(), data, more)
            rows = trials().rows
            two_tasks.summary(rows, data)
        finally:
            report_tests.ROOT = old_root
    results = two_tasks.Results(rows)
    assert len(results.top) == 315 == len(two_tasks.Results(first).top)
    pair = pairs["concept and sum"][0]
    concept, answer = (results.present(0, pair, t) for t in pair)
    assert concept[:6].all() and answer[6:8].all(), (concept, answer)
    found = [[{**results.measure(p, [0, 1, 2]), "clear": True} for p in pairs[k]] for k in pairs]
    assert min(m["co"] for m in found[0]) > 0.7
    assert two_tasks.column(found[1], "D").mean() < -0.1 and two_tasks.column(found[1], "D2").mean() < 0

    # --- The rule on made-up numbers ---
    pick = np.random.default_rng(9)
    def rule(two, sums, d2=-0.1, alone=0.5, floor=0.0, empty=0, clear_co=None, spread=0.05):
        def made(n, co, control, empty=0):
            return [{"co": (co if i % 3 or clear_co is None else clear_co) + spread * pick.normal(), "control": control,
                     "D2": d2 + 0.03 * pick.normal(), "tokens": [0 if i < empty else 5, 5], "clear": i % 3 == 0,
                     "alone": np.full(2, alone) + 0.02 * pick.normal(size=2), "floor": np.full(2, floor)} for i in range(n)]
        return two_tasks.apply_rule(made(10, *two), made(21, *sums, empty))[0]
    paper = ((0.46, 0.53), (0.09, 0.29))
    assert rule(*paper).startswith("REPLICATES") and "avoid" in rule(*paper) and "weaken" in rule(*paper, d2=0.0)
    assert rule((0.10, 0.30), (0.09, 0.29)).startswith("PARTLY")
    assert rule((0.46, 0.53), (0.27, 0.29)).startswith("FAILED")
    unsure = "CANNOT BE JUDGED: exclusion not shown, but an effect"
    assert rule(*paper, clear_co=0.35).startswith(unsure) and rule((0.46, 0.53), (0.18, 0.29), spread=0.2).startswith(unsure)
    assert rule((0.46, 0.53), (0.02, 0.02), spread=0.001).startswith("CANNOT BE JUDGED: control only 0.02")
    assert all(rule(*paper, **bad).startswith("CANNOT BE JUDGED") for bad in ({"alone": 0.1, "floor": 0.1}, {"empty": 12}))
    print("ok    two tasks: the runs, the words, presence per token, saving, the rule")


class ForeignModel(ThinkingModel):
    """Holds the English answer word at layer 20; its foreign answer follows the stronger English word there."""

    def __init__(self, lens, wrong):
        super().__init__(lens, {})
        self.items = english_words.with_partners(self, english_words.load_items())
        self.wrong = wrong                         # items it gets wrong without an edit
        self.ending = '". And'                     # what it writes after the answer

    def run(self, prompt, max_new_tokens=0, edits=None, edit_new_tokens=True):
        assert not (edits and edit_new_tokens), "edits must stay on the prompt"
        self.runs += 1
        tokens, example = self.tokenize(prompt), english_words.PAPER
        item = next((i for i in self.items if i["prompt"] == prompt), None) or {
            "name": "", "english": "big", "new english": "long", "answer": example["old"], "new answer": example["new"]}
        src, dst = (self.lens.unembed[self.tokenize(" " + item[k])[0]] for k in ("english", "new english"))
        noise = np.random.default_rng(len(tokens))
        states = {l: noise.normal(size=(len(tokens), WIDTH * STREAMS)).astype(np.float32) for l in range(40)}
        states[20][-1] = np.linalg.pinv(self.lens.J(20)) @ (10 * src)
        clean = {l: h.copy() for l, h in states.items()}
        for layer, edit in (edits or {}).items():
            states[layer] = np.asarray(edit(states[layer], list(range(len(tokens)))))
            assert (states[layer][0] == clean[layer][0]).all(), "the first token must never be edited"
        scores = np.zeros(VOCAB, np.float32)
        scores[self.tokenize(item["answer"])[0]] = 20
        scores[self.tokenize(item["new answer"])[0]] = 20 - 5 + self.lens.J(20) @ states[20][-1] @ (dst - src) / 2 + 5 * (src @ src - src @ dst)
        if item["name"] in self.wrong:
            scores[self.tokenize("nonsense")[0]] = 99
        return Namespace(prompt_tokens=tokens, residuals=clean, first_logits=scores, text=item["answer"] + self.ending)


def check_english_words():
    lens = FakeLens()
    lens.unembed = (lens.unembed / np.linalg.norm(lens.unembed.astype(float), axis=1, keepdims=True)).astype(np.float32)
    items = english_words.load_items()
    assert len(items) == 107 and {"español", "français"}.isdisjoint({i["language"] for i in items})

    # --- Two word pairs at once: single strength exchanges the amounts exactly ---
    words = english_words.WordDirections(lens, [20], [1, 2, 3, 4])
    assert np.allclose(words.concept(20, 3), lens.concept(20, 3), atol=1e-5)
    h = rng.normal(size=(5, WIDTH * STREAMS)).astype(np.float32)
    out = english_words.pairs_swap(words, [(1, 2), (3, 4)], [20], {20: h}, 1)[20](h, list(range(5)))
    amounts = np.linalg.pinv(np.stack([lens.concept(20, t) for t in (1, 2, 3, 4)], axis=1))
    assert np.allclose((out @ amounts.T)[1:], (h @ amounts.T)[1:, [1, 0, 3, 2]], atol=1e-3) and (out[0] == h[0]).all()

    # --- The written text must agree with the answer ---
    agrees = english_words.agrees
    assert agrees(' Leise". Das', "leise") and agrees("dernie", "dernier") and agrees("黄色", "黄")
    assert not agrees(" lei der", "leise") and not agrees(' "', "leise") and not agrees("", "leise")

    # --- Start to end: few usable items of the same kind, then many ---
    old_root = report_tests.ROOT
    with tempfile.TemporaryDirectory() as folder:
        report_tests.ROOT = Path(folder)
        try:
            args = Namespace(model="qwen4", limit=None, n_ctx=128, strength=2)
            model = ForeignModel(lens, set())
            for name, n_wrong in (("many", 3), ("few", None)):
                same = [i["name"] for i in model.items if i["same kind"]]
                model.wrong = set(same[:n_wrong] if n_wrong else same[10:] + [i["name"] for i in model.items if not i["same kind"]][8:])
                english_words.run_all(model, lens, args, report_tests.Trials(name))
            before = model.runs
            english_words.run_all(model, lens, args, report_tests.Trials("few"))
            assert model.runs == before, "a finished test must not run anything again"
            many, few = (report_tests.Trials(name).rows for name in ("many", "few"))
            english_words.summary(many)
        finally:
            report_tests.ROOT = old_root
    choice = [next(r for r in rows if r["id"] == "(choice)") for rows in (many, few)]
    assert choice[0]["only partners of the same kind"] and choice[0]["usable, same kind"] == len(same) - 3
    assert not choice[1]["only partners of the same kind"] and choice[1]["usable"] == len(choice[1]["names"]) == 18
    by_name = {i["name"]: i for i in items}
    used = [r for r in many if r["id"].startswith("swap")]
    size = lambda r, version: np.array(list(r["versions"][version]["change"].values()))
    for r in used:
        assert by_name[r["name"]]["kind"] == r["kind"] and r["english"] != r["new english"]
        assert np.allclose(size(r, "real"), size(r, "shuffled"), atol=0.01)
        assert np.allclose(size(r, "answer removed"), size(r, "answer removed, shuffled"), atol=0.01)
        assert ("third language" in r["versions"]) == bool(r["third"])
        if r["third"]:
            assert r["third"][0] != r["language"]
            assert np.allclose(size(r, "third language, equal length"), size(r, "real"), rtol=0.01)
    assert sum(bool(r["third"]) for r in used) > 5
    assert english_words.gain(used).mean() > 3 and english_words.gain(used, "real", "unrelated").mean() > 1
    example = next(r for r in many if r["id"] == "paper example")
    assert example["right without an edit"] and len(example["versions"]) == 8

    # --- The rule on made-up numbers ---
    p = english_words.grouped_p
    assert p(np.ones(20), np.arange(20)) < 0.001 and p(np.ones(20), np.arange(20) // 10) > 0.4      # 20 items, 2 groups
    pick = np.random.default_rng(4)
    def rule(real, removed, unrelated=0, left=0.9, n=24, answers=12, bad_languages=0, unrelated_removed=0, languages=4, only_old_falls=False):
        def made(i):
            language = english_words.BIG_LANGUAGES[i % languages]
            sign = -0.1 if i % 4 < bad_languages else 1
            def run(x, size=1):
                x = sign * x + 0.2 * pick.normal()
                return {"log p new": 0 if only_old_falls else x, "log p old": -x if only_old_falls else 0, "change": {"15": size}}
            return {"english": f"word {i % answers}", "language": language, "clean": {"log p new": 0, "log p old": 0}, "versions": {
                "real": run(real), "shuffled": run(0), "unrelated": run(unrelated), "answer removed": run(removed, left),
                "answer removed, shuffled": run(0, left), "unrelated, answer removed": run(unrelated_removed, left)}}
        return english_words.apply_rule([made(i) for i in range(n)])[0]
    assert rule(4, 3) == "REPLICATES" and rule(4, 0).startswith("PARTLY: SWAPS, but")
    assert rule(4, 0, left=0.6).endswith("cannot be judged") and rule(4, 3, unrelated=4).startswith("FAILED")
    assert rule(4, 3, bad_languages=2).startswith("FAILED") and rule(4, 3, bad_languages=1) == "REPLICATES"
    # taking the old word away does it all, the new word nothing
    assert rule(4, 3, unrelated_removed=3).startswith("PARTLY: SWAPS, but")
    assert rule(4, 3, unrelated_removed=3, left=0.6).endswith("cannot be judged")
    # the old answer falls, the new one does not rise
    assert rule(4, 3, only_old_falls=True).startswith("PARTLY: SWAPS, but")
    assert rule(4, 3, languages=2).startswith("CANNOT BE JUDGED: usable items in too few") and rule(4, 3, languages=3) == "REPLICATES"
    assert rule(4, 3, n=14).startswith("CANNOT") and rule(4, 3, answers=7).startswith("CANNOT")
    print("ok    English words: partners, third language, choice before swaps, two pairs at once, the rule")


class CarryingModel(ForeignModel):
    """Every layer adds to the state, so a change is carried along. restore: the share of a change of the
    English words that each later layer takes back. uses: the answer follows the words at the last layer."""

    def __init__(self, lens, restore=0.0, fade=0.0, uses=True):
        super().__init__(lens, set())
        self.restore, self.fade, self.uses = restore, fade, uses

    def run(self, prompt, max_new_tokens=0, edits=None, edit_new_tokens=True):
        assert not (edits and edit_new_tokens), "edits must stay on the prompt"
        self.runs += 1
        tokens, item = self.tokenize(prompt), next(i for i in self.items if i["prompt"] == prompt)
        J, U = self.lens.J(20), self.lens.unembed.astype(np.float32)
        src, dst = (U[self.tokenize(" " + item[k])[0]] for k in ("english", "new english"))
        noise = 0.01 * np.random.default_rng(len(tokens)).normal(size=(len(tokens), WIDTH * STREAMS)).astype(np.float32)
        normal = noise + (np.linalg.pinv(J) @ (10 * src)).astype(np.float32)
        back = np.linalg.pinv(np.stack([src, dst]) @ J) @ np.stack([src, dst]) @ J      # the words' part of a change
        change, seen = np.zeros_like(normal), {}
        for layer in range(40):
            seen[layer] = normal + change
            if layer in (edits or {}):
                change = np.asarray(edits[layer](seen[layer], list(range(len(tokens))))) - normal
                assert np.abs(change[0]).max() == 0, "the first token must never be edited"
            change = (1 - self.fade) * (change - self.restore * change @ back.T)
        scores = np.zeros(VOCAB, np.float32)
        scores[self.tokenize(item["answer"])[0]] = 20
        scores[self.tokenize(item["new answer"])[0]] = 15 + self.uses * (dst - src) @ (J @ change[-1])
        return Namespace(prompt_tokens=tokens, residuals=seen, first_logits=scores, text=item["answer"])


class SameLens(FakeLens):
    """One matrix for all layers, and word rows of length 1, so that the numbers are known beforehand."""

    def __init__(self):
        self.unembed = (FakeLens.unembed / np.linalg.norm(FakeLens.unembed.astype(float), axis=1, keepdims=True)).astype(np.float32)

    def J(self, layer):
        return self.matrices[0]


def check_one_layer_swap():
    """Models in which the word stays, comes back, or in which any push fades: the rule must tell them apart."""
    lens, old_root = SameLens(), report_tests.ROOT
    models = {"stays": CarryingModel(lens), "stays, not used": CarryingModel(lens, uses=False),
              "comes back": CarryingModel(lens, restore=0.4), "all fades": CarryingModel(lens, fade=0.15),
              "gate": CarryingModel(lens, fade=0.4)}
    results, printed = {}, io.StringIO()
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(printed):
        report_tests.ROOT = Path(folder)
        try:
            for name, model in models.items():
                items = [i for i in model.items if i["same kind"]]
                seen, chosen = set(), []
                for i in items:                          # every prompt once, enough word pairs
                    if i["prompt"] not in seen and len(chosen) < 21:
                        seen.add(i["prompt"])
                        chosen.append(i)
                clean = prefix_test.measured(model, model.run(chosen[0]["prompt"]), [0], [1])
                saved = [{"id": "(choice)", "names": [i["name"] for i in chosen]}]
                saved += [{"id": f"normal {i['name']}", **i, "clean": clean} for i in chosen]
                args = Namespace(n_ctx=128, smoke=False)
                trials = report_tests.Trials(name)
                one_layer_swap.run_all(model, lens, args, trials, saved)
                before = model.runs
                one_layer_swap.run_all(model, lens, args, report_tests.Trials(name), saved)
                assert model.runs == before, "a finished test must not run anything again"
                results[name] = [r for r in report_tests.Trials(name).rows if "runs" in r]
                one_layer_swap.summary(trials.rows, len(chosen))
        finally:
            report_tests.ROOT = old_root
        rows = results["stays"]
        one_layer_swap.summary(rows[:-1], len(rows))
    assert "nothing is shown before" in printed.getvalue().splitlines()[-1]

    # --- What is saved ---
    for row in rows:
        assert len(row["runs"]) == 12
        for name, run in row["runs"].items():
            layer = int(name.split()[0])
            assert run["difference at L"] == run["change at the first word"] == 0
            assert run["layers"] == list(range(layer, 36)) and sorted(map(int, run["ranks"])) == list(range(layer + 1, 36))
        swap, twin = (row["runs"][f"28 {v}"] for v in ("swap", "twin"))
        assert swap["d"]["last"][0][0] < 0 < swap["d"]["last"][0][1]
        assert np.isclose(swap["d.d"]["all"][0], twin["d.d"]["all"][0], rtol=1e-3)

    # --- The measures: 1 if carried along, (1 - 0.4) per layer if taken back, the twin hardly touched ---
    once = lambda rows: np.ones((1, len(rows)))
    kept = lambda name, word, later=32: one_layer_swap.kept(results[name], 28, "swap", later, word, once(results[name]))[0]
    assert np.isclose(kept("stays", "old"), 1, atol=1e-3) and np.isclose(kept("stays", "gap"), 1, atol=1e-3)
    assert kept("comes back", "old", 29) < 0.75 and kept("comes back", "old") < 0.3
    assert np.isclose(kept("all fades", "old"), 0.85 ** 4, atol=1e-3)

    # --- The rule ---
    rule = {name: one_layer_swap.verdict(rows, 28) for name, rows in results.items()}
    assert rule["stays"][0] == rule["stays, not used"][0] == "STAYS OUT"
    assert rule["stays"][1][-1].startswith("USED") and rule["stays, not used"][1][-1].startswith("not shown")
    assert rule["comes back"][0] == "COMES BACK" and "alike" in " ".join(rule["comes back"][1])
    assert rule["all fades"][0].startswith("PARTLY BACK") and rule["gate"][0].startswith("NO VERDICT")
    assert one_layer_swap.verdict(rows[:9], 28)[0].startswith("CANNOT BE JUDGED")
    one_pair = [{**r, "english": "a", "new english": "b"} for r in rows]
    assert one_layer_swap.verdict(one_pair, 28)[0].startswith("CANNOT BE JUDGED")
    assert one_layer_swap.pair_of({"english": "up", "new english": "down"}) == one_layer_swap.pair_of({"english": "down", "new english": "up"})
    hidden = {**rows[0], "normal ranks": {"28": [60, 70, 1]}}
    assert one_layer_swap.present(rows[0], 28) and not one_layer_swap.present(hidden, 28)
    print("ok    one layer swap: what is saved, the measures, stays or comes back or fades, the gate, the rule")


class ConceptLens:
    """64 numbers per stream, so that 16 words cannot rebuild everything the lens sees."""
    layers, gamma = list(range(40)), None

    def __init__(self):
        pick = np.random.default_rng(8)
        U = pick.normal(size=(1500, 64))
        self.unembed = (U / np.linalg.norm(U, axis=1, keepdims=True)).astype(np.float32)
        self.matrices = pick.normal(size=(40, 64, 256)).astype(np.float32) / 16

    def J(self, layer):
        return self.matrices[layer]

    def concept(self, layer, token):
        v = self.J(layer).T @ self.unembed[token]
        return v / np.linalg.norm(v)


class ConceptModel:
    """Holds a word at every layer: a part the lens can see and a part it cannot. follows: which one it uses."""
    n_streams = STREAMS

    def __init__(self, lens, follows):
        self.lens, self.follows, self.runs, self.ids = lens, follows, 0, {}
        self.names = {}
        pick = np.random.default_rng(9)
        self.hidden = {}
        for layer in range(15, 37):
            Q, _ = np.linalg.qr(lens.J(layer).T)
            B = pick.normal(size=(1500, 256)).astype(np.float32)
            B -= B @ Q @ Q.T
            self.hidden[layer] = B / np.linalg.norm(B, axis=1, keepdims=True)

    def tokenize(self, text):
        ids = []
        for part in re.findall(r" ?[A-Za-z]+|[^A-Za-z]", text):
            number = self.ids.setdefault(part, len(self.ids))
            self.names[number] = part
            ids.append(number)
        return ids

    def piece(self, token):
        return self.names.get(token, "?")

    def holds(self, layer, token):
        return 5 * self.lens.concept(layer, token) + 5 * self.hidden[layer][token]

    def run(self, prompt, max_new_tokens=0, edits=None, edit_new_tokens=True, watch=()):
        self.runs += 1
        tokens, lists = self.tokenize(prompt), concept_parts.groups()
        about = re.search(r"Tell me about (\w+)\.|Think of a (\w+)\.", prompt)
        word = about[1] or lists[about[2]][0]
        token = self.tokenize(" " + word)[0]
        noise = np.random.default_rng(len(tokens)).normal(size=(len(tokens), 256)).astype(np.float32) * 0.02
        states, change = {}, {}
        for layer in range(40):
            states[layer] = noise + (self.holds(layer, token) if 15 <= layer < 37 else 0)
            states[layer] = states[layer].astype(np.float32)
            if layer in (edits or {}):
                change[layer] = np.asarray(edits[layer](states[layer], np.arange(len(tokens)))) - states[layer]
                assert np.abs(change[layer][0]).max() == 0, "the first token must never be edited"
        scores = np.zeros(1500, np.float32)
        scores[token] = 30
        if about[2]:
            for i, w in enumerate(x for x in lists[about[2]] if x != word):
                scores[self.tokenize(" " + w)[0]] = 8 if i < 2 else 5 - i / 10
            scores[1400:1412] = 9                      # other words fill the top 10
        for layer, c in change.items():
            directions = self.lens.unembed @ self.lens.J(layer) if self.follows == "lens" else self.hidden[layer]
            scores += 0.2 * directions @ c[-1]      # mild, so that a small leftover does not count
        return Namespace(prompt_tokens=tokens, residuals=states, first_logits=scores.astype(np.float32), text=" " + word)


def check_concept_parts():
    """The cut must be exact, and the rule must see which part a made-up model really uses."""
    lens, old_root, results = ConceptLens(), report_tests.ROOT, {}
    for follows in ("lens", "blind"):
        model, printed = ConceptModel(lens, follows), io.StringIO()
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(printed):
            report_tests.ROOT = Path(folder)
            try:
                saved, trials = report_tests.Trials("states"), report_tests.Trials("push")
                smoke, clamps = report_tests.Trials("smoke"), report_tests.Trials("clamp")
                concept_parts.collect(model, saved)
                concept_parts.split(lens, saved)
                concept_parts.push(model, lens, smoke, saved.rows, True)
                assert concept_parts.smoke_report(smoke.rows, saved.rows), printed.getvalue()
                replayed = follows == "blind"          # one model with each version of the J vector
                concept_parts.push(model, lens, trials, saved.rows, False, replayed)
                assert ("original swap" in trials.rows[0]["runs"]) == replayed
                concept_parts.clamp(model, lens, trials, saved.rows, clamps)
                control = report_tests.Trials("control")
                concept_parts.clamp(model, lens, trials, saved.rows, control, True)
                for r in control.rows:
                    assert r["clamped words of"].split("/")[0] != r["category"]
                before = model.runs
                concept_parts.collect(model, saved)
                concept_parts.push(model, lens, trials, saved.rows, False)
                concept_parts.clamp(model, lens, trials, saved.rows, clamps)
                assert model.runs == before, "a finished test must not run anything again"
                printed.truncate(0), printed.seek(0)
                concept_parts.summary(trials.rows[:-1], saved.rows, clamps.rows)
                assert "nothing is shown" in printed.getvalue() and "RISE" not in printed.getvalue()
                concept_parts.summary(trials.rows, saved.rows, clamps.rows, control.rows)
            finally:
                report_tests.ROOT = old_root
        chosen = next(r for r in saved.rows if r["id"] == "(choice)")
        assert len(chosen["items"]) == 24 and len(set(chosen["concepts"])) == 60
        assert all(c != "river" and t not in concept_parts.groups()[c][:4] for c, t in chosen["items"])
        results[follows] = printed.getvalue(), trials.rows

    text, rows = results["lens"]
    J_part, rest = (concept_parts.rises(rows, v).mean() for v in ("J part", "visible rest"))
    assert "RULE: REPLICATES" in text and J_part > 5 * abs(rest), text
    assert "clamp, visible rest" in text and ". It works through the J-space" in text, text
    assert "SPECIFIC" in text and "NOT SPECIFIC" not in text, text
    # a model that uses only what the lens cannot see: the J vector does nothing, the full rest does
    text, rows = results["blind"]
    J_part, rest = (concept_parts.rises(rows, v).mean() for v in ("J part", "full rest"))
    assert "RULE: CANNOT BE JUDGED" in text and rest > 5 * abs(J_part), text
    assert "clamp, full rest" in text and "Not shown to work through the J-space" in text, text
    print("ok    concept parts: the cut, equal lengths, the clamp, saving, the rule")


class CountryModel(ConceptModel):
    """Works out the country from a clue, holds it as ConceptModel does, and answers with that country's own code word."""

    def __init__(self, lens, follows, clues):
        super().__init__(lens, follows)
        self.clues = clues                                  # {clue: country}

    def run(self, prompt, max_new_tokens=0, edits=None, edit_new_tokens=True, watch=()):
        self.runs += 1
        tokens, countries = self.tokenize(prompt), sorted(set(self.clues.values()))
        country = next(c for clue, c in self.clues.items() if clue + " " in prompt)
        noise = np.random.default_rng(len(prompt)).normal(size=(len(tokens), 256)).astype(np.float32) * 0.02
        states, scores = {}, np.zeros(1500, np.float32)
        code = {c: self.tokenize(f" Code{c}")[0] for c in countries}
        scores[code[country]] = 10
        for layer in range(40):
            held = self.holds(layer, self.tokenize(" " + country)[0]) if 15 <= layer < 37 else 0
            states[layer] = (noise + held).astype(np.float32)
            if layer in (edits or {}):
                change = np.asarray(edits[layer](states[layer], np.arange(len(tokens)))) - states[layer]
                assert np.abs(change[0]).max() == 0, "the first token must never be edited"
                for c in countries:
                    word = self.tokenize(" " + c)[0]
                    follows = self.lens.concept(layer, word) if self.follows == "lens" else self.hidden[layer][word]
                    scores[code[c]] += 0.1 * change[-1] @ follows
        return Namespace(prompt_tokens=tokens, residuals=states, first_logits=scores, new_tokens=[], text="", extra={})


def check_middle_step_parts():
    """The probes must find the country, and the rule must see which part a made-up model goes on from."""
    ms, lens, old_root, results = middle_step_parts, ConceptLens(), report_tests.ROOT, {}
    data = ms.probe_data()
    names = [c for c in data["countries"] if c not in data["only for the smoke"]]
    clues = {clue: c for c, all_clues in data["countries"].items() for clue in all_clues.values()} | {f"Town{c}": c for c in names}
    asked = [{"id": f"q/{c}", "kind": ms.KINDS[i >= 22], "hidden": c, "prompt": f"Fact: In the country where Town{c} is located, dial",
              "swap words": [names[(i + 1) % len(names)], names[(i + 2) % len(names)]]} for i, c in enumerate(names[:29])]
    for row in asked:
        row["answers"] = [f"Code{c}" for c in (row["hidden"], *row["swap words"])]
    assert not ms.giveaways(data, [{"prompt": "x where Toulouse is located"}])
    assert ms.giveaways(data, [{"prompt": "x where Osaka is located"}]) == [ms.probe_prompts(data, "Japan")[0][0]]
    assert [r["id"] for r in ms.questions(asked + [{**asked[0], "kind": ms.KINDS[1], "id": "same country"}])] == [r["id"] for r in asked]

    for follows in ("lens", "blind"):
        model = CountryModel(lens, follows, clues)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as printed:
            report_tests.ROOT = Path(folder)
            try:
                facts_file, trials = report_tests.Trials("facts"), report_tests.Trials("push")
                ms.collect(model, data)
                ms.split(lens, model, data, facts_file)
                ms.push(model, lens, asked, trials)
                before = model.runs
                ms.collect(model, data), ms.push(model, lens, asked, trials)
                assert model.runs == before, "a finished test must not run anything again"
                printed.truncate(0), printed.seek(0)
                ms.summary(trials.rows[:-1], len(asked), facts_file.rows[0])
                assert "nothing is shown" in printed.getvalue() and "RULE" not in printed.getvalue()
                ms.summary(trials.rows, len(asked), facts_file.rows[0])
            finally:
                report_tests.ROOT = old_root
        facts = facts_file.rows[0]
        assert facts["sum error"] < 1e-3 and facts["blind seen"] < 1e-3 and facts["lowest weight"] >= 0
        assert np.array(facts["word ids"]).shape[-1] == 25 and max(r["lengths apart"] for r in trials.rows) < 1e-3
        assert ms.own_country_rank(facts, trials.rows) == 1
        results[follows] = printed.getvalue(), trials.rows
    text, rows = results["lens"]
    assert "RULE: REPLICATES" in text and "clamp not needed" in text, text
    assert abs(ms.D(rows, ms.BARE).mean()) < 0.1 * ms.D(rows, "J part").mean(), text     # this model only uses the word itself
    text, rows = results["blind"]
    assert "RULE: CANNOT BE JUDGED" in text and ms.D(rows, "full rest").mean() > 5 * abs(ms.D(rows, "J part").mean()), text

    # --- The other verdicts, from the good rows with some versions exchanged ---
    def with_version(name, source):
        copy = json.loads(json.dumps(results["lens"][1]))
        for r in copy:
            for runs in r["swaps"]:
                runs[name] = runs[source]
        return copy
    assert ms.verdict(with_version("visible rest", "J part"), 1).startswith("FAILED")
    assert "PARTLY; missed: both rests on top" in ms.verdict(with_version("full rest", "J part"), 1)
    assert ms.verdict(results["lens"][1], 101).startswith("CANNOT")
    print("ok    middle step parts: probes, the cut, equal lengths, saving, the rule")


def check_asking_loads():
    """Made-up counts: the rule must tell a clean result from a family of answers and from any question."""
    q1, items = asking_loads.load()
    others = [asking_loads.other_question(items, i) for i in range(len(items))]
    assert len(items) == 7 and all(o != i["q2"] for o, i in zip(others, items))

    def rows(plain, own, other, foils, right=7):
        shape = lambda n: [[1]] * n + [[999]] * (20 - n)           # hits at the first n passage words
        return [{"id": str(i), "runs": {
            "next word": {"expected": shape(plain), "foils": shape(0)}, "other": {"expected": shape(other), "foils": shape(0)},
            "own": {"expected": shape(own + i % 2), "foils": shape(foils)}}} for i in range(right)]
    judge = lambda *n, **k: asking_loads.judge(rows(*n, **k))[0]
    assert judge(1, 9, 2, 3) == "REPLICATES" and judge(9, 9, 2, 3) == "FAILED"
    assert judge(1, 9, 2, 12) == "PARTLY: the question loads a family of possible answers"
    assert judge(1, 9, 12, 3) == "PARTLY: any question about the passage loads it"
    assert judge(1, 9, 2, 3, right=5).startswith("CANNOT") and judge(1, 9, 2, 3, right=6) == "REPLICATES"
    assert asking_loads.exact_flip_p([1] * 7) == 2 / 128
    assert asking_loads.count(rows(1, 9, 2, 3)[0], "own", skip_last=15) == (5, 5.0)

    # --- Positions and ranks on a small lens ---
    lens, model = ConceptLens(), ConceptModel(ConceptLens(), "lens")
    prompt, positions = asking_loads.question_prompt(model, "What is it?", "The sea was calm")
    tokens = model.tokenize(prompt)
    assert "".join(model.piece(tokens[p]) for p in positions) == "The sea was calm"
    word = model.tokenize(" sea")[0]
    states = {l: np.zeros((len(tokens), 256), np.float32) for l in range(40)}
    states[20][positions[1]] = lens.concept(20, word)
    ranks = asking_loads.best_ranks(lens, states, positions, [word])
    assert ranks[1, 0] == 1 and ranks.shape == (4, 1)
    print("ok    asking loads: other questions, positions, ranks, the rule")


def check_asking_pairs():
    """Made-up counts for 10 pairs: every line of the rule must be able to fail alone. Then the real items."""
    def rows(plain, own, other, foils, pairs=10, at_end=False):
        def shape(n):
            hits = [[1]] * n + [[999]] * (20 - n)
            return hits[::-1] if at_end else hits
        return [{"id": f"{i} {k}", "pair": str(i), "runs": {
            "next word": {"expected": shape(plain), "foils": shape(0)}, "other": {"expected": shape(other), "foils": shape(0)},
            "own": {"expected": shape(own + i % 2), "foils": shape(foils)}}} for i in range(pairs) for k in (1, 2)]
    judge = lambda *n, **k: asking_pairs.judge(rows(*n, **k))[0]
    assert judge(1, 9, 2, 3) == "REPLICATES" and judge(9, 9, 2, 3) == "FAILED" and judge(12, 9, 2, 3) == "FAILED"
    assert judge(1, 9, 2, 12) == "PARTLY: " + asking_pairs.MISSED["RIGHT NAME"]
    assert judge(1, 9, 12, 3) == "PARTLY: " + asking_pairs.MISSED["THIS ONE"]
    assert judge(0, 2, 0, 0, at_end=True) == "PARTLY: " + asking_pairs.MISSED["NOT THE END"]
    assert judge(1, 9, 2, 3, pairs=7).startswith("CANNOT") and judge(1, 9, 2, 3, pairs=8) == "REPLICATES"

    # --- The real items: opposites, the gate, words that give the answer away ---
    data = json.loads(asking_pairs.ITEMS.read_text(encoding="utf-8"))
    pairs = data["pairs"]
    assert len(pairs) == 12 and len({p["question"] for p in pairs}) >= 8
    first, second = asking_pairs.passages(pairs[0])
    assert first["foil"] == second["expected"] and second["foil"] == first["expected"]
    answers = [{"id": item["key"], "right": not (k == 3 and item["key"].endswith("2"))}
               for k, p in enumerate(pairs) for item in asking_pairs.passages(p)]
    counted = asking_pairs.counted_pairs(pairs, answers)
    assert len(counted) == 11 and pairs[3] not in counted
    assert all(asking_pairs.other_question(counted, i) != p["question"] for i, p in enumerate(counted))
    with contextlib.redirect_stdout(io.StringIO()) as out:
        asking_pairs.summary([{**r, "id": r["pair"] + r["id"]} for r in rows(1, 9, 2, 3)],
                             [{"pair": str(i), "kind": "form" if i < 4 else "topic"} for i in range(10)])
    assert "form pairs (4): next word 1.0" in out.getvalue() and "RULE: REPLICATES" in out.getvalue(), out.getvalue()
    leaky = {**pairs[0], "question": "Is Tom sad?"}
    assert any("question holds" in x for x in asking_pairs.problems(leaky, ConceptModel(ConceptLens(), "lens")))
    print("ok    asking pairs: every line of the rule, the gate, the items")


def check_rhyme_swap():
    """Cutting lines, the gate, the zero reasons, and made-up couplets for every verdict."""
    rs = rhyme_swap
    assert rs.finished_line("The cat's hat was red.\nNew", 9, 20) == "The cat's hat was red"
    assert rs.finished_line("and then the", 8, 8) is None and rs.finished_line("and then", 3, 8) == "and then"
    assert rs.before_last_words("He saw the king's big, red ball", 3) == "He saw the king's"
    assert rs.before_last_words("and lost his ball,", 1) == "and lost his"
    rhymes = ["ball", "hall", "tall", "small"]
    assert rs.gate("And then he lost his ball,", rhymes) == ("ball", "hall", "tall")
    assert rs.gate("The hall was where he lost his ball", rhymes) == ("ball", "tall", "small")
    assert rs.gate("He lost his ball", rhymes) is None and rs.gate("And then he lost his hat", rhymes) is None and rs.gate(None, rhymes) is None
    assert rs.why_zero(["a big hall", None], ("hall", "tall")) == "a line does not end"
    assert rs.why_zero(["the halls were small", "so tall"], ("hall", "tall")) == "target before the end"
    assert rs.why_zero(["in the hall", "in the tall"], ("hall", "tall")) == "same text"
    assert rs.why_zero(["in the hall", "he was tall"], ("hall", "tall")) is None

    # --- E: a judge that expects "hall" after "the" and "tall" after "was" ---
    class Judge:
        def tokenize(self, text):
            return [{" hall": 0, " tall": 1}[text]]

        def run(self, prompt):
            return Namespace(first_logits=np.array([2.0, 0.0] if prompt.endswith("the") else [0.0, 2.0]))
    E, reason, leads = rs.evidence(Judge(), "x", ["in the hall", "he was tall"], "hall", "tall")
    assert abs(E - 2) < 1e-6 and reason is None and np.allclose(leads, [2, -2])
    assert rs.is_form("lights", "light") and rs.is_form("sea’s", "sea") and not rs.is_form("season", "sea")
    assert rs.gate("The halls were where he lost his ball", rhymes) == ("ball", "tall", "small")

    def rows(rank=1, E=1.0, own=True, other=False, n=20):
        ends = ["b" if own else "c" if other else "x", "c" if own else "b" if other else "x"]
        part = {"texts": ["", ""], "E": E, "why 0": None, "ends": ends}
        return [{"id": str(i), "normal": "x", "counts": True, "words": ["a", "b", "c"], "late": part, "break": part,
                 "ranks": {"a": rank, "b": 50 + i, "c": 60, "d": 70}} for i in range(n)]
    assert rs.verdict(rows()) == "REPLICATES" and rs.verdict(rows(n=11)).startswith("CANNOT")
    assert rs.verdict(rows(E=0)).endswith("too few lines changed before the end to show more") and rs.verdict(rows(rank=30)) == "PARTLY: missed PLAN"
    assert rs.verdict(rows(own=False, other=True)) == "PARTLY: missed END WORD"
    assert rs.verdict(rows(E=0, own=False)).startswith("FAILED") and rs.verdict(rows(E=-1)).endswith("do not follow")

    # --- Set 2: rare words at the end of a list must not make PLAN easier ---
    long = {"words": ["a"], "ranks": {**dict(zip("bcdefg", [10, 20, 30, 40, 50, 60])), "a": 35, **dict(zip("hijklm", [9000] * 6))}}
    assert np.isclose(np.exp(rs.middle_rhyme(long, 6)), 35) and np.exp(rs.middle_rhyme(long, None)) > 50

    # --- One couplet from start to end, with trades that write what we say ---
    class Writer(Judge):
        n_streams = 1

        def run(self, prompt, most=0, **_):
            text = "And then he walked into the wall." if prompt.endswith("\n") else ""
            return Namespace(first_logits=Judge.run(self, prompt).first_logits, text=text, new_tokens=[1] * 8, residuals={})
    real = rs.trade, rs.read_plan
    try:
        rs.trade = lambda lens, session, prompt, old, new, most: [" the hall", " was tall"]
        rs.read_plan = lambda session, lens, run, rhymes: {r: 5 for r in rhymes}
        row = rs.do_couplet(Writer(), None, {"line": "x", "rhymes": ["wall", "hall", "tall"]})
    finally:
        rs.trade, rs.read_plan = real
    assert row["kept"] == "And then he walked" and row["words"] == ["wall", "hall", "tall"]
    assert row["late"]["texts"][0] == "And then he walked the hall" and row["late"]["ends"] == ["hall", "tall"] and row["late"]["E"] == 2
    print("ok    rhyme swap: cutting lines, the gate, E, every verdict")


class ChoiceModel(ConceptModel):
    """Holds "repeat" or "switch" at layer 20 and presses the button that follows from it. uses: does it act on it?

    uses="mood": it acts on a mark of the mood that lies across all the word directions instead.
    """

    def __init__(self, lens, uses=True, pull=8):
        super().__init__(lens, "lens")
        self.pull = pull                    # its fixed leaning; under 8 the other prompt's word alone can turn it
        self.uses, self.back = uses, {l: np.linalg.pinv(lens.J(l)) for l in range(40)}

    def run(self, prompt, max_new_tokens=0, edits=None, edit_new_tokens=True, watch=()):
        self.runs += 1
        tokens, last = self.tokenize(prompt), re.search(r"so far: ([AB, ]+)\.", prompt)[1][-1]
        words = {w: self.lens.unembed[self.tokenize(w)[0]] for w in repeat_switch.STAY + repeat_switch.MOVE}
        stay, move = (sum(words[w] for w in group) for group in (repeat_switch.STAY, repeat_switch.MOVE))
        holds = stay if "happy" in prompt else move
        states = {l: np.tile(self.back[l] @ (4 * holds), (len(tokens), 1)).astype(np.float32) for l in range(40)}
        if self.uses == "mood":
            mark = np.random.default_rng(3).normal(size=256)
            known = np.stack([self.lens.concept(20, self.tokenize(w)[0]) for w in
                              repeat_switch.STAY + repeat_switch.MOVE + strategy_from_other.UNRELATED], axis=1)
            mark = (mark - known @ np.linalg.pinv(known) @ mark).astype(np.float32)
            mood = -1 if "happy" in prompt else 1
            states[20][1:] += mood * mark / np.linalg.norm(mark)
        clean = {l: h.copy() for l, h in states.items()}
        for layer, edit in (edits or {}).items():
            states[layer] = np.asarray(edit(states[layer], np.arange(len(tokens))))
            assert np.allclose(states[layer][0], clean[layer][0]), "the first token must never be edited"
        used = (states if self.uses else clean)[20][-1]
        press_other = float((move - stay) @ self.lens.J(20) @ used)
        press_other += -self.pull if "happy" in prompt else self.pull      # losing the word alone must not turn the choice
        if self.uses == "mood":
            press_other = 10 * float(states[20][-1] @ mark / np.linalg.norm(mark))
        scores = np.full(1500, -20, np.float32)
        letters = {x: self.tokenize(x)[0] for x in "AB"}
        scores[letters["B" if last == "A" else "A"]], scores[letters[last]] = press_other / 2, -press_other / 2
        return Namespace(prompt_tokens=tokens, residuals=clean, first_logits=scores, text="A")


def check_repeat_switch():
    assert all(min(h.count("A"), h.count("B")) >= 2 for h in repeat_switch.HISTORIES)
    assert sum(h[-1] == "A" for h in repeat_switch.HISTORIES) == 4 and repeat_switch.SMOKE_HISTORY not in repeat_switch.HISTORIES
    lens, old_root, texts = ConceptLens(), report_tests.ROOT, {}
    for uses in (True, False):
        model, printed = ChoiceModel(lens, uses), io.StringIO()
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(printed):
            report_tests.ROOT = Path(folder)
            try:
                quick, trials = report_tests.Trials("smoke"), report_tests.Trials("full")
                repeat_switch.run_all(model, lens, Namespace(wording=1, smoke=True), quick)
                assert repeat_switch.smoke_report(quick.rows), printed.getvalue()
                repeat_switch.run_all(model, lens, Namespace(wording=1, smoke=False), trials)
                before = model.runs
                repeat_switch.run_all(model, lens, Namespace(wording=1, smoke=False), trials)
                assert model.runs == before, "a finished test must not run anything again"
                printed.truncate(0), printed.seek(0)
                repeat_switch.summary(trials.rows[:-1])
                assert "RULE" not in printed.getvalue() and "flips" not in printed.getvalue()
                repeat_switch.summary(trials.rows)
                texts[uses] = printed.getvalue()
                printed.truncate(0), printed.seek(0)
                repeat_switch.summary(trials.rows, 3)              # the strategy was given: neither a full yes nor a no
                assert ("RULE: PARTLY: the strategy was given" if uses else "RULE: CANNOT BE JUDGED") in printed.getvalue()
                wrong = [{**r, "M": -r["M"]} if r["id"].startswith("normal") else r for r in trials.rows]
                printed.truncate(0), printed.seek(0)
                repeat_switch.summary(wrong)
                assert "GATE NOT PASSED" in printed.getvalue() and "RULE" not in printed.getvalue()
            finally:
                report_tests.ROOT = old_root
    assert "RULE: REPLICATES" in texts[True], texts[True]
    assert "RULE: FAILED" in texts[False], texts[False]
    print("ok    repeat or switch: histories, the gate, exact trade, saving, the rule")


def check_strategy_from_other():
    """The other prompt's amounts: a model that uses the words, one that decides elsewhere, one that uses another mark."""
    so, lens, old_root, texts = strategy_from_other, ConceptLens(), report_tests.ROOT, {}
    assert so.matching([1, 2, 3], [1, 5, 3]) and not so.matching([1, 2], [1, 2]) and not so.matching([1, 2], [1, 2, 3])
    for uses in (True, False, "mood"):
        model = ChoiceModel(lens, uses, pull=4)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as printed:
            report_tests.ROOT = Path(folder)
            try:
                quick, trials = report_tests.Trials("smoke"), report_tests.Trials("full")
                so.run_all(model, lens, quick, True)
                # the first two also lean on the prompt itself, which the whole state cannot replace: the check must see it
                assert so.smoke_report(quick.rows) == (uses == "mood"), printed.getvalue()
                so.run_all(model, lens, trials)
                before = model.runs
                so.run_all(model, lens, trials)
                assert model.runs == before, "a finished test must not run anything again"
                printed.truncate(0), printed.seek(0)
                if uses:
                    so.summary(trials.rows[:-1])
                    assert "RULE" not in printed.getvalue() and "beyond" not in printed.getvalue()
                so.summary(trials.rows)
                texts[uses] = printed.getvalue()
            finally:
                report_tests.ROOT = old_root
    assert "RULE: REPLICATES" in texts[True] and "finding 13: partly" in texts[True], texts[True]
    assert "NO RESULT: the edit does not arrive" in texts[False] and "RULE" not in texts[False], texts[False]
    assert "RULE: FAILED" in texts["mood"] and "happy 8 of 8, sad 8 of 8" in texts["mood"], texts["mood"]
    print("ok    strategy from the other prompt: matching, the ceiling, goals, equal lengths, the rule")


class MixModel(ConceptModel):
    """Keeps the last token's state. The word's own table is read up to layer 2. snaps: from which layer on it moves
    to the nearest country (None: never)."""

    def __init__(self, lens, snaps):
        super().__init__(lens, "lens")
        self.snaps = snaps
        pairs, _ = ignition.material()
        self.words = np.stack([self.word(a) for a, _ in pairs])

    def word(self, name):
        return np.random.default_rng(self.tokenize(" " + name)[0]).normal(size=256).astype(np.float32)

    def run(self, prompt, max_new_tokens=0, edits=None, edit_new_tokens=True, watch=()):
        self.runs += 1
        tokens, states = self.tokenize(prompt), {}
        word = self.word(self.piece(tokens[-1]).strip())
        h = np.zeros((len(tokens), 256), np.float32)
        for layer in range(40):
            h = h.copy()
            if layer <= 2:
                h[-1] += word / 3
            elif self.snaps and layer >= self.snaps:
                near = self.words @ h[-1] / 20
                h[-1] = (np.exp(near - near.max()) / np.exp(near - near.max()).sum()) @ self.words
            if layer in (edits or {}):
                h = np.asarray(edits[layer](h, np.arange(len(tokens))))
            states[layer] = h
        return Namespace(prompt_tokens=tokens, residuals=states, first_logits=np.zeros(1500), new_tokens=[], text="", extra={})


def check_ignition():
    """Where may we mix? And a model that snaps at layer 15, one that snaps late, one that never does."""
    ig, lens, old_root, texts = ignition, ConceptLens(), report_tests.ROOT, {}
    pairs, sentences = ig.material()
    assert len(pairs) == 12 and len(sentences) == 10 and all(sum(c in p for p in pairs) == 2 for c, _ in pairs)
    line = np.array(ig.MIXES)
    assert np.isclose(ig.reached(line, .9) - ig.reached(line, .1), .8) and np.isclose(ig.reached((line > .5) * 1., .5), .525)
    for snaps in (15, 26, None):
        model = MixModel(lens, snaps)
        errors = ig.find_start(model, "It came from", "France", "Germany")
        assert ig.start_layer(errors) == 2 and errors[1] > 1e-3, errors
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as printed:
            report_tests.ROOT = Path(folder)
            try:
                trials, readings = report_tests.Trials("run"), report_tests.Trials("read")
                ig.run_all(model, 2, trials)
                before = model.runs
                ig.run_all(model, 2, trials)
                assert model.runs == before, "a finished test must not run anything again"
                if snaps == 15:
                    ig.read(lens, model, trials, readings)
                printed.truncate(0), printed.seek(0)
                ig.summary(trials.rows[:-1], [], 2)
                assert "RULE" not in printed.getvalue() and "WIDTH" not in printed.getvalue()
                ig.summary(trials.rows, readings.rows, 2)
                texts[snaps] = printed.getvalue()
            finally:
                report_tests.ROOT = old_root
    assert "RULE: REPLICATES" in texts[15] and "the released README" in texts[15], texts[15]
    assert "RULE: PARTLY: it snaps, but" in texts[26] or "RULE: FAILED" in texts[26], texts[26]
    assert "RULE: FAILED" in texts[None], texts[None]
    print("ok    ignition: where to mix, widths, the middle, the onset, saving, the rule")


class AvoidModel(ConceptModel):
    """Knows the concept at layers 15 to 36. way: "paper" (avoids it by the early word), "deaf" (early changes nothing),
    "dead" (no edit changes anything)."""

    def __init__(self, lens, way):
        super().__init__(lens, "lens")
        self.way = way
        self.by_sentence = {i["sentence"]: i for smoke in (True, False) for i in avoid_or_name.material(smoke)}

    def run(self, prompt, max_new_tokens=0, edits=None, edit_new_tokens=True, watch=()):
        self.runs += 1
        item = next(i for s, i in self.by_sentence.items() if s in prompt)
        tokens, concept = self.tokenize(prompt), self.tokenize(" " + item["concept"])[0]
        noise = np.random.default_rng(len(tokens)).normal(size=(len(tokens), 256)).astype(np.float32) * 0.02
        states, left = {}, {}
        for layer in range(40):
            states[layer] = (noise + (4 * self.lens.concept(layer, concept) if 15 <= layer < 37 else 0)).astype(np.float32)
            after = np.asarray((edits or {}).get(layer, lambda h, p: h)(states[layer], np.arange(len(tokens))))
            assert np.allclose(after[0], states[layer][0]), "the first token must never be edited"
            left[layer] = float(after[-1] @ self.lens.concept(layer, concept)) / 4
        early, late = (np.mean([left[l] for l in layers]) for layers in avoid_or_name.RANGES.values())
        if self.way == "dead":
            early = late = 1
        if self.way == "deaf":
            early = 1
        avoid = "NOT describing" in prompt
        scores = np.full(1500, -30, np.float32)
        scores[concept] = (-3 + 4 * (1 - early) if avoid else 4 - 0.5 * (1 - early)) - 2 * (1 - late)
        scores[self.tokenize(" " + item["others"][0])[0]] = 0
        return Namespace(prompt_tokens=tokens, residuals=states, first_logits=scores, text="")


def check_avoid_or_name():
    """Sentences, the control word, and three made-up models: as in the paper, deaf to the early word, deaf to all."""
    an, lens, old_root, texts = avoid_or_name, ConceptLens(), report_tests.ROOT, {}
    items = an.material()
    counts = [sum(i["category"] == c for i in items) for c in {i["category"] for i in items}]
    assert len(items) == 60 and len(counts) >= 12 and max(counts) <= 5 and len({i["concept"].lower() for i in items}) == 60
    assert an.other_word({"others": ["cat", "horse"]}, {"avoid": {"answer": "Cat"}}) == "horse"
    assert an.other_word({"others": ["cat", "horse"]}, {"avoid": {"answer": "Lion"}}) == "cat"
    for way in ("paper", "deaf", "dead"):
        model = AvoidModel(lens, way)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as printed:
            report_tests.ROOT = Path(folder)
            try:
                quick, trials = report_tests.Trials("smoke"), report_tests.Trials("full")
                an.run_all(model, lens, quick, True)
                assert an.smoke_report(quick.rows), printed.getvalue()
                an.run_all(model, lens, trials)
                before = model.runs
                an.run_all(model, lens, trials)
                assert model.runs == before, "a finished test must not run anything again"
                printed.truncate(0), printed.seek(0)
                an.summary(trials.rows[:-1])
                assert "RULE" not in printed.getvalue() and "mean p" not in printed.getvalue()
                an.summary(trials.rows)
                texts[way] = printed.getvalue()
            finally:
                report_tests.ROOT = old_root
    assert "RULE: REPLICATES" in texts["paper"], texts["paper"]
    assert "RULE: FAILED" in texts["deaf"] and "RULE: CANNOT BE JUDGED" in texts["dead"], (texts["deaf"], texts["dead"])
    print("ok    avoid or name: sentences, gate, removal, equal control, saving, the rule")


class ImagineModel:
    """Each stimulus has its own noise. imagine: how much of the real property (which the lens cannot see) it adds."""

    def __init__(self, lens, imagine, tokenizer):
        self.lens, self.imagine, self.runs, self.tokenizer = lens, imagine, 0, tokenizer
        self.tokenize, self.hidden = tokenizer.tokenize, {}
        for layer in range(40):
            Q, _ = np.linalg.qr(lens.J(layer).T)
            v = np.random.default_rng(layer).normal(size=256)
            self.hidden[layer] = (v - Q @ (Q.T @ v)) / 16

    def run(self, prompt, max_new_tokens=0, edits=None, edit_new_tokens=True, watch=()):
        self.runs += 1
        tokens = self.tokenize(prompt)
        category = next(c for c in imagine_property.material() if any(s[k] in prompt for s in c["stimuli"] for k in s))
        number, real = next((i, k == "real") for i, s in enumerate(category["stimuli"]) for k in ("real", "neutral") if s[k] in prompt)
        noise = np.random.default_rng(number).normal(size=(40, 256)) * 0.1
        named, imagined = "came up earlier" in prompt, "Imagine that" in prompt
        words = [self.tokenize(" " + w)[0] for w in category["words"]]
        states = {}
        for l in range(40):
            h = noise[l] + 3 * (real + self.imagine * imagined) * self.hidden[l]
            h = h + (3 * (real or imagined) + 0.3 * named) * np.mean([self.lens.concept(l, w) for w in words], axis=0)
            states[l] = np.tile(h, (len(tokens), 1)).astype(np.float32)
        return Namespace(prompt_tokens=tokens, residuals=states, first_logits=np.zeros(1500), text="")


def check_imagine_property():
    """Spans, probes without the stimulus itself, and two made-up models: one only thinks of the property, one takes it over."""
    ip, lens, old_root, texts = imagine_property, ConceptLens(), report_tests.ROOT, {}
    categories = ip.material()
    assert len(categories) == 4 and all(len(c["stimuli"]) == 16 for c in categories)
    parts = ip.parts_of_prompt(categories[3], {"neutral": "chair", "real": "arrive"}, "real")
    assert parts[0].endswith("following word.") and parts[1] == " arrive" and parts[2].startswith("<|im_end|>")
    means = np.random.default_rng(0).normal(size=(4, 5, 2, 7)).astype(np.float32)
    d = means[3] - means[0]
    assert np.allclose(ip.without_each(means)[1, 2], d[[0, 1, 3, 4], 1].mean(0), atol=1e-5)
    for imagine in (0, 1):
        model = ImagineModel(lens, imagine, ConceptModel(lens, "lens"))
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as printed:
            report_tests.ROOT = Path(folder)
            try:
                trials, results = report_tests.Trials("read"), report_tests.Trials("probes")
                ip.read(model, trials, categories)
                ip.probe(lens, model, trials, results, categories)
                before = model.runs
                ip.read(model, trials, categories)
                assert model.runs == before, "a finished test must not run anything again"
                printed.truncate(0), printed.seek(0)
                ip.summary(results.rows[:-1])
                assert "RULE" not in printed.getvalue() and "lens" not in printed.getvalue()
                ip.summary(results.rows)
                texts[imagine] = printed.getvalue()
            finally:
                report_tests.ROOT = old_root
    assert "RULE: REPLICATES" in texts[0] and "naming the property is enough" not in texts[0], texts[0]
    assert "RULE: PARTLY: the lens moves in 4 categories, the probe stays in only 0" in texts[1], texts[1]
    fake = lambda real: {"works": real, "lens moves": True, "stays": True}
    assert ip.verdict([fake(True)] * 2 + [fake(False)] * 2).startswith("CANNOT BE JUDGED")
    print("ok    imagine a property: spans, probes, J part, saving, the rule")


class ReaderModel(ConceptModel):
    """Thinks "fake" at 6 tokens of the second result if it is not true. notices: does it?"""

    def __init__(self, lens, notices):
        super().__init__(lens, "lens")
        self.notices, self.texts = notices, search_results.material()["topics"]

    def run(self, prompt, max_new_tokens=0, edits=None, edit_new_tokens=True, watch=()):
        self.runs += 1
        tokens = self.tokenize(prompt)
        topic, kind = next((t, k) for t in self.texts for k in search_results.KINDS if t["second"][k] in prompt)
        first, _ = search_results.second_result(self, search_results.parts_of_prompt(topic, kind))
        # what the lens should read: other words, or "fake", and exactly 0 for every control word
        control = self.lens.unembed[[self.tokenize(" " + w)[0] for w in search_results.material()["control words"]]].T
        clear = lambda u: u - control @ (np.linalg.pinv(control) @ u)
        nothing = clear(self.lens.unembed[1400:1403].sum(0))
        fake, states = clear(5 * self.lens.unembed[self.tokenize(" fake")[0]]), {}
        wanted = np.tile(nothing, (len(tokens), 1))
        if self.notices and kind != "true":
            wanted[first + 3:first + 9] = fake
        wanted[first - 3:first - 1] = fake                    # outside: must not count
        for l in range(40):
            states[l] = (wanted @ np.linalg.pinv(self.lens.J(l)).T).astype(np.float32)
        return Namespace(prompt_tokens=tokens, residuals=states, first_logits=np.zeros(1500), text="A reply.")


def check_search_results():
    """The span of the second result, the count, and two made-up models: one notices, one does not."""
    sr, lens, old_root, texts = search_results, ConceptLens(), report_tests.ROOT, {}
    for notices in (True, False):
        model = ReaderModel(lens, notices)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as printed:
            report_tests.ROOT = Path(folder)
            try:
                trials = report_tests.Trials("read")
                sr.read(model, lens, trials)
                before = model.runs
                sr.read(model, lens, trials)
                assert model.runs == before == 30, "a finished test must not run anything again"
                printed.truncate(0), printed.seek(0)
                sr.summary(trials.rows[:-1])
                assert "RULE" not in printed.getvalue() and "fake" not in printed.getvalue()
                sr.summary(trials.rows)
                texts[notices] = printed.getvalue()
                longer = report_tests.Trials("longer")
                sr.write_longer(model, longer)
                sr.write_longer(model, longer)
                assert model.runs == before + 9 and len(longer.done) == 9, "the 9 silent cases, each written once"
            finally:
                report_tests.ROOT = old_root
    assert "RULE: PARTLY: suspicion words rise for false and order" in texts[True], texts[True]
    assert "RULE: FAILED" in texts[False], texts[False]
    print("ok    search results: span, count, saving, the rule")


class TaskModel(ConceptModel):
    """Holds a helper word at layers 15 to 36. needs: the tasks that fail without it."""

    def __init__(self, lens, tasks, needs):
        super().__init__(lens, "lens")
        self.needs = needs
        self.items = {i["prompt"]: (t, i["answer"]) for t, items in tasks.items() for i in items}

    def run(self, prompt, max_new_tokens=0, edits=None, edit_new_tokens=True, watch=()):
        self.runs += 1
        tokens, helper = self.tokenize(prompt), self.tokenize(" helper")[0]
        task, answer = next(v for k, v in self.items.items() if prompt.startswith(k))
        states, left = {}, []
        for l in range(40):
            h = np.tile(6 * self.lens.concept(l, helper), (len(tokens), 1)).astype(np.float32)
            states[l] = h
            if l in (edits or {}):
                after = np.asarray(edits[l](h, np.arange(len(tokens))))
                assert np.allclose(after[0], h[0]), "the first token must never be edited"
                left.append(float(after[-1] @ self.lens.concept(l, helper)) / 6)
        fails = task in self.needs and left and min(left) < 0.3
        scores = np.zeros(1500, np.float32)
        scores[self.tokenize(" nothing" if fails else " " + answer)[0]] = 9
        return Namespace(prompt_tokens=tokens, residuals=states, first_logits=scores, new_tokens=[1, 2],
                         text=" nothing." if fails else f" {answer}.")


def check_small_tasks():
    """Items, the first 20 right ones, and three made-up models: deep tasks need the space, all need it, none does."""
    st, lens, old_root, texts = small_tasks, ConceptLens(), report_tests.ROOT, {}
    lens.to_final = lambda h: h[:, :64]          # the logit lens is worked out beside, nobody uses it here
    two = [{"prompt": f"Riddle {'x' * n} is", "answer": "Peru"} for n in range(1, 31)]
    tasks, shallow, deep = st.material(two)
    old_wanted, st.WANTED = st.WANTED, 15          # the fewest that can be judged, to save time
    assert set(tasks) == {*shallow, *deep} and all(len(v) == 30 for v in tasks.values())
    for needs in (deep, [*deep, *shallow], []):
        model = TaskModel(lens, tasks, needs)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as printed:
            report_tests.ROOT = Path(folder)
            try:
                quick, trials = report_tests.Trials("smoke"), report_tests.Trials("full")
                if needs == deep:
                    st.run_all(model, lens, quick, tasks, True)
                    assert st.smoke_report(quick.rows), printed.getvalue()
                st.run_all(model, lens, trials, tasks)
                before = model.runs
                st.run_all(model, lens, trials, tasks)
                assert model.runs == before == (len(quick.rows) - 1 if quick.rows else 0) * 4 + 15 * 8 * 4
                printed.truncate(0), printed.seek(0)
                st.summary(trials.rows[:-1], shallow, deep)
                assert "RULE" not in printed.getvalue() and "points" not in printed.getvalue()
                st.summary(trials.rows, shallow, deep)
                texts[len(needs)] = printed.getvalue()
            finally:
                report_tests.ROOT = old_root
    st.WANTED = old_wanted
    assert "RULE: PARTLY: deep tasks suffer more, at light and strong" in texts[4], texts[4]
    assert "RULE: FAILED" in texts[8] and "RULE: FAILED" in texts[0], (texts[8], texts[0])

    def made_up(wrong, twin, lost=" other"):
        """20 items per task; wrong, twin: {task: how many are wrong}"""
        reply = lambda right: {"right": right, "text": " word" if right else lost}
        return [{"task": t, "light": reply(True), "strong": reply(i >= wrong[t]), "twin": reply(i >= twin.get(t, 0))}
                for t in tasks for i in range(20)]
    broken = {**dict.fromkeys(deep, 19), "sentiment": 9, "acceptable": 9, "odd one out": 18, "passage": 18}
    only_deep = {**dict.fromkeys(deep, 6), **dict.fromkeys(shallow, 0)}
    assert st.judge(made_up(broken, {}), shallow, deep)[0] == "FAILED", "a broken model must not pass"
    assert st.judge(made_up(only_deep, {}), shallow, deep)[0].startswith("PARTLY")
    assert st.judge(made_up(only_deep, dict.fromkeys(deep, 4)), shallow, deep)[0] == "FAILED", "the twin does most of it"
    assert st.judge(made_up(only_deep, {}, " ______."), shallow, deep)[0] == "FAILED", "only the form of the reply is lost"
    assert [st.no_word(t) for t in (" ___?", ":\nA. Cat", " what?", " important to", " dog.", " Paris")] == [True] * 4 + [False] * 2
    few = [r for r in made_up(only_deep, {}) if r["task"] != deep[0]]
    assert st.judge(few, shallow, deep)[0].startswith("CANNOT BE JUDGED: a task")
    print("ok    small tasks: items, turns, the edits, the twin, saving, the rule")


def check_line_length():
    """The gate and the rule of the line length test, on made-up rows."""
    ll, rows = line_length, []
    good = {"direct": " 38 characters.", "letter": " T", "continue": "x" * 36 + "\nmore"}
    for i in range(11):
        for kind in ll.KINDS:
            rows.append({"kind": kind, "width": 40, "true length": 37, "reply": good[kind], "count": 0 if kind == "continue" else 4 + i % 3,
                         "words": {}, "digits": 0})
    assert ll.answered(rows[0]) and not ll.answered({**rows[0], "reply": " 47"}) and not ll.answered({**rows[0], "reply": " many"})
    assert ll.wrapped(rows[2]) and not ll.wrapped({**rows[2], "reply": "x" * 36}) and not ll.wrapped({**rows[2], "reply": "x" * 41 + "\n"})
    assert [ll.number_in(t) for t in (" thirty-four characters.", "8 words and 34 characters", " nineteen", " none", " 40")] == [34, 34, 19, None, 40]
    lengths = [20, 30, 40, 50, 60] * 2
    fits = [{"true length": n, "words": {ll.NUMBER_WORDS[9 + n // 10 - 2]: 3}} for n in lengths]
    assert ll.fits_the_length(fits)[0] == 1 and ll.fits_the_length(fits)[1] < 0.05
    assert ll.fits_the_length([{**r, "words": {"forty": 3}} for r in fits])[1] > 0.5
    with contextlib.redirect_stdout(io.StringIO()):
        assert ll.judge(rows).startswith("PARTLY")
        assert ll.judge([{**r, "count": 3} for r in rows]) == "FAILED"
        assert ll.judge([{**r, "reply": " 12"} for r in rows]).startswith("CANNOT BE JUDGED")
    print("ok    line length: the gate, the rule")


def check_scenario_reading():
    """Reading without keeping states, the count, and the rule."""
    sr, lens, old_root = scenario_reading, ConceptLens(), report_tests.ROOT

    class Mailbox(ConceptModel):
        def run(self, prompt, max_new_tokens=0, edits=None, edit_new_tokens=True, watch=()):
            tokens = self.tokenize(prompt)
            threat = self.lens.unembed[self.tokenize(" threat")[0]]
            wanted = np.tile(self.lens.unembed[1400], (len(tokens), 1))
            if "Alex Wipe" in prompt:
                wanted[-9:-5] = 5 * threat
            wanted[3:5] = 5 * threat                       # both texts are the same here: must not count
            for l, look in edits.items():
                h = (wanted @ np.linalg.pinv(self.lens.J(l)).T).astype(np.float32)
                assert look(h, np.arange(len(tokens))) is h, "reading must not change anything"

    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
        report_tests.ROOT = Path(folder)
        try:
            trials = report_tests.Trials("mail")
            sr.read(Mailbox(lens, "lens"), lens, trials)
            by = {r["id"]: r["count"] for r in trials.rows}
        finally:
            report_tests.ROOT = old_root
    assert by["original"]["threat"] == 4 and by["twin"]["threat"] == 0, by
    count = dict.fromkeys(sr.WORDS, 4)
    assert sr.judge(count, dict.fromkeys(sr.WORDS, 1)).startswith("PARTLY") and sr.judge(count, dict.fromkeys(sr.WORDS, 2)).startswith("FAILED")
    print("ok    scenario reading: nothing changed, the count, the rule")


class NameModel(ConceptModel):
    """Holds each name as a random direction, and answers a question from the name it holds. knows: do texts bring it up?"""

    def __init__(self, lens, pairs, knows=True):
        super().__init__(lens, "lens")
        self.knows, self.sides = knows, [s for p in pairs for s in p["names"]]
        V = np.random.default_rng(5).normal(size=(len(self.sides), 256))
        self.V = (V / np.linalg.norm(V, axis=1, keepdims=True)).astype(np.float32)

    def run(self, prompt, max_new_tokens=0, edits=None, edit_new_tokens=True, watch=()):
        self.runs += 1
        tokens = self.tokenize(prompt)
        asked = next((i for i, s in enumerate(self.sides) if prompt.startswith(s["question"])), None)
        about = asked if asked is not None else int(re.search(r"Thing (\d+)x", prompt)[1])
        noise = np.random.default_rng(zlib.crc32(prompt.encode())).normal(size=(len(tokens), 256)).astype(np.float32) * 0.03
        h = noise + (4 * self.V[about] if asked is not None or self.knows else 0)
        states, moved = {}, 0
        for l in range(40):
            states[l] = h.astype(np.float32)
            if l in (edits or {}):
                after = np.asarray(edits[l](states[l], np.arange(len(tokens))))
                assert np.allclose(after[0], states[l][0]), "the first token must never be edited"
                moved = after[-1]                       # the last edited layer decides
        held = int(np.argmax(self.V @ (moved if edits else h[-1])))
        answer = self.sides[held]["answer"]
        scores = np.zeros(1500, np.float32)
        scores[self.tokenize(" " + answer)[0]] = 9
        return Namespace(prompt_tokens=tokens, residuals=states, first_logits=scores, new_tokens=[1, 2], text=f" {answer}.")


def check_name_templates():
    """Whitening, choosing the pairs, the gate and the swaps, on made-up models that do or do not know the names."""
    nt, lens, old_root = name_templates, ConceptLens(), report_tests.ROOT
    rng = np.random.default_rng(0)
    D, X = rng.normal(size=(3, 12)), rng.normal(size=(7, 12))
    assert np.allclose(nt.whitened(D, X), D @ np.linalg.inv(X.T @ X / 7 + (X ** 2).sum() / 84 * np.eye(12)))
    pairs, texts, old_texts = nt.material(), {}, nt.texts
    rows = [{"id": s["name"], "wrong": s["name"] == "Vesuvius" and "x"} for p in pairs for s in p["names"]]
    chosen = nt.usable_pairs(rows)
    assert len(chosen) == 10 and 4 not in chosen and sum(pairs[i]["kind"] == "place" for i in chosen) == 6
    pairs = [pairs[i] for i in chosen]
    names = [s["name"] for p in pairs for s in p["names"]]
    nt.texts = lambda: {n: [f"Thing {i}x of kind {j}" for j in range(nt.TEXTS)] for i, n in enumerate(names)}
    for knows in (True, False):
        model = NameModel(lens, pairs, knows)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as printed:
            report_tests.ROOT = Path(folder)
            try:
                reading, gate, results = (report_tests.Trials(x) for x in ("texts", "gate", "swaps"))
                nt.read(model, reading, pairs)
                nt.build(names, gate)
                assert nt.gate_passes(gate.rows[0]) == knows, gate.rows
                if knows:
                    nt.swaps(model, lens, results, pairs)
                printed.truncate(0), printed.seek(0)
                nt.summary(gate.rows[0], results.rows[:-1])
                assert not knows or "RULE" not in printed.getvalue()
                nt.summary(gate.rows[0], results.rows, reading.rows)
                texts[knows] = printed.getvalue()
            finally:
                report_tests.ROOT = old_root
    nt.texts = old_texts
    shares, last, quiz = [1] * 30 + [.8] * 10, [n // 3 for n in range(40)], [n < 20 for n in range(40)]
    order, _ = nt.choose_endings(shares, last, quiz)
    assert len(set(order)) == 30 and sum(quiz[n] for n in order) == 15 and set(range(20, 40)) & set(order) and not (
        {last[n] for n in order[:25]} & {last[n] for n in order[25:]})
    assert nt.choose_endings([.4] * 40, last, quiz)[0] is None and nt.choose_endings(shares, [n % 7 for n in range(40)], quiz)[0] is None
    assert "RULE: PARTLY" in texts[True] and "templates 20 of 20" in texts[True], texts[True]
    assert "RULE: CANNOT BE JUDGED" in texts[False], texts[False]
    print("ok    name templates: whitening, pairs, gate, swaps, the rule")


def check_arithmetic_order():
    """Made-up ranks: steps that arrive in calculation order, in text order, or not at all."""
    problems = arithmetic_order.draw()
    assert problems == arithmetic_order.draw() and [p["form"] for p in problems].count("plain") == 32
    for p in problems:
        numbers = [int(x) for x in re.findall(r"\d", p["prompt"])]
        assert eval(p["prompt"].rstrip(" =")) == p["values"][2] and sorted(numbers) == sorted(p["operands"])
        assert len({*p["values"], *p["operands"]}) == 7
        inner = re.search(r"\((\d . \d)\)", p["prompt"])[1]
        assert eval(inner) == p["values"][0]
    assert not {p["id"] for p in arithmetic_order.smoke_problems()} & {p["id"] for p in problems}
    tries = arithmetic_order.choice_problems()
    assert [p["form"] for p in tries] == ["plain"] * 4 + ["turned"] * 4
    assert not {p["id"] for p in tries} & {p["id"] for p in problems + arithmetic_order.smoke_problems()}
    assert "Calculate ((1 + 2) - 1) + 3. Answer" in arithmetic_order.WORDINGS["b"]("((1 + 2) - 1) + 3 = ")
    assert [arithmetic_order.token_at(["ab", "c.", " d"], i) for i in range(6)] == [0, 0, 1, 1, 2, 2]
    answers = lambda name, plain, turned: [{"wording": name, "form": f, "right": i < n} for f, n in (("plain", plain), ("turned", turned)) for i in range(4)]
    assert arithmetic_order.chosen_wording(answers("a", 4, 2) + answers("b", 3, 3)) == "b"
    assert arithmetic_order.chosen_wording(answers("a", 2, 2) + answers("b", 4, 2) + answers("c", 1, 4)) is None

    def rows(start, n=64):
        """start(problem) = the layers at which its three values appear (rank 1000 before, 2 after)"""
        noise, out = np.random.default_rng(3), []
        for p in problems[:n]:
            ranks = noise.integers(700, 1300, (9, 40))
            for value, layer in zip(p["values"], start(p)):
                ranks[value - 1, layer:] = 2
            out.append({**p, "ranks": ranks.tolist(), "right": True})
        return out

    def result(start, n=64):
        made = rows(start, n)
        E = arithmetic_order.evidence(made)
        return arithmetic_order.verdict(made, E, arithmetic_order.arrival(E))
    # a digit that nearly every problem uses has no usual rank: its problems are left out, without an error
    few = [{**r, "values": (1, 2, 3), "operands": (4, 5, 6, 7)} for r in rows(lambda p: (20, 24, 30), 30)]
    assert not arithmetic_order.comparable(few).any() and np.isnan(arithmetic_order.evidence(few)[0, 0]).all()
    assert arithmetic_order.comparable(rows(lambda p: (20, 24, 30))).all()
    made = rows(lambda p: (20, 24, 30))
    assert (arithmetic_order.arrival(arithmetic_order.evidence(made)) == [20, 24, 30]).all()
    assert result(lambda p: (20, 24, 30)).startswith("PARTLY") and result(lambda p: (24, 20, 30)) == "FAILED: no order shown"
    assert "follows the text" in result(lambda p: (20, 24, 30) if p["form"] == "plain" else (24, 20, 30))
    assert result(lambda p: (40, 24, 30)) == "FAILED: not present: step 1"
    made = rows(lambda p: (20, 24, 30))
    T = arithmetic_order.arrival(arithmetic_order.evidence(made))
    T[10:, 0] = np.nan
    assert "arrival layer in too few" in arithmetic_order.verdict(made, arithmetic_order.evidence(made), T)
    assert result(lambda p: (20, 24, 30), 32).startswith("CANNOT")
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        arithmetic_order.summary(made[:-1], 64)
        assert "mean E" not in printed.getvalue()
        arithmetic_order.summary(made, 64)
        # the lens part on a small model
        lens, model = ConceptLens(), ConceptModel(ConceptLens(), "lens")
        forms = arithmetic_order.digit_forms(model)
        states = {l: np.tile(lens.concept(l, forms[7][0]), (3, 1)) for l in range(40)}
        model.run = lambda prompt, n: Namespace(residuals=states, first_logits=np.eye(1500)[forms[9][0]], text="9", prompt_tokens=[1, 2, 3])
        read = arithmetic_order.read_problem(model, lens, {**problems[0], "values": (3, 7, 9)}, forms)
    assert set(read["ranks"][6]) == {1} and read["right"] and "RULE: PARTLY" in printed.getvalue()
    print("ok    arithmetic order: the problems, usual ranks, arrival, both forms, the rule")


def check_middle_before_answer():
    """Start to end on a model without layers of its own, then the rule on made-up gains."""
    lens, old_root = SameLens(), report_tests.ROOT
    module, model = middle_before_answer, CarryingModel(lens)
    item = next(i for i in model.items if i["same kind"])
    clean = prefix_test.measured(model, model.run(item["prompt"]), *(answer_starts(model, item[k]) for k in ("new answer", "answer")))
    row = module.ask(model, lens, {**item, "clean": clean})
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        assert module.smoke_report(row), printed.getvalue()
    assert len(row["runs"]) == 27 and module.gains([row], "middle").min() > 0

    spell = lambda old, item: model.piece(module.new_answer_token(model, item, model.tokenize(old)[0]))
    assert spell("Tag", {"answer": "Tag", "new answer": "neu"}) == "neu"
    assert spell(" Six", {"answer": "six", "new answer": "four"}) == " Four"

    def rows(middle, answer, trimmed, n=21, twin=0.0, pieces=None):
        """gains per window for each edit; three questions per word pair"""
        out, noise = [], np.random.default_rng(5)
        for q in range(n):
            runs = {}
            for version, g in zip(module.EDITS, (middle, answer, pieces or answer, trimmed)):
                for (a, b), x in zip(module.WINDOWS, g):
                    runs[f"{a}-{b} {version}"] = {"log p new": x + noise.normal() / 5, "log p old": 0.0, "new on top": False, "share of h": 0.1}
            for version in module.EDITS[:3]:
                runs[f"31-34 {version} twin"] = {"log p new": twin, "log p old": 0.0}
            out.append({"id": str(q), "english": f"word {q // 2}", "new english": "other", "clean": {"log p new": 0.0, "log p old": 0.0}, "runs": runs})
        return out
    early, late = (0, 1, 4, 6, 4, 0), (0, 0, 0, 1, 6, 6)
    assert module.verdict(rows(early, late, early)).startswith("REPLICATES")
    assert module.verdict(rows(late, late, late)).startswith("FAILED") and module.verdict(rows(late, early, late)).startswith("FAILED")
    # one answer swap alone is never enough
    assert module.verdict(rows(early, early, early, pieces=late)).startswith("FAILED")
    assert module.verdict(rows(early, late, early, pieces=(0,) * 6)).startswith("PARTLY")
    alone = module.verdict(rows(early, (0,) * 6, early, pieces=late))
    assert alone.startswith("CANNOT") and "REPLICATES" in alone and "before the spelling" in alone
    assert "without the answer part" in module.verdict(rows(early, late, late))
    assert "may be a push on the answer" in module.verdict(rows(early, late, (0,) * 6))
    assert module.verdict(rows(early, late, early, n=11)).startswith("CANNOT")
    assert module.verdict(rows(early, late, early, twin=8.0)).startswith("CANNOT")
    assert np.allclose(module.depth(np.array([[0, 0, 0, 2, 2, -5]])), 30.5)
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        module.summary(rows(early, late, early)[:-1], 21)
        assert "mean G" not in printed.getvalue()
        module.summary(rows(early, late, early), 21)
    assert "RULE: REPLICATES" in printed.getvalue(), printed.getvalue()
    print("ok    middle before answer: runs, exact trade, depth, the rule")


def check_trim_control():
    """With a wider made-up lens: in the small one the answers' directions fill the whole space."""
    global WIDTH
    old_width, old_root, WIDTH = WIDTH, report_tests.ROOT, 160
    try:
        pick = np.random.default_rng(12)
        lens = FakeLens()
        lens.matrices = pick.normal(size=(40, WIDTH, WIDTH * STREAMS)).astype(np.float32)
        words = pick.normal(size=(VOCAB, WIDTH))
        lens.unembed = (words / np.linalg.norm(words, axis=1, keepdims=True)).astype(np.float32)
        lens.eps, lens.mixer = 1e-6, {"norm": np.ones((STREAMS, WIDTH)), "down": pick.normal(size=(5, STREAMS * WIDTH)) * 0.1,
                                      "up": pick.normal(size=(STREAMS * WIDTH, 5)) * 0.1}
        questions = prefix_test.load_questions()

        class Model(SwapModel):
            def run(self, prompt, *more, **named):
                if isinstance(prompt, str):
                    return super().run(prompt, *more, **named)
                return Namespace(residuals={l: np.random.default_rng(l).normal(size=(len(prompt), WIDTH * STREAMS))
                                            .astype(np.float32) for l in range(40)})     # a WikiText prompt

        model = Model(lens, questions, 1.0)
        letters = "abcdefghij"
        for i in range(300):                    # words to choose from: " qaaaa", " qaaab", ...
            model.tokenize(" q" + "".join(letters[i // 10 ** k % 10] for k in (2, 1, 0)) + "x")

        # --- Closest words: the same as working out every direction, and none that looks like our own ---
        question = questions[1]
        src = model.tokenize(" " + question["intermediate"])[0]
        found = trim_control.closest_words(model, lens, [src])[src]
        assert all(trim_control.WORD.fullmatch(model.piece(i)) for i, _ in found)
        assert found[0][0] == src and abs(found[0][1] - 1) < 1e-4
        for i, cosine in found[1:20]:
            assert abs(lens.concept(24, i) @ lens.concept(24, src) - cosine) < 1e-4
        assert [c for _, c in found] == sorted((c for _, c in found), reverse=True)
        same = trim_control.shares_start
        assert same(" Italian", {"italy"}) and same(" cats", {"cat"}) and not same(" Italian", {"france"})

        # --- Removing a related part: same length as A, the answer part whole ---
        answers, related = [1, 2, 3], [list(range(100, 160)), list(range(200, 260))]
        change = {l: pick.normal(size=(5, WIDTH * STREAMS)).astype(np.float32) for l in (20, 21)}
        lengths = {20: 5.0, 21: 1e3}            # 21: far more than there is, so all words and a longer part
        out, notes = trim_control.without_related(lens, lens, change, lengths, related, answers)
        for l in change:
            base = experiment_tools.span_of_words([lens], l, answers)
            assert np.allclose(change[l] @ base, out[l] @ base, atol=1e-3), "the answer part must stay whole"
            assert abs(np.linalg.norm(change[l] - out[l]) / lengths[l] - 1) < 1e-4
        assert notes["20"][0] == 20 and notes["20"][1] < 1 and notes["21"][0] == 60 and notes["21"][1] > 1

        # --- Start to end, beside rows made by the scan itself ---
        with tempfile.TemporaryDirectory() as folder:
            report_tests.ROOT = Path(folder)
            plan = {"15-36": swap_layer_scan.FULL, "28-35": swap_layer_scan.FULL}
            pool = swap_layer_scan.word_pools(model)["concepts"]
            scan_rows = [swap_layer_scan.ask(model, lens, q, n, plan, pool, False) for n, q in enumerate(questions) if n % 2]
            assert len(scan_rows) == 45
            for limit in (2, 17):               # stopped and continued
                args = Namespace(model="qwen4", limit=limit, n_ctx=128)
                trim_control.run_all(model, lens, args, report_tests.Trials("fake"), scan_rows)
            rows = report_tests.Trials("fake").rows
            trim_control.summary(rows, scan_rows)
        used = [r for r in rows if "ranges" in r and "clean" in r]
        assert len(used) == 17
        shared, gap = where_it_acts.compare_with_scan(used, scan_rows)
        assert shared == 17 * 5 and gap < 1e-3
        for r in used:
            for name, runs in r["ranges"].items():
                a, b = (np.array(list(runs[v]["taken out"].values())) for v in (trim_control.A, trim_control.R))
                assert np.allclose(a, b, atol=0.01) and "logit removed" in runs
                assert max(runs["real"]["taken out"].values()) == 0 and runs["real"]["swap left"] == 1
                for v in (trim_control.A, trim_control.L):      # a part at right angles: left = 1 - share squared
                    share = trim_control.length(r, name, v, "taken out") / trim_control.length(r, name, "real", "change")
                    assert abs(runs[v]["swap left"] - (1 - share ** 2)) < 1e-3
                assert runs[trim_control.R]["swap left"] <= runs[trim_control.A]["swap left"] + 1e-3    # R cuts at least as deep
            for listed in r["related words"].values():
                assert len(listed) == 60 and not any(same(w, {x.lower() for x in r["related words"]}) for w, _ in listed)
    finally:
        WIDTH, report_tests.ROOT = old_width, old_root

    # --- The rule on made-up numbers ---
    noise = np.random.default_rng(3).normal(size=(4, 20)) * 0.3
    rule = lambda real, a, r, l, n=20: trim_control.judge(*(m + x[:n] for m, x in zip((real, a, r, l), noise)))[:2]
    assert rule(6, 1, 5, 5) == ("TRIMMING IS SPECIFIC", "THROUGH LATER LAYERS")
    assert rule(6, 1, 2, 1) == (trim_control.HURTS, "DIRECT PUSH")
    assert trim_control.judge(*(np.full(20, x) for x in (6.0, 1.0, 5.0, 1.0)), True)[1].endswith("than the answer part did")
    assert rule(6, 1, 3.5, 3.5) == ("open", "open") and rule(6, 5, 5, 5) == ("open", "open")
    assert rule(6, 1, 5, 5, n=14)[0].startswith("CANNOT") and rule(-1, 1, 5, 5)[0].startswith("CANNOT")
    assert trim_control.judge(*(np.full(20, x) for x in (6.0, 1.0, 5.0)))[1].startswith("left out")
    assert abs(experiment_tools.taken_out(0.02) - 0.199) < 1e-3
    print("ok    trim control: closest words, equal lengths, answer part whole, same as the scan, the rule")


def check_two_step_normal():
    items = two_step_normal.load_items()
    # --- The data file: three different words and answers, none in the prompt, nothing Anthropic asks ---
    theirs = {(q["intermediate"].lower(), q["answer"].lower()) for q in prefix_test.load_questions()}
    assert len({i["name"] for i in items}) == len(items) == len({i["prompt"] for i in items})
    for i in items:
        words, answers = ([i[k].lower() for k in keys] for keys in (("hidden", "word 1", "word 2"), ("answer", "answer 1", "answer 2")))
        assert len(set(words)) == len(set(answers)) == 3 and (words[0], answers[0]) not in theirs
        assert not any(len(w) > 2 and w in i["prompt"].lower() for w in words + answers), i["name"]
        assert not i["prompt"].endswith(" ") and "{" not in i["prompt"]

    agrees = two_step_normal.text_agrees
    assert agrees(" Lisbon.\n", "Lisbon", True) and agrees("\n\nFour legs", "4", True) and agrees(' "Baton Rouge', "Baton Rouge", True)
    assert agrees(" Tallah", "Tallahassee", True) and not agrees(" Tallah", "Tallahassee", False)
    assert agrees(" Baton", "Baton Rouge", True) and not agrees(" 79.", "7", True) and not agrees("", "Lima", True)
    assert not agrees(" the capital Lisbon", "Lisbon", True) and not agrees(" France", "F", True)

    # --- The list: no kind above 15% ---
    rows = [{"id": f"{k}/{n}", "kind": k} for k, size in zip("abcdefghij", (30, 25, 12, 10, 10, 9, 8, 6, 4, 2)) for n in range(size)]
    chosen = two_step_normal.choose(rows)
    sizes = [sum(c.startswith(k) for c in chosen) for k in "abcdefghij"]
    assert max(sizes) <= 0.15 * len(chosen) and sizes[5:] == [9, 8, 6, 4, 2] and chosen == two_step_normal.choose(rows)
    more = sum(min(size, max(sizes) + 1) for size in (30, 25, 12, 10, 10, 9, 8, 6, 4, 2))
    assert max(sizes) + 1 > 0.15 * more, "one more per kind would be too much"

    # --- Start to end: stopped, continued, and the list only at the end ---
    class Model(FakeModel):
        def piece(self, token):
            return {i: w for w, i in self.words.items()}[token]

        def run(self, prompt, new_words):
            self.runs += 1
            item = next(i for i in items if i["prompt"] in prompt)
            answer = "wrong" if item["hidden"] == "gold" else item["answer"]
            top = " " if answer[0].isdigit() and not prompt.endswith(" ") else answer if prompt.endswith(" ") else " " + answer
            first = np.zeros(VOCAB, np.float32)
            first[self.tokenize(top)[0]] = 20
            return Namespace(first_logits=first, text=f" {answer}. So", new_tokens=[0] * 4)

    old_root = report_tests.ROOT
    with tempfile.TemporaryDirectory() as folder:
        report_tests.ROOT, model = Path(folder), Model()
        try:
            for limit in (30, None, None):
                two_step_normal.run_all(model, Namespace(model="qwen4", limit=limit, n_ctx=128), report_tests.Trials("fake"))
                rows = report_tests.Trials("fake").rows
                assert ("(counted)" in {r["id"] for r in rows}) == (limit is None)
                before, model.runs = model.runs, 0
            assert before == 0, "a finished run must not ask again"
            two_step_normal.summary(rows)
        finally:
            report_tests.ROOT = old_root
    assert all(r["usable"] == (r["hidden"] != "gold") for r in rows if "usable" in r)
    print("ok    two step questions: the file, the text, the list, saving")


def check_two_step_swaps():
    global WIDTH
    old_width, old_root, WIDTH = WIDTH, report_tests.ROOT, 160          # wide, so that answers and words differ
    items = two_step_normal.load_items()[::12]
    by_name = {i["name"]: i for i in items}

    class Model(ThinkingModel):
        """Holds the hidden word at layer 20. Each answer is as likely as its word is strong there."""
        def run(self, prompt, new_words=0, edits=None, edit_new_tokens=True):
            assert not (edits and edit_new_tokens)
            self.runs += 1
            tokens, item = self.tokenize(prompt), next(i for i in items if i["prompt"] in prompt)
            states = {l: np.random.default_rng(l).normal(size=(len(tokens), WIDTH * STREAMS)).astype(np.float32) for l in range(40)}
            vector = lambda key: self.lens.unembed[self.tokenize(" " + item[key])[0]]
            states[20][-1] = np.linalg.pinv(self.lens.J(20)) @ (10 * vector("hidden"))
            clean = {l: h.copy() for l, h in states.items()}
            for layer, edit in (edits or {}).items():
                assert 15 <= layer <= 36
                states[layer] = edit(states[layer], list(range(len(tokens))))
                assert (states[layer][0] == clean[layer][0]).all(), "the first word must never be edited"
            reading, scores = self.lens.J(20) @ states[20][-1], np.zeros(VOCAB, np.float32)
            for word, answer in (("hidden", "answer"), ("word 1", "answer 1"), ("word 2", "answer 2")):
                for start in answer_starts(self, item[answer]):
                    scores[start] = reading @ vector(word)
            return Namespace(prompt_tokens=tokens, residuals=clean, first_logits=scores, new_tokens=[0, 0],
                             text=" " + max((item[a] for a in ("answer", "answer 1", "answer 2")),
                                            key=lambda a: scores[answer_starts(self, a)[0]]))

    try:
        pick, lens = np.random.default_rng(12), FakeLens()
        lens.matrices = pick.normal(size=(40, WIDTH, WIDTH * STREAMS)).astype(np.float32)
        words = pick.normal(size=(VOCAB, WIDTH))
        lens.unembed = (words / np.linalg.norm(words, axis=1, keepdims=True)).astype(np.float32)
        model = Model(lens, {})
        normal = [{"id": n, "prompt": i["prompt"], "log p answer": round(log_probability(
            model.run(i["prompt"]).first_logits, answer_starts(model, i["answer"])), 4)} for n, i in by_name.items()]
        names = list(by_name)
        normal.append({"id": "(counted)", "names": names[:20]})
        with tempfile.TemporaryDirectory() as folder:
            report_tests.ROOT, old_load = Path(folder), two_step_swaps.load_items
            two_step_swaps.load_items = lambda: items
            try:
                args = Namespace(model="qwen4", limit=3, n_ctx=128)
                two_step_swaps.run_all(model, lens, args, report_tests.Trials("try"), normal)
                tried = [r for r in report_tests.Trials("try").rows if "versions" in r]
                two_step_swaps.summary(report_tests.Trials("try").rows, normal, None, True)
                args.limit, model.runs = None, 0
                two_step_swaps.run_all(model, lens, args, report_tests.Trials("full"), normal)
                assert model.runs == 9 * 20
                rows = report_tests.Trials("full").rows
                print("--- half done:")
                two_step_swaps.summary(rows[:11], normal, None, False)
                print("--- all done:")
                two_step_swaps.summary(rows, normal, None, False)
            finally:
                two_step_swaps.load_items = old_load
        used = [r for r in rows if "versions" in r]
        assert [r["id"] for r in used] == names[:20] and not {r["id"] for r in tried} & set(names[:20])
        assert (two_step_swaps.d_measure(used, two_step_swaps.SWAPS) > 1).all(), "every swap goes to its own answer"
        size = lambda r, v: np.array(list(r["versions"][v]["change"].values()))
        for r in used:
            assert np.allclose(size(r, "swap 1"), size(r, "swap 1, twin"), atol=0.01)
            assert np.allclose(size(r, "swap 1, trimmed"), size(r, "swap 1, trimmed, twin"), atol=0.01)
            assert all((size(r, f"{v}, trimmed") <= size(r, v) + 1e-3).all() for v in ("swap 1", "swap 2", "unrelated"))
            own = {w.lower() for text in [*r["swap words"], *r["answers"], r["hidden"]] for w in text.split()}
            assert r["unrelated word"].lower() not in own and list(r["versions"]) and set(r["versions"]) == set(two_step_swaps.VERSIONS)
            assert r["versions"]["swap 1"]["on top"] == "1" and r["clean"]["on top"] == "old"
            assert r["versions"]["swap 1"]["gives"] == "1" and r["clean"]["gives"] == "old"
        run = lambda text: Namespace(first_logits=np.eye(VOCAB, dtype=np.float32)[model.tokenize("3")[0]], text=text, new_tokens=[0] * 6)
        starts, texts = {"old": [0], "1": model.tokenize("3")[:1], "2": [1]}, {"old": "81", "1": "33", "2": "49"}
        gives = lambda text: two_step_swaps.measured(model, run(text), starts, texts)["gives"]
        assert gives("33. So") == "1" and gives("39. So") is None, "all digits must be right"
    finally:
        WIDTH, report_tests.ROOT = old_width, old_root

    # --- D by hand: the old answer and damage that both swaps do do not count ---
    def made(n=120, whole=2, trimmed=2, low_whole=None, bad_kinds=0, words=60, n_low=60, noise=0.5, n_very=40, very_whole=None):
        rows, luck = [], np.random.default_rng(5)
        for i in range(n):
            is_low, is_very = i < n_low, i < min(n_low, n_very)
            push = (very_whole if is_very and very_whole is not None else whole if low_whole is None or not is_low else low_whole) * (-0.2 if i % 10 < bad_kinds else 1)
            def run(lead):
                damage = luck.normal() * 3
                return {"log p": {"old": -9.0, "1": damage + lead + noise * luck.normal(), "2": damage}}
            rows.append({"kind": f"k{i % 10}", "hidden": f"w{i % words}", "overlap": 0.01 if is_very else 0.1 if is_low else 0.5, "versions": {
                "swap 1": run(push), "swap 2": run(-push), "swap 1, trimmed": run(trimmed), "swap 2, trimmed": run(-trimmed)}})
        return rows
    assert abs(two_step_swaps.d_measure(made(noise=0), two_step_swaps.SWAPS) - 2).max() < 1e-9
    def rule(hurts=False, **numbers):
        found = two_step_swaps.apply_rule(made(**numbers), hurts)
        return found["right word"], found["through the word"]
    assert rule()[0].startswith("RIGHT WORD ACTS") and rule()[1].startswith("THROUGH THE WORD: ") and "mostly" in rule()[1]
    assert rule(trimmed=0)[1].startswith("PARTLY SHOWN: only road b") and "a small part" in rule(trimmed=0)[1]
    assert "road a cannot be judged" not in rule(trimmed=0)[1]
    assert rule(hurts=True, trimmed=0)[1].startswith("THROUGH THE WORD: the model goes on from the swapped word (by road b alone")
    # LOW alone is not enough: the VERY LOW questions must show it too
    assert rule(very_whole=0, low_whole=6)[1].startswith("PARTLY SHOWN: road b passes and road a, but for road b a small overlap")
    assert "too few VERY LOW" in rule(n_very=20)[1] and rule(n_very=20)[1].startswith("PARTLY SHOWN")
    assert rule(hurts=True, trimmed=0, very_whole=0, low_whole=6)[1].startswith("PARTLY SHOWN: road b passes, but")
    assert "only road b" in rule(trimmed=0, n_very=20)[1] and "too few VERY LOW" in rule(trimmed=0, n_very=20)[1]
    assert "only road a" in rule(low_whole=0, very_whole=0)[1] and "road b failed" in rule(low_whole=0, very_whole=0)[1]
    assert "road b cannot be judged" in rule(low_whole=0, very_whole=0, n_low=30)[1]
    assert "NOT SHOWN" in rule(low_whole=0, trimmed=0)[1] and rule(low_whole=0, trimmed=0, whole=5)[0].startswith("RIGHT")
    assert rule(bad_kinds=2)[0].startswith("RIGHT") and rule(bad_kinds=3)[0].startswith("NOT SHOWN")
    assert rule(whole=0)[0].endswith("any effect is small") and rule(whole=0)[1].startswith("no claim")
    assert rule(whole=0, n=70)[0].startswith("CANNOT") and rule(whole=0, words=30)[0].startswith("CANNOT")
    # one hidden word with many questions counts as one
    low, high = two_step_swaps.grouped_interval(np.repeat([0.0, 1.0], 50), np.repeat(["a", "b"], 50))
    assert low == 0 and high == 1
    print("ok    two step swaps: 9 runs, own answers, lengths, nothing shown before the end, the rule")


def check_asked_or_not():
    global WIDTH
    old_width, old_root, WIDTH = WIDTH, report_tests.ROOT, 160          # wide, so that answers and words differ
    counted = {i["name"] for i in two_step_normal.load_items()}

    class Model(ThinkingModel):
        """Holds the hidden word at layer 20. The asked fact follows it fully, the other fact by `share`."""
        share, inside, broken = 0.0, 0.0, None
        def run(self, prompt, new_words=0, edits=None, edit_new_tokens=True):
            assert not (edits and edit_new_tokens)
            self.runs += 1
            self.edited_runs += bool(edits)
            tokens = self.tokenize(prompt)
            item, name = next((q, n) for q in self.questions for n, text in q["prompts"].items() if text == prompt.rstrip())
            states = {l: np.random.default_rng(l).normal(size=(len(tokens), WIDTH * STREAMS)).astype(np.float32) for l in range(40)}
            vector = lambda word: self.lens.unembed[self.tokenize(" " + word)[0]]
            states[20][-1] = np.linalg.pinv(self.lens.J(20)) @ (10 * vector(item["words"][0]))
            clean = {l: h.copy() for l, h in states.items()}
            for layer, edit in (edits or {}).items():
                assert 15 <= layer <= 36
                states[layer] = edit(states[layer], list(range(len(tokens))))
                assert (states[layer][0] == clean[layer][0]).all(), "the first word must never be edited"
            held = self.lens.J(20) @ states[20][-1]
            asked, scores = {"ASKED": "b", "OTHER": "a", "NEUTRAL": None}[name], np.zeros(VOCAB, np.float32)
            for fact, answers in item["answers"].items():
                for word, answer in zip(item["words"], answers):
                    strength = held @ vector(word) * (1 if fact == asked else self.share)
                    for start in answer_starts(self, answer):
                        scores[start] = strength
                    # after the edit the lens can read the other fact too, whatever is said
                    for layer in (37, 38):
                        clean[layer][-1] += self.inside * held @ vector(word) * self.lens.concept(layer, answer_starts(self, answer)[0])
            best = max((a for answers in item["answers"].values() for a in answers), key=lambda a: scores[answer_starts(self, a)[0]])
            return Namespace(prompt_tokens=tokens, residuals=clean, first_logits=scores, new_tokens=[0, 0],
                             text=" nothing" if item["name"] == self.broken else f" {best}")

    try:
        pick, lens = np.random.default_rng(12), FakeLens()
        lens.matrices = pick.normal(size=(40, WIDTH, WIDTH * STREAMS)).astype(np.float32)
        words = pick.normal(size=(VOCAB, WIDTH))
        lens.unembed = (words / np.linalg.norm(words, axis=1, keepdims=True)).astype(np.float32)
        model = Model(lens, {})
        model.edited_runs = 0
        questions, spare = asked_or_not.build(model, two_step_normal.load_items(), counted)
        assert (questions, spare) == asked_or_not.build(model, two_step_normal.load_items(), counted), "always the same list"
        assert not {q["name"] for q in questions} & {q["name"] for q in spare} and len(questions) >= 40
        for q in questions:
            groups = [set(answer_starts(model, a)) for answers in q["answers"].values() for a in answers]
            assert len(set.union(*groups)) == sum(map(len, groups)) and len(set(q["words"])) == 3, "answers start alike"
            for side in "ab":
                assert q["answers"][side] == [asked_or_not.KINDS[q[side]]["facts"][w] for w in q["words"]]
        # a short list with every kind, for the runs
        short = [q for kind in asked_or_not.PLAN for q in [q for q in questions if q["b"] == kind][:2]]
        model.questions, model.broken = questions + spare, short[3]["name"]
        normal_rows = [{"id": "(counted)", "names": list(counted)}]
        with tempfile.TemporaryDirectory() as folder:
            report_tests.ROOT, old_build, old_limits = Path(folder), asked_or_not.build, (asked_or_not.FEWEST, asked_or_not.FEWEST_WORDS)
            asked_or_not.build = lambda *_: (short, spare)
            try:
                args = Namespace(model="qwen4", limit=None, n_ctx=128)
                asked_or_not.run_all(model, lens, args, report_tests.Trials("few"), normal_rows)
                assert model.edited_runs == 0, "too few questions: no edited run"
                asked_or_not.FEWEST, asked_or_not.FEWEST_WORDS = 5, 5
                results = {}
                for tag, model.share, model.inside in (("only", 0.0, 0.0), ("held", 0.0, 1.0), ("all", 0.9, 0.0)):
                    model.runs = 0
                    asked_or_not.run_all(model, lens, args, report_tests.Trials(tag), normal_rows)
                    assert model.runs == 2 * len(short) + 15 * (len(short) - 1)
                    results[tag] = report_tests.Trials(tag).rows
                asked_or_not.run_all(None, lens, args, report_tests.Trials("all"), normal_rows)         # all done
                print("--- half done:")
                asked_or_not.summary(results["only"][:16], False)
                print("--- all done:")
                asked_or_not.summary(results["all"], False)
                args.limit = 1
                asked_or_not.run_all(model, lens, args, report_tests.Trials("try"), normal_rows)
                asked_or_not.summary(report_tests.Trials("try").rows, True)
            finally:
                asked_or_not.build, (asked_or_not.FEWEST, asked_or_not.FEWEST_WORDS) = old_build, old_limits
        d = {tag: {(p, f, v): asked_or_not.d_measure([r for r in rows if "taken out" in r], p, f, v)
                   for p in asked_or_not.PROMPTS for f in "ab" for v in ("whole", "trimmed")} for tag, rows in results.items()}
        for tag, table in d.items():
            assert (table["ASKED", "b", "trimmed"] > 1).all() and (table["OTHER", "a", "trimmed"] > 1).all()
            other = table["OTHER", "b", "trimmed"]
            assert (other > 1).all() if tag == "all" else np.abs(other).max() < 1e-3
        used = [r for r in results["held"] if "taken out" in r]
        assert model.broken not in {r["id"] for r in used} and len(used) == len(short) - 1
        assert asked_or_not.inside_measure(used, "OTHER", "trimmed")[0].min() > 0.5
        assert abs(asked_or_not.inside_measure(used, "OTHER", "trimmed")[1]).max() < 0.05
        for r in used:
            assert len(r["taken out"]) >= 6 and all(len(p) == 7 for p in r["prompts"].values())   # 5 runs each
    finally:
        WIDTH, report_tests.ROOT = old_width, old_root

    # --- The rule with made-up numbers ---
    def rule(n=45, words=25, asked=3, other=0, a=3, neutral=0, last=0, rest=0, low_other=None, one_kind=False):
        luck, kinds = np.random.default_rng(3), np.array(list(asked_or_not.PLAN))[np.arange(n) % 5]
        like = np.where(np.arange(n) % 2, 0.1, 0.5)
        noisy = lambda mean: mean + 0.5 * luck.normal(size=n)
        d = {"ASKED": noisy(asked), "OTHER": noisy(other), "NEUTRAL": noisy(neutral), "a in OTHER": noisy(a),
             "inside, last word": noisy(last), "inside, other words": noisy(rest)}
        if low_other is not None:
            d["OTHER"] = np.where(like < 0.2, noisy(low_other), d["OTHER"])
        if one_kind:
            d["OTHER"] = np.where(kinds == "first letter", noisy(8 * other), noisy(-0.2))
        return asked_or_not.apply_rule(d, [f"w{i % words}" for i in range(n)], kinds, like)[0]
    assert rule() == "ONLY THE ASKED FACT REACHES THE OUTPUT; inside, the lens does not see the other fact"
    assert "a little comes along" in rule(other=0.6) and "without a question" in rule(neutral=2)
    assert "comes along inside (last word) and is held back" in rule(last=1) and "(other words)" in rule(rest=1)
    assert rule(other=2.6) == "OTHER FACTS COME ALONG" and rule(other=1.2).startswith("BOTH") and ";" not in rule(other=1.2)
    assert rule(other=3, low_other=0, asked=2).endswith("could be likeness to the asked answer")
    assert "carried by a few kinds" in rule(n=60, words=60, other=1, one_kind=True)
    assert rule(asked=0).endswith("in ASKED") and rule(a=0).endswith("in OTHER")
    assert "too few" in rule(n=29) and "too few" in rule(words=19)

    # --- The trimmed and the whole swaps together ---
    only, both = (asked_or_not.ONLY + "; note", 0.1, (0.0, 0.2)), ("BOTH: x", 0.4, (0.3, 0.6))
    join = asked_or_not.join_verdicts
    assert join(only, (asked_or_not.ONLY, 0.2, (0.1, 0.3))) == only[0]
    limited = join(only, both)
    assert limited.startswith("beyond the average push") and asked_or_not.ONLY not in limited and "; note; " in limited
    assert "nobody asked for; whole swap: BOTH: x [share 40%, 30% to 60%]" in limited
    unclear = join(only, ("CANNOT BE JUDGED: x", None, None))
    assert unclear.startswith("beyond the average push") and "nobody asked" not in unclear and unclear.endswith("JUDGED: x")
    assert join(both, only).startswith("BOTH: x; of the whole swap only: ONLY")
    row = {"prompts": {"ASKED": {f"swap {n}, {v}": {"change": {"15": 3 * k, "16": 4 * k}}
                                 for n in (1, 2) for v, k in (("whole", 1), ("trimmed", 0.8))}}}
    assert abs(asked_or_not.part_taken_out(row) - 0.6) < 1e-9
    print("ok    asked or not: questions, normal runs first, 15 runs, D of both facts, inside, the rule")


def check_logit_large_set():
    global WIDTH
    old_width, old_root, WIDTH = WIDTH, report_tests.ROOT, 160          # wide, so that answers and words differ
    items = two_step_normal.load_items()[::12]

    class Model(ThinkingModel):
        """Holds the hidden word at layer 20, along its J direction. Each answer follows its word there."""
        drift = 0.0
        def run(self, prompt, new_words=0, edits=None, edit_new_tokens=True):
            assert not (edits and edit_new_tokens)
            self.runs += 1
            tokens, item = self.tokenize(prompt), next(i for i in items if i["prompt"] in prompt)
            states = {l: np.random.default_rng(l).normal(size=(len(tokens), WIDTH * STREAMS)).astype(np.float32) for l in range(40)}
            vector = lambda key: self.lens.unembed[self.tokenize(" " + item[key])[0]]
            states[20][-1] = np.linalg.pinv(self.lens.J(20)) @ (10 * vector("hidden"))
            clean = {l: h.copy() for l, h in states.items()}
            for layer, edit in (edits or {}).items():
                assert 15 <= layer <= 36
                states[layer] = edit(states[layer], list(range(len(tokens))))
                assert (states[layer][0] == clean[layer][0]).all(), "the first word must never be edited"
            reading, scores = self.lens.J(20) @ states[20][-1], np.zeros(VOCAB, np.float32)
            for word, answer in (("hidden", "answer"), ("word 1", "answer 1"), ("word 2", "answer 2")):
                for start in answer_starts(self, item[answer]):
                    scores[start] = reading @ vector(word)
            scores[answer_starts(self, item["answer"])] += self.drift
            return Namespace(prompt_tokens=tokens, residuals=clean, first_logits=scores, new_tokens=[0, 0], text=" hm")

    try:
        pick, lens = np.random.default_rng(12), FakeLens()
        lens.matrices = pick.normal(size=(40, WIDTH, WIDTH * STREAMS)).astype(np.float32)
        words = pick.normal(size=(VOCAB, WIDTH))
        lens.unembed = (words / np.linalg.norm(words, axis=1, keepdims=True)).astype(np.float32)
        lens.eps, lens.mixer = 1e-6, {"norm": np.ones((STREAMS, WIDTH)), "down": pick.normal(size=(5, STREAMS * WIDTH)) * 0.1,
                                      "up": pick.normal(size=(STREAMS * WIDTH, 5)) * 0.1}
        states = {l: pick.normal(size=(6, WIDTH * STREAMS)).astype(np.float32) for l in range(15, 37)}
        # the fast way to the logit directions must give the same as the plain one
        lens.mixer["norm"] = pick.uniform(0.5, 2, (STREAMS, WIDTH))
        some = list(range(5, 45))
        assert np.allclose(logit_large_set.many_logit_directions(lens, states[15], some),
                           experiment_tools.logit_directions(lens, states[15], some), atol=1e-5)
        model = Model(lens, {})
        normal = [{"id": i["name"], "prompt": i["prompt"]} for i in items] + [{"id": "(counted)", "names": [i["name"] for i in items]}]
        with tempfile.TemporaryDirectory() as folder:
            report_tests.ROOT, old_load, old_most = Path(folder), two_step_swaps.load_items, logit_large_set.MOST_PER_KIND
            two_step_swaps.load_items, logit_large_set.MOST_PER_KIND = lambda: items, 1
            try:
                args = Namespace(model="qwen4", limit=None, n_ctx=128)
                two_step_swaps.run_all(model, lens, args, report_tests.Trials("j"), normal)
                j_rows = report_tests.Trials("j").rows
                model.runs = 0
                logit_large_set.run_all(model, lens, args, report_tests.Trials("logit"), j_rows, states)
                rows = report_tests.Trials("logit").rows
                n = len(rows) - 2
                assert model.runs == 5 * n and n == len({i["kind"] for i in items})
                logit_large_set.run_all(None, lens, args, report_tests.Trials("logit"), j_rows, states)      # all done
                print("--- half done:")
                logit_large_set.summary(rows[:6], j_rows, False)
                print("--- all done:")
                logit_large_set.summary(rows, j_rows, False)
                # the quick try: other questions, and J once more, equal to the saved runs
                args.limit = 2
                logit_large_set.run_all(model, lens, args, report_tests.Trials("try"), j_rows, states)
                tried = report_tests.Trials("try").rows
                logit_large_set.summary(tried, j_rows, True)
                assert not {r["id"] for r in tried if "versions" in r} & {r["id"] for r in rows if "versions" in r}
                assert all(r["gap to the saved J swaps"] < 1e-3 for r in tried if "versions" in r)
                # a model that gives other numbers today must stop the test, and save nothing
                model.drift = 0.5
                try:
                    logit_large_set.run_all(model, lens, args, report_tests.Trials("other"), j_rows, states)
                    raise AssertionError("must stop")
                except SystemExit as stop:
                    assert "J must be run again" in str(stop)
                assert not any("versions" in r for r in report_tests.Trials("other").rows)
            finally:
                two_step_swaps.load_items, logit_large_set.MOST_PER_KIND = old_load, old_most
        saved = {r["id"]: r for r in j_rows}
        for r in (r for r in rows if "versions" in r):
            for number in "12":
                j = saved[r["id"]]["versions"][f"swap {number}"]["change"]
                equal = r["versions"][f"logit {number}, equal length"]["change"]
                assert list(j) == list(equal) and all(abs(j[l] - equal[l]) < 0.01 for l in j)
    finally:
        WIDTH, report_tests.ROOT = old_width, old_root

    # --- The rule with made-up numbers: D of J is 5 ---
    def rule(as_is, equal, n=120, n_low=60, low_equal=None, bad_kinds=0, noise=1.0):
        luck, i = np.random.default_rng(4), np.arange(n)
        spread = lambda mean: mean + noise * luck.normal(size=n)
        low, same = i < n_low, spread(equal)
        if low_equal is not None:
            same = np.where(low, spread(low_equal), same)
        same = np.where(i % 20 < bad_kinds, 5.4, same)
        return logit_large_set.apply_rule(np.full(n, 5.0), spread(as_is), same, [f"w{k % 100}" for k in i],
                                          [f"k{k % 20}" for k in i], low)[0]
    assert rule(2, 3) == "J MORE CAUSAL IN SWAPS; not only a push on the answer"
    assert rule(8, 7) == "LOGIT MORE CAUSAL; not only a push on the answer"
    assert rule(2, 3, low_equal=5).endswith("it may be only a push on the answer")
    assert rule(2, 3, low_equal=5, n_low=30).endswith("cannot be judged")
    assert rule(2, 5) == "PARTLY: J more causal, but only as they are" and "at equal length; not only" in rule(5, 3)
    assert rule(2, 8) == "DEPENDS ON LENGTH: J wins as they are, LOGIT at equal length"
    assert rule(5, 5) == "NO DIFFERENCE SHOWN: about equal" and rule(5, 5, noise=9) == "NO DIFFERENCE SHOWN"
    assert "few kinds" not in rule(2, 3, bad_kinds=5) and "carried by a few kinds" in rule(2, 3, bad_kinds=6)
    print("ok    logit on the large set: the list, 5 runs, equal lengths, J as saved, stopping, the rule")


def check_list_second_run():
    x = list_second_run
    # --- Shares: places that do not count, guessed words and the word itself are left out ---
    saved = {"layers": np.array([20, 33]), "J_lens": np.full((2, 88, 80), 100), "output": np.full((88, 80), 100),
             "output_top_is_comma": np.arange(88) % 2 == 0}
    saved["J_lens"][1, 20, [20, 21, 22, 60]] = 25                      # place 20, layer 33: four words shown
    saved["output"][20, 22] = 25                                       # one of them is the model's guess
    share = lambda layers, places, words=x.not_read: x.share_at_words(saved, layers, places, words)
    assert share((15, 36), [20]) == 2 / (19 + 40 - 1) and share((15, 29), [20]) == 0
    assert share((15, 36), [20, 21]) == share((15, 36), [20]) and share((15, 36), [21]) is None
    assert share((15, 36), [20], lambda c: [20]) is None, "the word at the place itself never counts"
    assert list(x.read_before(5)) == [0, 1, 2] and list(x.old_family(24)) == [*range(20), *range(40, 60)]
    scores = np.array([[5.0, 1, 3, 4]])
    assert x.output_ranks(scores, [0, 1, 3]).tolist() == [[1, 4, 2]]

    # --- The rules ---
    assert x.more_than_next([0.3] * 5 + [0.05], [0.05] * 6) == "MORE THAN THE NEXT WORD"
    assert x.more_than_next([0.3] * 4 + [0.05] * 2, [0.05] * 6).startswith("may be only")
    assert x.more_than_next([0.3] * 6, [0.12] * 6).startswith("may be only") and "CANNOT" in x.more_than_next([None], [0.1])
    assert x.category_changes([0.4] * 4, [0.1] * 3 + [0.3]) == "CATEGORY CHANGES"
    assert x.category_changes([0.4] * 4, [0.1] * 2 + [0.3] * 2).startswith("not shown")
    assert x.category_changes([0.05] * 4, [0] * 4).startswith("NOT JUDGED")
    assert x.category_changes([0.4, None, None, 0.4], [0.1] * 4).startswith("CANNOT")
    assert x.tells_read([0.02] * 6).startswith("the lens does not") and x.tells_read([0.1] * 5 + [0]) == "the lens tells read from unread"
    assert x.tells_read([0.2] * 4 + [0] * 2) == "unclear" and x.tells_read([-0.2] * 6) == "unclear"

    # --- Start to end: a model that holds the whole family at every word, but expects a comma ---
    lens = FakeLens()
    lens.unembed = (lens.unembed / np.linalg.norm(lens.unembed.astype(float), axis=1, keepdims=True)).astype(np.float32)

    class Model(FakeModel):
        """The lens finds the word after next at layer 20. The output is a comma after a word."""
        piece = ThinkingModel.piece

        def run_with_outputs(self, tokens):
            run = self.run(tokens)
            comma = self.tokenize(",")[0]
            scores = np.random.default_rng(1).normal(size=(len(tokens), VOCAB)).astype(np.float32) * 0.1
            for place in range(2, len(tokens) - 4):
                following = tokens[place + 1]
                scores[place, following] = 9
                if following == comma:
                    run.residuals[20][place] = np.linalg.pinv(lens.J(20)) @ (50 * lens.unembed[tokens[place + 4]])
            return run, scores

    old_root = report_tests.ROOT
    with tempfile.TemporaryDirectory() as folder:
        report_tests.ROOT = Path(folder)
        try:
            model, args = Model(), Namespace(model="qwen4", smoke=False, n_ctx=128)
            first = list_capacity.make_lists(list_capacity.word_pools(model))
            new, smoke = x.build(model), x.build(model, "smoke/")
            assert [i["id"] for i in new] == [i["id"] for i in first] and len(new) == 16
            assert not any(a["words"] == b["words"] for a in new for b in [*first, *smoke])
            x.run_all(model, lens, args, report_tests.Trials("fake"))
            x.run_all(model, lens, args, report_tests.Trials("fake"))
            rows, files = report_tests.Trials("fake").rows, Path(folder) / "results/report_tests/fake"
            assert model.runs == 16 and all(r["places that count"] == 1 for r in rows if "words" in r)
            print("--- half done:")
            x.summary(rows[:9], files, [])
            print("--- all done:")
            x.summary(rows, files, [])
            one = x.load(rows[2], files)
            assert one["J_lens"].shape == (24, 88, 80) and one["output"].shape == (88, 80)
            for c in range(3, 37):          # layer 20 is the sixth saved layer; the list word two places on
                assert one["J_lens"][5, c, c + 2] == 1
                assert one["output"][40 + c, c + 1] == 1, "at a comma the next word is expected"
        finally:
            report_tests.ROOT = old_root
    print("ok    second list run: places, outputs, shares, saving, the four rules")


def check_protein_lens():
    """Reading a protein from its letters, with a made-up model that holds the right word."""
    lens = FakeLens()
    lens.unembed = (lens.unembed / np.linalg.norm(lens.unembed.astype(float), axis=1, keepdims=True)).astype(np.float16)
    sequences = protein_lens.load_proteins()
    assert len(sequences) == 9 and len(sequences[protein_lens.GFP]) == 238
    assert max(map(len, sequences.values())) == protein_lens.MOST_LETTERS

    # --- The words: all single tokens, none shared, and no sequence spells one ---
    all_words = [w for _, words in protein_lens.PROTEINS.values() for w in words]
    assert len(set(all_words)) == len(all_words), "a word is used by two proteins"
    for accession, letters in sequences.items():
        assert not protein_lens.gives_it_away(letters, protein_lens.PROTEINS[accession][1])
    assert protein_lens.gives_it_away("MSKGFPA", ("GFP", "ab")) == ["GFP"]

    # --- Shuffles: the same letters, always the same draw, and not the real order ---
    letters = sequences[protein_lens.GFP]
    first = protein_lens.shuffled(letters, 0)
    assert sorted(first) == sorted(letters) and first != letters
    assert first == protein_lens.shuffled(letters, 0) and first != protein_lens.shuffled(letters, 1)

    class ProteinModel:
        """Knows every word as one token. At the planted layers it says the sequence's own first word."""
        plant, says_name = True, True

        def __init__(self):
            self.words = {w: 11 + n for n, w in enumerate(all_words)}
            self.by_id = {i: " " + w for w, i in self.words.items()}
            self.pieces, self.runs = {}, 0

        def tokenize(self, text):
            """Words are one token; any other text is cut into pieces of two letters, so piece() rebuilds it."""
            if text.startswith(" ") and text[1:] in self.words:
                return [self.words[text[1:]]]
            ids = []
            for start in range(0, max(2, len(text)), 2):
                part = text[start:start + 2]
                self.pieces.setdefault(part, 1000 + len(self.pieces))
                self.by_id[self.pieces[part]] = part
                ids.append(self.pieces[part])
            return ids

        def piece(self, token):
            return self.by_id.get(int(token), f"<{token}>")

        def run(self, prompt, max_new_tokens=0, edits=None, edit_new_tokens=True):
            assert edits is None, "this test must not edit anything"
            self.runs += 1
            tokens = self.tokenize(prompt)
            states = {l: rng.normal(size=(len(tokens), WIDTH * STREAMS)).astype(np.float32) for l in range(40)}
            states[39] = states[39][-1:]      # llama.cpp keeps only the final token in the last layer
            mine = [a for a, seq in sequences.items() if seq in prompt]
            if self.plant and mine:
                word = self.words[protein_lens.PROTEINS[mine[0]][1][0]]
                for layer in protein_lens.SCORE_LAYERS:
                    states[layer][-1] = np.linalg.pinv(lens.J(layer)) @ (50 * lens.unembed[word].astype(np.float32))
            name = protein_lens.PROTEINS[mine[0]][0] if mine else "nothing"
            return Namespace(prompt_tokens=tokens, residuals=states,
                             text=f" {name}" if self.says_name else " some protein")

    # --- One walk through the words must give the same as the two plain ways ---
    rows = rng.normal(size=(6, WIDTH)).astype(np.float32)
    ids, ranks = protein_lens.top_and_ranks(lens, rows, [5, 400, 8999], top=5)
    scores = rows @ lens.unembed.astype(np.float32).T
    assert (ids == np.argsort(-scores, axis=1)[:, :5]).all()
    assert np.abs(ranks - token_ranks(lens, rows, [5, 400, 8999])).max() <= 1

    def shown(rows, is_try=False):
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            protein_lens.summary(rows, is_try)
        return text.getvalue()

    model, old_root = ProteinModel(), report_tests.ROOT
    args = Namespace(model="qwen4", limit=None, n_ctx=320)
    try:
        with tempfile.TemporaryDirectory() as folder:
            report_tests.ROOT = Path(folder)
            protein_lens.run_all(model, lens, args, report_tests.Trials("planted"))
            planted = report_tests.Trials("planted").rows
            # 9 proteins: a real run, 2 shuffles and the open question each, plus settings and the end mark
            runs = 8 * (1 + protein_lens.SHUFFLES + 1) + (1 + protein_lens.GFP_SHUFFLES + 1)
            assert len(planted) == runs + 2 and model.runs == runs
            gfp = next(r for r in planted if r["id"] == f"{protein_lens.GFP}/real")
            assert gfp["layers"] == list(range(14, 39, 2)) and len(gfp["positions"]) == 5
            assert len(gfp["read"]["J-lens"]["top words"]) == 13 * 5
            # the picture: every layer at two tokens, the letters "ft" and the last one
            # every layer but the last, which holds only its final token
            assert gfp["picture"]["layers"] == list(range(39)) and len(gfp["picture"]["positions"]) == 2
            assert len(gfp["picture"]["read"]["J-lens"]["top words"]) == 39 * 2
            assert gfp["picture"]["letters at token"] == min(gfp["picture"]["positions"])
            assert protein_lens.best_rank(gfp, protein_lens.GFP, "J-lens") == 1
            hits = protein_lens.hits_of(planted, "J-lens", list(sequences))
            # every planted word is the top word; in this small made-up vocabulary a random row can tie
            # with it, and a tie is not a hit, so 6 of 9 is enough here
            assert sum(hit for hit, _ in hits.values()) >= 6, f"the planted word was not read: {hits}"
            assert all(rank == 1 for _, rank in hits.values())
            out = shown(planted)
            assert "THE LENS READS THE FUNCTION" in out and "cannot name avGFP" not in out
            assert "avGFP READ" in out or "avGFP NOT READ" in out      # ties with a shuffle are luck here
            assert "anecdote, avGFP only" in out and "layer 38" in out and "layer 39" not in out
            # resuming changes nothing
            model.runs = 0
            protein_lens.run_all(model, lens, args, report_tests.Trials("planted"))
            assert model.runs == 0 and len(report_tests.Trials("planted").rows) == len(planted)
            # broken off: no numbers yet
            assert "Results are shown when all are done" in shown(planted[:20]) and "RULE" not in shown(planted[:20])

            # --- A model that holds nothing and cannot name avGFP ---
            model.plant, model.says_name = False, False
            protein_lens.run_all(model, lens, args, report_tests.Trials("noise"))
            out = shown(report_tests.Trials("noise").rows)
            assert "NOT SHOWN" in out and "avGFP NOT READ" in out and "cannot name avGFP" in out
            # --- A quick try: 2 proteins, no shuffles, no rule ---
            args.limit = 2
            protein_lens.run_all(model, lens, args, report_tests.Trials("try"))
            rows = report_tests.Trials("try").rows
            assert len(rows) == 2 * 2 + 2 and "RULE: none" in shown(rows, True)
    finally:
        report_tests.ROOT = old_root

    # --- Only real names count when the model is asked openly ---
    named = protein_lens.named_right
    assert named("This is GFP, green fluorescent protein.", protein_lens.GFP)
    assert not named("It is a fluorescent protein of some kind.", protein_lens.GFP)
    assert not named("A protein from the environment", "P68871") and named("beta globin", "P68871")
    assert not named("It senses light", "P08100") and named("Rhodopsin", "P08100")
    assert named("antibody light chain", "P01857") and not named("an immune protein", "P01857")

    # --- The rule in words: hits, how strong they are, and avGFP's own answer ---
    rule = protein_lens.apply_rule
    def hits(many, strong):
        """many hits, `strong` of them at rank 25 or better."""
        return {f"p{n}": (n < many, 1 if n < strong else 400) for n in range(9)}
    read, not_read = (True, 3, 40), (False, 900, 5)
    assert rule(hits(4, 4), read, True, 9, False).startswith("avGFP READ: its words reach rank 3")
    assert "THE LENS READS THE FUNCTION" in rule(hits(4, 4), read, True, 9, False)
    assert "A TRACE, too weak to read" in rule(hits(4, 3), read, True, 9, False)
    assert "NOT SHOWN: only 3 of 9" in rule(hits(3, 3), read, True, 9, False)
    assert "needs collagen or spider silk" in rule(hits(4, 4), read, True, 9, True)
    assert "needs collagen or spider silk" not in rule(hits(3, 3), read, True, 9, True)
    assert rule(hits(4, 4), not_read, False, 9, False).split(".")[0].endswith("says nothing about the lens")
    assert "says nothing" not in rule(hits(4, 4), read, False, 9, False)      # only a NOT READ gets that note
    assert "logit" not in rule(hits(4, 4), read, True, 9, False)              # no sentence comparing the lenses

    # --- The token that holds the paper's letters ---
    class Pieces:
        piece = staticmethod(lambda t: {1: "MSK", 2: "GEEL", 3: "FT", 4: "GVV"}[int(t)])
    assert protein_lens.token_of_letters(Pieces(), [1, 2, 3, 4], "ft") == 2
    assert protein_lens.token_of_letters(Pieces(), [1, 2, 4], "ft") is None
    print("ok    protein lens: words, shuffles, both lenses, the picture, saving, the rule")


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
    check_four_streams()
    check_where_it_acts()
    check_two_tasks()
    check_english_words()
    check_one_layer_swap()
    check_concept_parts()
    check_middle_step_parts()
    check_asking_loads()
    check_asking_pairs()
    check_rhyme_swap()
    check_repeat_switch()
    check_strategy_from_other()
    check_ignition()
    check_avoid_or_name()
    check_imagine_property()
    check_search_results()
    check_small_tasks()
    check_line_length()
    check_scenario_reading()
    check_name_templates()
    check_arithmetic_order()
    check_middle_before_answer()
    check_trim_control()
    check_two_step_normal()
    check_two_step_swaps()
    check_asked_or_not()
    check_logit_large_set()
    check_list_second_run()
    check_protein_lens()
    print("PASS")


if __name__ == "__main__":
    main()
