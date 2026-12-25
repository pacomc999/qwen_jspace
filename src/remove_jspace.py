"""Test 3: remove the top J-space directions. Does two-step reasoning break, or everything?

    .venv/Scripts/python src/remove_jspace.py --model qwen4

In the paper (finding 21), removing the 10 strongest J directions ruins two-step reasoning and spares plain
text. Three kinds of prompt, each used only if the model gets it right without an edit:

    two-step       40 of our own questions (data/two_step_extra.json), drawn with a fixed seed from the
                   counted list of two_step_normal.py, at most 4 per kind
    answer given   the same questions with the line "The answer is Paris." in front, so that copying is
                   enough. Only questions that are right in both versions count
    text           the first 30 tokens of held-out WikiText prompts, number 900 and up (20)

The edit, layers 15 to 36, at every prompt word but the first (the lens was not fitted there): take the
lens's 10 top words and remove their directions from h, all 10 together. Never among them: the 10 words the
model is about to say, the first token of the right answer, and every other spelling of those. We know the
next words only at the last prompt word, so the same ones are left out everywhere. Two versions, same words:
    PAPER    the directions as they are, like the paper. But we pick the words in the normal run, the
             paper picks them while editing
    KEPT     the answer's own directions are first taken out of them, so the edit never changes how strongly
             the lens reads the answer at that layer. A word with less than 0.3 of its length left is
             skipped, not replaced. This can LIFT the answer, so KEPT alone never gives a verdict
Control:
    PAPER, shuffled    replay PAPER's change with its numbers shuffled: same size, no meaning

Main score: the first written word (signs, spaces and line breaks skipped) is the right answer. It may be cut
off after 6 tokens, so a beginning of it counts, but not a single letter of a longer word. For text: the
top next word is unchanged. Second score: the answer stands anywhere in the 6 tokens the model writes. Old
score: the top next word is unchanged. Only the main score decides. Raw text and the answer's
log-probability are saved for every run.

RULE, version 4, fixed before its full run (private_notes/session_log.md, "Test 3, version 3 is a NO GO as
the main test; rule for version 4"). BREAKS TWO STEP: under PAPER two-step falls
    by 40 points or more,
    by 25 or more beyond its shuffled twin and by 25 or more beyond "answer given" (exact McNemar p < 0.025 each),
    and by 25 or more beyond text (no test, other prompts).
Then KEPT decides the reading: two-step falls at least half as much as under PAPER: finding 21 REPLICATED.
Less: PARTLY, mostly by taking away the answer's own direction. If a condition fails, finding 21 FAILED:
    not beyond "answer given"   GENERAL DAMAGE OR THE ANSWER DELETED
    not beyond text             text breaks as well
    anything else               FAILED
With fewer than 30 pairs of questions a failure reads CANNOT BE JUDGED.
EARLY STOP, also fixed before any question that counts:
    stage 1   the first 20 two-step questions, all three edits, nothing else. If at most 3 of the 20 are wrong
              under PAPER, the run stops for good: finding 21 FAILED, "two step answers fall by less than 40
              points (stopped after 20)". The limit of 30 pairs does not apply to this
    stage 2   else: the other 20 questions, "answer given" for all 40, 20 texts, and the rule above
Stopping early can only make a failure, never a success. The run prints only "stopped" or "goes on" after stage
1, and no other result before the end; --summary does the same.
Beside it, without a verdict: how often the hidden word was removed (at an inner prompt word, in at least
a quarter of the edited layers). If that is under half of the questions, a failure adds: "the lens's top 10
often did not hold the hidden word".

REPEAT WITH WORD ANSWERS, fixed after version 4 was read and before any run of the repeat:
    .venv/Scripts/python src/remove_jspace.py --model qwen4 --word-answers
In version 4 the number answers could not break: the model's top 10 next words are then the digits, and those
are never removed. So: 40 counted questions that version 4 did not try, no number as an answer, at most 4 per
kind, another seed, and 20 texts it did not try. The edits are the same. Runs: two-step PAPER and KEPT, answer
given PAPER, text PAPER. The rule above without the shuffled twin (100% in version 4) and without the early
stop. If a condition fails, finding 21 stays FAILED. The old questions are not pooled with the new ones.
It has its own results file, ending in _word_answers.

--limit N is a quick try on N questions that do NOT count: the ones outside the counted list that come closest
to right. They may be wrong without an edit, so it only shows that the edits run. Give it a --tag.
Every prompt is saved at once in results/report_tests/; run again to continue, --summary to only
print the totals.
"""

import argparse
import json
import random
import re
import sys
import time
import zlib

import numpy as np

import play
from experiment_tools import (NUMBERS, answer_starts, change_sizes, final_rows, log_probability, mcnemar,
                              plain, recorded, run_to_answer, shuffled_replay, top_words_and_kurtosis)
from gguf_session import GGUFSession
from report_tests import ROOT, Trials, one_token, rank
from two_step_normal import load_items, text_agrees

GIVEN = "answer given"
WANTED = {"two-step": 40, "text": 20}
FEWEST_PAIRS, MOST_PER_KIND, SEED = 30, 4, 0
FIRST_STAGE, MOST_WRONG = 20, 3     # stop if at most 3 of the first 20 questions are wrong under PAPER
LAYERS = (15, 36)
PAPER, TWIN, KEPT = "PAPER", "PAPER, shuffled", "KEPT"
RUNS = {"two-step": (PAPER, TWIN, KEPT), GIVEN: (PAPER, KEPT), "text": (PAPER, TWIN)}
WORD_RUNS = {"two-step": (PAPER, KEPT), GIVEN: (PAPER,), "text": (PAPER,)}      # the repeat with word answers
LEAST_LEFT = 0.3                    # a word that is mostly the answer's own direction is skipped
NEW_WORDS, TEXT_TOKENS, FIRST_TEXT = 6, 30, 900


# ---- The prompts, always in the same order ----

def load_text():
    lines = (ROOT / "data" / "wikitext_prompts.jsonl").read_text(encoding="utf-8").splitlines()
    return [{"name": f"text {FIRST_TEXT + i}", "prompt": json.loads(line)["text"], "answer": None}
            for i, line in enumerate(lines[FIRST_TEXT:])]


def questions(items, normal_rows, is_try):
    """The counted questions in a fixed random order. For a quick try: the others, nearest to right first."""
    normal = {r["id"]: r for r in normal_rows}
    counted = set(normal["(counted)"]["names"])
    if is_try:
        others = [i for i in items if i["name"] not in counted]
        return sorted(others, key=lambda i: -normal[i["name"]]["log p answer"])
    chosen = [i for i in items if i["name"] in counted]
    random.Random(SEED).shuffle(chosen)
    return chosen


def word_questions(items, normal_rows, tried):
    """The repeat: counted questions that version 4 did not try and whose answer is not a number."""
    is_number = lambda answer: any(c.isdigit() for c in answer) or answer.lower() in NUMBERS
    counted = set(next(r for r in normal_rows if r["id"] == "(counted)")["names"])
    chosen = [i for i in items if i["name"] in counted - set(tried) and not is_number(i["answer"])]
    random.Random(SEED + 1).shuffle(chosen)
    return chosen


def mentions(text, answer):
    """Does the answer stand anywhere in the text? (whole words, 'four' = '4', case ignored)"""
    split = lambda t: [NUMBERS.get(w, w) for w in re.findall(r"\w+", t.lower())]
    words, target = split(text), split(answer)
    return any(words[i:i + len(target)] == target for i in range(len(words) - len(target) + 1))


def first_word_right(text, answer, cut_off):
    """Main score: is the first thing written the answer? cut_off: the model was stopped by our limit."""
    said = re.findall(r"\w+", text)
    if len(said) == 1 and len(said[0]) == 1 and len(plain(answer)) > 1 and plain(said[0]) != plain(answer):
        return False                 # one shared letter is not an answer
    return text_agrees(text, answer, cut_off)


def with_answer(item):
    """The same question with its answer in front: now copying is enough."""
    return {**item, "prompt": f"The answer is {item['answer']}.\n{item['prompt']}"}


# ---- The edit ----

class Directions:
    """Word directions at one layer, as they are or with the answer's own directions taken out."""

    def __init__(self, lens, layer, answer):
        self.lens, self.layer = lens, layer       # J itself (64 MB) is read again each time, to save memory
        # --- An orthonormal set for everything the answer's spellings span ---
        own = self.unit(answer)
        _, strength, rows = np.linalg.svd(own, full_matrices=False)
        self.answer = rows[strength > 1e-6 * strength[0]]                    # [k, width]

    def unit(self, words):
        d = (self.lens.unembed[np.asarray(words)].astype(np.float32) @ self.lens.J(self.layer)).astype(np.float64)
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def apart(self, words):
        """The words' unit directions without the answer part: [words, width]."""
        d = self.unit(words)
        return d - (d @ self.answer.T) @ self.answer

    def usable(self, words):
        """Is enough of each word left without the answer part?"""
        return np.linalg.norm(self.apart(words), axis=1) >= LEAST_LEFT


def words_to_remove(session, lens, states, layers, top, keep):
    """The lens's top words per layer and place: {layer: [places, top]}.

    states: {layer: h at the places}. keep: token ids that must stay, together with all their other spellings.
    """
    keep_words = {plain(session.piece(int(t))) for t in keep}
    allowed = {}                      # token id -> may it be removed? (asked many times)

    def may_go(token):
        if token not in allowed:
            allowed[token] = plain(session.piece(int(token))) not in keep_words
        return allowed[token]

    n_places = len(next(iter(states.values())))
    rows = final_rows(lens, states, layers, np.arange(n_places))["J-lens"]
    extra = 20
    while True:                       # look further down the lens's list if too few words remain
        ids, _ = top_words_and_kurtosis(lens, rows, k=top + extra)
        chosen = [[t for t in row if may_go(t)][:top] for row in ids.tolist()]
        if min(map(len, chosen)) == top:
            return dict(zip(layers, np.array(chosen).reshape(len(layers), n_places, top)))
        extra *= 2


def removal_edits(directions, words, keep_answer):
    """Remove the directions of words[layer][position - 1] from h, as one set. Position 0 stays.

    keep_answer: first take the answer's directions out of them, and skip words that are mostly the answer.
    """
    def make_edit(at_layer, chosen):
        # --- Directions of all words needed at this layer, then an orthonormal set per position ---
        unique, where = np.unique(chosen, return_inverse=True)
        found = at_layer.apart(unique) if keep_answer else at_layer.unit(unique)
        length = np.linalg.norm(found, axis=1, keepdims=True)
        found = np.where(length >= LEAST_LEFT, found / np.maximum(length, 1e-12), 0)     # skipped: all zeros
        sets = found[where.reshape(chosen.shape)]                            # [positions, top, width]
        _, strength, rows = np.linalg.svd(sets, full_matrices=False)
        rows[strength <= 1e-6 * strength[:, :1]] = 0      # two words with one direction: do not invent a second
        bases = rows.transpose(0, 2, 1).astype(np.float32)                   # [positions, width, top]

        def edit(h, positions):
            if positions[0] != 0:            # a new word: leave it alone
                return h
            edited = slice(1, 1 + len(bases))
            amounts = np.einsum("pwt,pw->pt", bases, h[edited])
            new = h.copy()
            new[edited] -= np.einsum("pwt,pt->pw", bases, amounts)
            return new
        return edit
    return {layer: make_edit(directions[layer], chosen) for layer, chosen in words.items()}


def answer_moved(directions, changes):
    """Largest share of the change that lies along the answer's directions. Must be about 0 for KEPT."""
    return max(float(np.linalg.norm(c @ directions[l].answer.T.astype(np.float32)) / max(np.linalg.norm(c), 1e-9))
               for l, c in changes.items())


def hidden_word_removed(session, directions, words, hidden):
    """In which layers did each edit remove the hidden word at an inner prompt word (not the last)?"""
    is_hidden = lambda token: plain(session.piece(int(token))) == plain(hidden)
    layers = {PAPER: [], KEPT: []}
    for l, chosen in words.items():
        found = [int(t) for t in np.unique(chosen[:-1]) if is_hidden(t)]
        if found:
            layers[PAPER].append(l)
            if directions[l].usable(found).any():
                layers[KEPT].append(l)
    token = one_token(session, " " + hidden)
    left = None if token is None else [float(np.linalg.norm(d.apart([token]))) for d in directions.values()]
    return {"layers": layers, "direction left without the answer": left and round(float(np.median(left)), 3)}


# ---- One prompt ----

def result(session, run, clean_word, starts, answer):
    top = session.piece(int(np.argmax(run.first_logits)))
    return {"text": run.text, "top word": top,
            "first word right": bool(answer) and first_word_right(run.text, answer, len(run.new_tokens) == NEW_WORDS),
            "same top word": plain(top) == plain(session.piece(clean_word)),
            "rank of normal top word": rank(run.first_logits, clean_word),
            "log-probability of answer": round(log_probability(run.first_logits, starts), 3)}


def normal_run(session, item):
    """(prompt, normal run, its top word, the tokens that count as the answer)."""
    if not item["answer"]:           # text has no right answer: follow the model's own next word
        prompt = session.tokenize(item["prompt"])[:TEXT_TOKENS]
        run = session.run(prompt, NEW_WORDS)
        return prompt, run, int(np.argmax(run.first_logits)), [int(np.argmax(run.first_logits))]
    prompt, run = run_to_answer(session, item["prompt"], NEW_WORDS)
    return prompt, run, int(np.argmax(run.first_logits)), answer_starts(session, item["answer"])


def why_not(session, item):
    """Run the question without an edit. Returns (what is wrong or None, prompt, run, top word, answer tokens)."""
    prompt, run, top_word, starts = normal_run(session, item)
    wrong = None
    if top_word not in starts:
        wrong = "the top next word does not start the right answer"
    elif item["answer"] and not first_word_right(run.text, item["answer"], len(run.new_tokens) == NEW_WORDS):
        wrong = "the text does not begin with the right answer"
    return wrong, prompt, run, top_word, starts


def try_prompt(session, lens, item, kind, top, is_try, runs=RUNS):
    """The normal run and all edited runs of this kind. Skips what the model gets wrong, but not in a quick try."""
    wrong, prompt, clean, clean_word, starts = why_not(session, item)
    row = {"id": f"{kind}/{item['name']}", "kind": kind, "question kind": item.get("kind"), "answer": item["answer"],
           "prompt": prompt if item["answer"] else None, "clean": result(session, clean, clean_word, starts, item["answer"])}
    if not wrong and kind == "two-step":           # its twin with the answer in front must be right too
        wrong = why_not(session, with_answer(item))[0]
        wrong = wrong and f"with the answer given: {wrong}"
    if wrong and not is_try:
        return {**row, "skip": wrong}
    row["wrong without an edit"] = wrong

    # --- Which words to remove: one list for both edits ---
    layers = [l for l in lens.layers if LAYERS[0] <= l <= LAYERS[1]]
    keep = [int(t) for t in np.argsort(-clean.first_logits)[:10]] + starts
    directions = {l: Directions(lens, l, starts) for l in layers}
    words = words_to_remove(session, lens, {l: clean.residuals[l][1:] for l in layers}, layers, top, keep)
    row["size of h"] = {str(l): round(float(np.linalg.norm(clean.residuals[l][1:])), 1) for l in layers}
    row["kept"] = sorted({session.piece(t) for t in keep})
    row["removed at the last word"] = {str(l): [session.piece(int(t)) for t in words[l][-1]] for l in layers[::5]}
    row["share of words skipped by KEPT"] = round(float(np.mean([~directions[l].usable(words[l].ravel()) for l in layers])), 3)
    del clean
    if kind == "two-step":
        row["hidden word"] = item["hidden"]
        row["hidden word removed"] = hidden_word_removed(session, directions, words, item["hidden"])

    # --- The edited runs ---
    changes, seed = {}, zlib.crc32(row["id"].encode())        # one fixed seed per prompt
    for name in runs[kind]:
        edits = (shuffled_replay(changes[PAPER], session.n_streams, seed) if name == TWIN
                 else removal_edits(directions, words, keep_answer=name == KEPT))
        changes[name] = {}
        run = session.run(prompt, NEW_WORDS, edits=recorded(edits, changes[name]), edit_new_tokens=False)
        row[name] = {**result(session, run, clean_word, starts, item["answer"]), "change": change_sizes(changes[name]),
                     "share along the answer": round(answer_moved(directions, changes[name]), 6)}
    return row


def is_right(row, name, which="main"):
    """main: the first written word is the answer. second: it stands anywhere. old: the top next word is unchanged."""
    if which == "old" or not row["answer"]:
        return row[name]["same top word"]
    return row[name]["first word right"] if which == "main" else mentions(row[name]["text"], row["answer"])


def run_all(session, lens, args, trials, normal_rows, tried=None):
    """tried: only for the repeat with word answers, the names of all prompts version 4 has tried."""
    repeat = tried is not None
    items = (word_questions(load_items(), normal_rows, tried) if repeat
             else questions(load_items(), normal_rows, bool(args.limit)))
    texts = [t for t in load_text() if not repeat or t["name"] not in tried]
    runs = WORD_RUNS if repeat else RUNS
    # the repeat adds its own settings; those of version 4 stay as they are, so its file still fits
    extra = {"word answers": True, "runs": runs, "early stop": None, "texts": [t["name"] for t in texts]} if repeat else {}
    trials.check_settings({"model": args.model, "layers": LAYERS, "top": args.top, "n_ctx": args.n_ctx,
                           "least left": LEAST_LEFT, "new words": NEW_WORDS, "text tokens": TEXT_TOKENS,
                           "repack": False, "first word edited": False, "version": 4,
                           "most per kind": MOST_PER_KIND, "quick try": bool(args.limit),
                           "early stop": [FIRST_STAGE, MOST_WRONG],
                           "questions": [[i["name"], i["prompt"], i["answer"]] for i in items], **extra})

    def row_of(item, kind):
        """The saved row of this prompt, or run it now."""
        name = f"{kind}/{item['name']}"
        if name not in trials.done:
            start = time.time()
            row = try_prompt(session, lens, item, kind, args.top, bool(args.limit), runs)
            row["seconds"] = round(time.time() - start, 1)
            trials.add(row)
            shown = row.get("skip") or ("  ".join(
                f"{e}: {'right' if is_right(row, e) else 'WRONG'} {row[e]['text']!r}" for e in runs[kind])
                if args.limit else "done")           # nobody looks at results that count before the end
            print(f"{name:<42} {shown}  ({row['seconds']:.0f}s)")
        return next(r for r in trials.rows if r["id"] == name)

    prompts = {"two-step": iter(items), "text": iter(texts)}
    goal = {kind: min(n, args.limit or n) for kind, n in WANTED.items()}
    counted, per_kind = {kind: [] for kind in goal}, {}

    def next_usable(kind):
        """Go on to the next prompt that counts and return it. None if there is none left."""
        for item in prompts[kind]:
            question_kind = item.get("kind")
            if question_kind and per_kind.get(question_kind, 0) == MOST_PER_KIND:
                continue
            if "skip" in row_of(item, kind):
                continue
            if question_kind:
                per_kind[question_kind] = per_kind.get(question_kind, 0) + 1
            return item
        return None

    def fill(kind, wanted):
        """Add prompts of one kind until `wanted` of them count, or none is left."""
        while len(counted[kind]) < min(wanted, goal[kind]):
            item = next_usable(kind)
            if item is None:
                print(f"{kind}: only {len(counted[kind])} usable prompts")
                goal[kind] = len(counted[kind])
            else:
                counted[kind].append(item)

    # --- Stage 1: the first 20 questions decide whether the rest is worth running. A rerun finds the decision ---
    if not args.limit and not repeat:
        fill("two-step", FIRST_STAGE)
        if "(stage 1)" not in trials.done:
            first = [row_of(item, "two-step") for item in counted["two-step"]]
            wrong = sum(not is_right(r, PAPER) for r in first)
            stop = len(first) == FIRST_STAGE and wrong <= MOST_WRONG
            trials.add({"id": "(stage 1)", "questions": [r["id"] for r in first], "decision": "stopped" if stop else "goes on"})
        decision = next(r["decision"] for r in trials.rows if r["id"] == "(stage 1)")
        print(f"after stage 1: {decision}")
        if decision == "stopped":
            return

    # --- Stage 2: two questions with their "answer given" pair, then one text, so a broken off run is balanced ---
    pairs = 0
    while pairs < goal["two-step"] or len(counted["text"]) < goal["text"]:
        for _ in range(2):
            fill("two-step", pairs + 1)
            if pairs < len(counted["two-step"]):
                row_of(with_answer(counted["two-step"][pairs]), GIVEN)
                pairs += 1
        fill("text", len(counted["text"]) + 1)
    if "(complete)" not in trials.done:
        trials.add({"id": "(complete)"})


# ---- Totals and the rule ----

def fall(results, name):
    """How much fewer are right than in the normal run, where all were right."""
    return 1 - float(np.mean(results[name]))


def more(ours, other):
    """Does the first fall by 25 points or more beyond the second?"""
    return other.mean() - ours.mean() >= 0.25 - 1e-9


def clearly(ours, other):
    return more(ours, other) and mcnemar(ours, other) < 0.025


def apply_rule(two, given, text):
    """The verdict in words. Each argument: {run: still right? per prompt}; two and given in the same order."""
    ours = two[PAPER]
    failure = None
    if fall(two, PAPER) < 0.40 - 1e-9:
        failure = "two step answers fall by less than 40 points"
    elif TWIN in two and not clearly(ours, two[TWIN]):        # the repeat has no twin
        failure = "two step answers break, but not clearly more than under the shuffled twin"
    elif not clearly(ours, given[PAPER]):
        failure = "GENERAL DAMAGE OR THE ANSWER DELETED: not clearly more than with the answer given"
    elif not more(ours, text[PAPER]):
        failure = "text breaks as well"
    if failure:
        return ("CANNOT BE JUDGED, fewer than 30 pairs: " if len(ours) < FEWEST_PAIRS else "FINDING 21 FAILED: ") + failure
    if fall(two, KEPT) >= fall(two, PAPER) / 2 - 1e-9:
        return "BREAKS TWO STEP: finding 21 REPLICATED"
    return ("BREAKS TWO STEP, PARTLY: the paper's edit breaks two step answers here too, "
            "but mostly by taking away the answer's own direction")


def summary(rows, is_try=False):
    """Prints nothing about the results before the end. rows of a run that stopped have no "answer given" pairs."""
    by_id = {r["id"]: r for r in rows}
    runs = by_id.get("(settings)", {}).get("runs", RUNS)
    decision = by_id.get("(stage 1)", {}).get("decision")
    stopped = decision == "stopped"
    if not is_try and not stopped and "(complete)" not in by_id:
        done = sum(r.get("kind") == "two-step" and "skip" not in r for r in rows)
        print(f"{'the repeat' if runs != RUNS else 'stage 2' if decision else 'stage 1'} is not complete ({done} two-step questions done). "
              "Results are shown at the end.")
        return
    used = {kind: [r for r in rows if r.get("kind") == kind and "skip" not in r] for kind in runs}
    # --- Only whole pairs count, in the same order ---
    name_of = lambda r: r["id"].split("/", 1)[1]
    given = {name_of(r): r for r in used[GIVEN]}
    if stopped:
        used["two-step"] = [by_id[name] for name in by_id["(stage 1)"]["questions"]]
    else:
        used["two-step"] = [r for r in used["two-step"] if name_of(r) in given]
    used[GIVEN] = [given[name_of(r)] for r in used["two-step"] if name_of(r) in given]
    if not any(used.values()):
        return
    skipped = {kind: sum(r.get("kind") == kind and "skip" in r for r in rows) for kind in runs}
    names, table = runs["two-step"], {}
    for which, title in (("main", "MAIN SCORE: the first written word is the answer (text: top next word unchanged)"),
                         ("second", "second score: the answer stands anywhere in the 6 tokens"),
                         ("old", "old score: top next word unchanged")):
        table[which] = {kind: {e: np.array([is_right(r, e, which) for r in used[kind]], bool) for e in runs[kind]}
                        for kind in runs}
        print(f"\n{title}\n{'':<14}{'prompts':>8}{'skipped':>9}" + "".join(f"{e:>18}" for e in names))
        for kind, results in table[which].items():
            if used[kind] and not (which != "main" and kind == "text"):
                print(f"{kind:<14}{len(used[kind]):>8}{skipped[kind]:>9}"
                      + "".join(f"{results[e].mean():>18.0%}" if e in results else f"{'-':>18}" for e in names))

    # --- Does an edit lift the answer? And how large is it? ---
    size = lambda r, e: np.mean([s / r["size of h"][l] for l, s in r[e]["change"].items()])
    print("\nmean change of the answer's log-probability (size of the change as a share of h, median, first word left out)")
    for kind in runs:
        if used[kind]:
            cells = []
            for e in runs[kind]:
                lift = np.mean([r[e]["log-probability of answer"] - r["clean"]["log-probability of answer"] for r in used[kind]])
                cells.append(f"{e} {lift:+.2f} ({np.median([size(r, e) for r in used[kind]]):.1%})")
            print(f"  {kind:<14}" + "; ".join(cells))
    along = {e: [r[e]["share along the answer"] for kind in runs for r in used[kind] if e in runs[kind]] for e in (PAPER, KEPT)}
    print(f"share of the change along the answer: PAPER {np.median(along[PAPER]):.1%} (median)"
          + (f", KEPT at most {max(along[KEPT]):.6f} (must be about 0)" if along[KEPT] else ""))
    skipped_words = [r["share of words skipped by KEPT"] for kind in ("two-step", GIVEN) for r in used[kind]]
    if not used["two-step"]:
        return
    print(f"words that KEPT skips because they are mostly the answer: {np.mean(skipped_words):.1%}")

    # --- Was the hidden word among the removed words at all? ---
    enough, share_reached = int(np.ceil((LAYERS[1] - LAYERS[0] + 1) / 4)), {}
    for e in (PAPER, KEPT):
        reached = [len(r["hidden word removed"]["layers"][e]) for r in used["two-step"]]
        share_reached[e] = np.mean([n >= enough for n in reached])
        print(f"{e} removes the hidden word at an inner word in {enough} or more layers in {share_reached[e]:.0%} of the questions; {np.median(reached):.0f} layers (median)")
    left = [r["hidden word removed"]["direction left without the answer"] for r in used["two-step"]]
    left = [x for x in left if x is not None]
    if left:
        print(f"hidden word: {np.median(left):.0%} of its direction is left once the answer's is taken out (median)")

    # --- The rule ---
    if is_try:
        print("\nRULE: none, this is a quick try on questions that do not count")
        return
    two, given, text = (table["main"][kind] for kind in runs)
    note = "; the lens's top 10 often did not hold the hidden word" if share_reached[PAPER] < 0.5 else ""
    if stopped:
        print(f"\n{(~two[PAPER]).sum()} of {len(two[PAPER])} questions are wrong under PAPER (stop at {MOST_WRONG} or fewer)")
        print(f"RULE: FINDING 21 FAILED: two step answers fall by less than 40 points (stopped after {FIRST_STAGE}){note}")
        return
    if not len(text[PAPER]):
        return
    print(f"\ntwo-step falls by {fall(two, PAPER):.0%} under PAPER and by {fall(two, KEPT):.0%} under KEPT")
    twin = [(TWIN, two[TWIN])] if TWIN in two else []
    for what, other in (*twin, (GIVEN, given[PAPER]), ("text", text[PAPER])):
        print(f"  PAPER beyond {what:<16} {other.mean() - two[PAPER].mean():+.0%}"
              + (f", exact McNemar p {mcnemar(two[PAPER], other):.4f}" if what != "text" else ""))
    full = len(two[PAPER]) >= WANTED["two-step"] and len(text[PAPER]) >= WANTED["text"]
    verdict = apply_rule(two, given, text)
    print(f"RULE{', repeat with word answers' if runs != RUNS else ''}: {verdict}" + ("" if verdict.startswith("BREAKS") else note) + ("" if full else "  (fewer prompts than planned)"))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["qwen4"], default="qwen4")
    parser.add_argument("--limit", type=int, help="a quick try on N questions that do not count (needs --tag)")
    parser.add_argument("--word-answers", action="store_true", help="the repeat: new questions, no number answers")
    parser.add_argument("--top", type=int, default=10, help="how many directions to remove")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--tag", default="", help="extra name for the results file")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    if args.limit and not args.tag:
        parser.error("--limit needs a --tag, so that the quick try has its own file")
    if args.word_answers and (args.limit or args.top != 10):
        parser.error("--word-answers has fixed settings: no --limit and no --top")
    # "v4": the versions with older rules have their own files
    file = f"remove_jspace_v4_{args.model}_top{args.top}"
    trials = Trials(file + ("_word_answers" if args.word_answers else "") + (f"_{args.tag}" if args.tag else ""))
    if not args.summary:
        normal_rows = Trials(f"two_step_normal_{args.model}").rows
        if "(counted)" not in {r["id"] for r in normal_rows}:
            sys.exit("run src/two_step_normal.py first: it makes the list of questions that count")
        tried = None
        if args.word_answers:
            before = Trials(file)
            if "(complete)" not in before.done:
                sys.exit("the repeat needs the finished run of version 4: it must not use its questions again")
            tried = {i.split("/", 1)[1] for i in before.done if "/" in i}
        preset = play.MODELS[args.model]
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
        run_all(session, play.Lens(preset["pack"]), args, trials, normal_rows, tried)
    if args.top != 10:
        print("NOTE: not the settings the rule was written for")
    is_try = next((r["quick try"] for r in trials.rows if "quick try" in r), bool(args.limit))
    summary(trials.rows, is_try)


if __name__ == "__main__":
    main()
