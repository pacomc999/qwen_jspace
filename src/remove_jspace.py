"""Test 3: remove the top J-space directions. Does two-step reasoning break, or everything?

    .venv/Scripts/python src/remove_jspace.py --model qwen4

In the paper, removing the 10 strongest J directions ruins two-step reasoning and spares plain text.
Four kinds of prompt, each used only if the model gets it right without an edit:

    two-step       "The capital of the country where Lyon is located is" (probe-swap.json, 30)
    answer given   the same 30 questions with the line "The answer is Paris." in front, so that
                   copying is enough. Only questions that are right in both versions count
    one-step       "The capital of France is the city of" (flexible-generalization.json, 20; without
                   "begins with the letter", which is spelling and not a fact)
    text           the first 30 tokens of held-out WikiText prompts, number 900 and up (20)

The edit, at every prompt word but the first: take the lens's 10 top words there and remove their
directions from h, all 10 together (they overlap, so one by one would not do). Two strengths: heavy,
layers 15 to 36, and light, layers 15 to 21. The first word is never edited: the lens was not fitted
there, and its numbers can be unusually large.
The answer itself is protected in two ways, or we would just be deleting it:
    never chosen   the 10 words the model is about to say, the first token of the right answer, and
                   every other spelling of those (" Paris", "paris"; "8", " eight")
    kept apart     the other words can still point the same way (" skies" for " sky"). So we first take
                   the answer's own directions out of theirs. The edit then never changes how strongly
                   the lens reads the answer at that layer. A word with less than 0.3 of its length left
                   is dropped, and the next one is taken. For text: the model's own next word
Different from the paper: this protection, and we pick the words in the normal run (the paper picks
them while editing). We know the model's next words only at the last prompt word, so the same ones
are kept everywhere.

Controls, also on the prompt only:
    random words   remove the directions of 10 random words instead, the answer kept apart as well
                   (two-step questions, heavy only)
    shuffled       replay the real edit's change with its numbers shuffled: same size, no meaning
                   (all kinds heavy, two-step also light)

Right = the top next word is unchanged, for all kinds. A question counts only if that word starts
the right answer in the normal run. Second score: the answer stands anywhere in the 6 words the
model writes (weaker, since new words are not edited and it may work the answer out again).
Raw text and the answer's log-probability are saved for every run.

RULE, rewritten after a smoke run of three prompts and fixed before the full run
(private_notes/session_log.md, "Test 3, rule rewritten after the smoke run"). For each strength:
  PASS                two-step falls by 40 points or more, by 25 or more beyond each control, and by 25
                      or more beyond "answer given" (each exact McNemar p < 0.025)
  GENERAL DAMAGE      two-step falls that much beyond the controls, but less than 25 points beyond
                      "answer given"
  TOO STRONG TO TELL  the same, but both are right in 20% or less: judge the light strength only
  PARTLY              PASS, but by the second score two-step falls by less than 20 points more
  FAIL                anything else
  One-step facts have no verdict. Within 20 points of two-step: "recall of facts too, not only two
  step reasoning". Text cannot settle it: easy next words survive almost anything.

Every prompt is saved at once in results/report_tests/; run again to continue, --summary to
only print the totals.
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
from report_tests import PROMPTS, ROOT, Trials, rank

WANTED = {"two-step": 30, "one-step": 20, "text": 20}
GIVEN = "answer given"
KINDS = ("two-step", GIVEN, "one-step", "text")
STRENGTHS = {"heavy": (15, 36), "light": (15, 21)}
# the edited runs of each kind; every "shuffled" comes after the real edit that it copies
RUNS = {kind: ("real heavy", "shuffled heavy", "real light") for kind in KINDS}
RUNS["two-step"] = ("real heavy", "random words heavy", "shuffled heavy", "real light", "shuffled light")
CONTROLS = {"heavy": ("random words heavy", "shuffled heavy"), "light": ("shuffled light",)}
LEAST_LEFT = 0.3                    # a word that is mostly the answer's own direction is dropped
NEW_WORDS, TEXT_TOKENS, FIRST_TEXT = 6, 30, 900


# ---- The prompts, always in the same order ----

def load_prompts():
    """{kind: [{"name", "prompt", "answer"}, ...]}. Text has no answer."""
    questions = json.loads((PROMPTS / "probe-swap.json").read_text(encoding="utf-8"))["items"]
    random.Random(0).shuffle(questions)          # the same order as swap_eval.py
    two = [{"name": q["name"], "prompt": q["prompt"].rstrip(), "answer": q["answer"]} for q in questions]

    data = json.loads((PROMPTS / "flexible-generalization.json").read_text(encoding="utf-8"))
    one = [{"name": f"{f['name']}/{arg}", "prompt": f["template"].format(arg=arg), "answer": f["answers"][arg]}
           for c in data["categories"] for f in c["funcs"] for arg in c["args"] if f["name"] != "first_letter"]
    random.Random(0).shuffle(one)

    lines = (ROOT / "data" / "wikitext_prompts.jsonl").read_text(encoding="utf-8").splitlines()
    text = [{"name": f"text {FIRST_TEXT + i}", "prompt": json.loads(line)["text"], "answer": None}
            for i, line in enumerate(lines[FIRST_TEXT:])]
    return {"two-step": two, "one-step": one, "text": text}


def mentions(text, answer):
    """Does the answer stand anywhere in the text? (whole words, 'four' = '4', case ignored)"""
    split = lambda t: [NUMBERS.get(w, w) for w in re.findall(r"\w+", t.lower())]
    words, target = split(text), split(answer)
    return any(words[i:i + len(target)] == target for i in range(len(words) - len(target) + 1))


def with_answer(item):
    """The same question with its answer in front: now copying is enough."""
    return {**item, "prompt": f"The answer is {item['answer']}.\n{item['prompt']}"}


# ---- The edit ----

class Directions:
    """Word directions at one layer, with the answer's own directions taken out of them."""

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


def first_usable(directions, candidates, top):
    """The first `top` usable words of every row of candidates, or None if a row has too few."""
    unique = sorted({t for row in candidates for t in row})
    fine = dict(zip(unique, directions.usable(unique)))
    chosen = [[t for t in row if fine[t]][:top] for row in candidates]
    return chosen if min(map(len, chosen)) == top else None


def words_to_remove(session, lens, clean, directions, top, keep):
    """The lens's top words per layer and prompt word (without the first): {layer: [words - 1, top]}.

    keep: token ids that must stay, together with all their other spellings.
    """
    keep_words = {plain(session.piece(int(t))) for t in keep}
    allowed = {}                      # token id -> may it be removed? (asked many times)

    def may_go(token):
        if token not in allowed:
            allowed[token] = plain(session.piece(int(token))) not in keep_words
        return allowed[token]

    layers, positions = list(directions), np.arange(1, len(clean.prompt_tokens))
    rows = final_rows(lens, clean.residuals, layers, positions)["J-lens"]
    extra = 20
    while True:                       # look further down the lens's list if too few words remain
        ids, _ = top_words_and_kurtosis(lens, rows, k=top + extra)
        ids = ids.reshape(len(layers), len(positions), -1).tolist()
        chosen = {l: first_usable(directions[l], [[t for t in row if may_go(t)] for row in ids[i]], top)
                  for i, l in enumerate(layers)}
        if None not in chosen.values():
            return {l: np.array(words) for l, words in chosen.items()}
        extra *= 2


def random_words(lens, directions, n_positions, top, seed):
    """Random words instead, in the same form. The same draw for every layer, new at every position."""
    draw = np.random.default_rng(seed).integers(0, lens.unembed.shape[0], (n_positions, 3 * top)).tolist()
    return {l: np.array(first_usable(d, draw, top)) for l, d in directions.items()}


def removal_edits(directions, words):
    """Remove the directions of words[layer][position - 1] from h, as one set. Position 0 stays."""
    def make_edit(at_layer, chosen):
        # --- Directions of all words needed at this layer, then an orthonormal set per position ---
        unique, where = np.unique(chosen, return_inverse=True)
        apart = at_layer.apart(unique)
        apart /= np.linalg.norm(apart, axis=1, keepdims=True)
        sets = apart[where.reshape(chosen.shape)]                            # [positions, top, width]
        _, strength, rows = np.linalg.svd(sets, full_matrices=False)
        rows[strength < 1e-6 * strength[:, :1]] = 0      # two words with one direction: do not invent a second
        bases = rows.transpose(0, 2, 1).astype(np.float32)                   # [positions, width, top]

        def edit(h, positions):
            if positions[0] != 0:            # a new word: leave it alone
                return h
            amounts = np.einsum("pwt,pw->pt", bases, h[1:])
            new = h.copy()
            new[1:] -= np.einsum("pwt,pt->pw", bases, amounts)
            return new
        return edit
    return {layer: make_edit(directions[layer], chosen) for layer, chosen in words.items()}


def answer_moved(directions, changes):
    """Largest share of the change that lies along the answer's directions. Must be about 0."""
    return max(float(np.linalg.norm(c @ directions[l].answer.T.astype(np.float32)) / max(np.linalg.norm(c), 1e-9))
               for l, c in changes.items())


# ---- One prompt ----

def result(session, run, clean_word, starts):
    top = session.piece(int(np.argmax(run.first_logits)))
    return {"text": run.text, "top word": top,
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


def try_prompt(session, lens, item, kind, top):
    """The normal run and all edited runs of this kind. Skips what the model gets wrong."""
    prompt, clean, clean_word, starts = normal_run(session, item)
    row = {"id": f"{kind}/{item['name']}", "kind": kind, "answer": item["answer"],
           "prompt": prompt if item["answer"] else None, "clean": result(session, clean, clean_word, starts)}
    if clean_word not in starts:
        return {**row, "skip": "the top next word does not start the right answer"}
    if kind == "two-step":           # its twin with the answer in front must be right too
        _, other, other_word, _ = normal_run(session, with_answer(item))
        if other_word not in starts:
            return {**row, "text with the answer given": other.text, "skip": "wrong with the answer given"}
        del other

    # --- Which words to remove ---
    first, last = STRENGTHS["heavy"]
    layers = [l for l in lens.layers if first <= l <= last]
    seed = zlib.crc32(row["id"].encode())        # one fixed seed per prompt
    keep = [int(t) for t in np.argsort(-clean.first_logits)[:10]] + starts
    directions = {l: Directions(lens, l, starts) for l in layers}
    words = {"real": words_to_remove(session, lens, clean, directions, top, keep)}
    if "random words heavy" in RUNS[kind]:
        words["random words"] = random_words(lens, directions, len(clean.prompt_tokens) - 1, top, seed)
    row["size of h"] = {str(l): round(float(np.linalg.norm(clean.residuals[l][1:])), 1) for l in layers}
    row["kept"] = sorted({session.piece(t) for t in keep})
    row["removed at the last word"] = {str(l): [session.piece(int(t)) for t in words["real"][l][-1]]
                                       for i, l in enumerate(layers) if i % 5 == 0}
    del clean

    # --- The edited runs ---
    changes = {}
    for name in RUNS[kind]:
        edit, strength = name.rsplit(" ", 1)
        if edit == "shuffled":
            edits = shuffled_replay(changes[f"real {strength}"], session.n_streams, seed)
        else:
            chosen = {l: w for l, w in words[edit].items() if l <= STRENGTHS[strength][1]}
            edits = removal_edits(directions, chosen)
        changes[name] = {}
        run = session.run(prompt, NEW_WORDS, edits=recorded(edits, changes[name]), edit_new_tokens=False)
        row[name] = {**result(session, run, clean_word, starts), "change": change_sizes(changes[name]),
                     "share along the answer": round(answer_moved(directions, changes[name]), 6)}
    return row


def is_right(row, name, second=False):
    """Main score: the top next word is unchanged. Second score: the answer stands in the text."""
    if second and row["answer"]:
        return mentions(row[name]["text"], row["answer"])
    return row[name]["same top word"]


def run_all(session, lens, args, trials):
    trials.check_settings({"model": args.model, "strengths": STRENGTHS, "top": args.top, "n_ctx": args.n_ctx,
                           "least left": LEAST_LEFT, "new words": NEW_WORDS, "text tokens": TEXT_TOKENS,
                           "repack": False, "first word edited": False})

    def row_of(item, kind):
        """The saved row of this prompt, or run it now."""
        name = f"{kind}/{item['name']}"
        if name not in trials.done:
            start = time.time()
            row = try_prompt(session, lens, item, kind, args.top)
            row["seconds"] = round(time.time() - start, 1)
            trials.add(row)
            print(f"{name:<42} " + (row.get("skip") or "  ".join(
                f"{e}: {'right' if is_right(row, e) else 'WRONG'} {row[e]['text']!r}" for e in RUNS[kind]))
                + f"  ({row['seconds']:.0f}s)")
        return next(r for r in trials.rows if r["id"] == name)

    prompts = {kind: iter(items) for kind, items in load_prompts().items()}
    counted = {kind: 0 for kind in prompts}
    goal = {kind: min(n, args.limit or n) for kind, n in WANTED.items()}
    # --- The kinds take turns, so that a stopped run is still balanced ---
    while any(counted[k] < goal[k] for k in goal):
        for kind in goal:
            while counted[kind] < goal[kind]:
                item = next(prompts[kind], None)
                if item is None:
                    print(f"{kind}: only {counted[kind]} usable prompts")
                    goal[kind] = counted[kind]
                    break
                if "skip" not in row_of(item, kind):
                    counted[kind] += 1
                    if kind == "two-step":
                        row_of(with_answer(item), GIVEN)
                    break


# ---- Totals and the rule ----

def fall(results, name):
    """How much fewer are right than in the normal run, where all were right."""
    return 1 - float(np.mean(results[name]))


def apply_rule(strength, two, given, two_second, given_second):
    """The verdict for one strength. Each argument: {run: still right? per question, same order}."""
    real = f"real {strength}"
    more = lambda ours, other: fall({0: ours}, 0) - fall({0: other}, 0) >= 0.25 - 1e-9
    clearly = lambda ours, other: more(ours, other) and mcnemar(ours, other) < 0.025
    if fall(two, real) < 0.40 - 1e-9 or not all(clearly(two[real], two[c]) for c in CONTROLS[strength]):
        return "FAIL"
    if not more(two[real], given[real]):
        both_low = max(two[real].mean(), given[real].mean()) <= 0.20 + 1e-9
        return "TOO STRONG TO TELL" if both_low else "GENERAL DAMAGE"
    if not clearly(two[real], given[real]):
        return "FAIL"
    return "PASS" if fall(two_second, real) - fall(given_second, real) >= 0.20 - 1e-9 else "PARTLY"


def summary(rows):
    used = {kind: [r for r in rows if r.get("kind") == kind and "skip" not in r] for kind in KINDS}
    # --- Only whole pairs count, in the same order ---
    given = {r["id"].split("/", 1)[1]: r for r in used[GIVEN]}
    name_of = lambda r: r["id"].split("/", 1)[1]
    used["two-step"] = [r for r in used["two-step"] if name_of(r) in given]
    used[GIVEN] = [given[name_of(r)] for r in used["two-step"]]
    lost = sum(r.get("kind") == GIVEN and "skip" in r for r in rows)
    if lost:
        print(f"WARNING: {lost} questions lost their pair: right at first, then wrong with the answer given")
    if not any(used.values()):
        return
    skipped = {kind: sum(r.get("kind") == kind and "skip" in r for r in rows) for kind in KINDS}
    names, table = RUNS["two-step"], {}
    for second, title in ((False, "main score: top next word unchanged"),
                          (True, "second score: the answer stands in the 6 words")):
        table[second] = {kind: {e: np.array([is_right(r, e, second) for r in used[kind]], bool) for e in RUNS[kind]}
                         for kind in KINDS}
        print(f"\n{title}\n{'':<14}{'prompts':>8}{'skipped':>9}" + "".join(f"{e:>20}" for e in names))
        for kind, results in table[second].items():
            if used[kind] and not (second and kind == "text"):
                print(f"{kind:<14}{len(used[kind]):>8}{skipped[kind]:>9}"
                      + "".join(f"{results[e].mean():>20.0%}" if e in results else f"{'-':>20}" for e in names))

    print("\nmedian log-probability of the answer, and size of the change as a share of h (first word left out)")
    for kind in KINDS:
        if used[kind]:
            cells = [f"normal {np.median([r['clean']['log-probability of answer'] for r in used[kind]]):.2f}"]
            for e in RUNS[kind]:
                share = np.median([np.mean([size / r["size of h"][l] for l, size in r[e]["change"].items()])
                                   for r in used[kind]])
                chance = np.median([r[e]["log-probability of answer"] for r in used[kind]])
                cells.append(f"{e} {chance:.2f} ({share:.1%})")
            print(f"  {kind:<14}" + ", ".join(cells))
    along = max(r[e]["share along the answer"] for kind in KINDS for r in used[kind] for e in RUNS[kind]
                if not e.startswith("shuffled"))
    print(f"largest share of a removal that lies along the answer: {along:.6f} (must be about 0)")

    # --- The rule ---
    if not used["two-step"]:
        return
    main_score, second_score = (table[x] for x in (False, True))
    two, given = main_score["two-step"], main_score[GIVEN]
    full = all(len(used[k]) >= n for k, n in WANTED.items())
    for strength, (first, last) in STRENGTHS.items():
        real = f"real {strength}"
        verdict = apply_rule(strength, two, given, second_score["two-step"], second_score[GIVEN])
        print(f"\n{strength}, layers {first} to {last}: two-step falls by {fall(two, real):.0%}")
        for what, other in [(c, two[c]) for c in CONTROLS[strength]] + [(GIVEN, given[real])]:
            print(f"  beyond {what:<20} {fall({0: two[real]}, 0) - fall({0: other}, 0):+.0%}, "
                  f"exact McNemar p {mcnemar(two[real], other):.4f}")
        print(f"RULE ({strength}): {verdict}" + ("" if full else "  (not final: fewer prompts than planned)"))
        apart = fall({0: two[real]}, 0) - fall({0: given[real]}, 0)
        if verdict == "FAIL" and apart >= 0.25 - 1e-9 and mcnemar(two[real], given[real]) >= 0.025:
            print(f"  beyond {GIVEN}: in the expected direction, not certain")
        if used["one-step"] and fall(two, real) >= 0.40 and \
                abs(fall(two, real) - fall(main_score["one-step"], real)) <= 0.20 + 1e-9:
            print("  beside it: recall of facts too, not only two step reasoning")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["qwen4"], default="qwen4")
    parser.add_argument("--limit", type=int, help="only this many prompts of each kind (a quick try)")
    parser.add_argument("--top", type=int, default=10, help="how many directions to remove")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--tag", default="", help="extra name for the results file")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    # "v2": the first version, with another rule, has its own file
    trials = Trials(f"remove_jspace_v2_{args.model}_top{args.top}" + (f"_{args.tag}" if args.tag else ""))
    if not args.summary:
        preset = play.MODELS[args.model]
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
        run_all(session, play.Lens(preset["pack"]), args, trials)
    if args.top != 10:
        print("NOTE: not the settings the rule was written for")
    summary(trials.rows)


if __name__ == "__main__":
    main()
