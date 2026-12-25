"""Does the model look up the fact that is asked for, or does a new word bring many of its facts along?

    .venv/Scripts/python src/asked_or_not.py --model qwen4

two_step_swaps.py showed that the model goes on from a swapped word: Portugal becomes Italy, and it leans to
Italy's fact. Here every question has TWO facts of the same words: b, which we measure, and another one, a.
The same clue, hidden word and two swaps stand in three prompts:
    ASKED      asks for b     "... where Porto is located, people pay with a currency called the"
    OTHER      asks for a     "To phone someone in the country where Porto is located, you first dial ... +"
    NEUTRAL    asks nothing   "My neighbor talked all evening about the country where Porto is located, and"
In each we ask how far the two swaps drive the two answers of b apart, as in two_step_swaps.py:
    D = [log p(answer 1) - log p(answer 2) after swap 1  -  the same after swap 2] / 2
If D of b is as large in OTHER as in ASKED, the word brought the fact along although nobody asked. If it is
near 0 in OTHER, only the fact that is asked for reaches the output.

Questions: the counted list of two_step_normal.py, where the hidden word also has a fact of another kind.
The two swap words are drawn anew with a fixed seed, because both facts need answers with different
first tokens. All normal runs of ASKED and OTHER come first: a question is dropped if the model gets one of
them wrong, before any edited run exists.
Runs per prompt: normal, swap 1, swap 2, and both swaps "trimmed": their recorded changes without the J
directions of all six answers, the same six in every prompt. Layers 15 to 36, double strength, prompt only,
never the first token. Neither score is enough alone. A whole swap also pushes the answers directly, asked or
not, because the words overlap. A trimmed swap leaves out the AVERAGE push on an answer over many texts, also
where the new word really brings that answer along, so it leans towards "only the asked fact".

RULE, fixed before any run (private_notes/session_log.md, "Asked or brought along?"). D of b, once for the
trimmed swaps (T) and once for the whole swaps (W); how the two are joined stands below.
Tests flip signs for all questions of a hidden word together; the 90% intervals draw hidden words.
share = mean D(OTHER) / mean D(ASKED).
  CANNOT BE JUDGED    unless D(ASKED) > 0 and, in OTHER, D of a's own answers > 0 (p < 0.01 each): the swap
                      must work in both prompts
  ONLY THE ASKED FACT REACHES THE OUTPUT
                      ASKED minus OTHER > 0, p < 0.01, and the upper end of the share is under 1/3. If
                      D(OTHER) > 0 too, p < 0.01: "mostly the asked one, a little comes along"
  OTHER FACTS COME ALONG    D(OTHER) > 0, p < 0.01, and the lower end of the share is above 1/2
  BOTH                D(OTHER) > 0 and ASKED minus OTHER > 0, p < 0.01 each, but neither of the two above
  UNCLEAR             anything else
Added to a verdict:
  "could be likeness to the asked answer"    OTHER FACTS or BOTH, but D(OTHER) > 0 with p < 0.01 fails where
                      the likeness of the two pairs of answers is under 0.2. (The answers of a rise in OTHER
                      and could pull similar answers of b with them.)
  "carried by a few kinds"    the deciding difference is above 0 on average in fewer than 4 kinds of b, or not
                      above 0 without first letter
  NEUTRAL             always printed. D > 0, p < 0.01, while only the asked fact reaches the output: "without a
                      question the word does bring this fact along"
  inside              the same D of b in OTHER, read by the lens in layers 37 and 38: after the last edited
                      layer, before the last layer, which is the output itself. At the last prompt word, and the
                      mean over the other edited words; p < 0.005 each. Above 0 while only the asked fact
                      reaches the output: "it comes along inside and is held back". Else "the lens does not
                      see it", never "it is not there"
T and W together (changed before the full run was read):
  both say ONLY       "ONLY THE ASKED FACT REACHES THE OUTPUT", without a limit
  only T says ONLY    "beyond the average push along the answers' directions, only the asked fact reaches the
                      output", then W's verdict and share. If W is OTHER FACTS or BOTH: "the whole swap also
                      lifts facts nobody asked for"
  T says otherwise    T's verdict, and W's is said of the whole swap only
The reading inside stays with T. Beside it, without a verdict: T and W for the questions where the part taken out
is under 30% as long as the change (median over both swaps in ASKED); there the two hardly differ.
With fewer than 30 questions or 20 hidden words after the normal runs, the edited runs do not start.

Nobody looks at the results before the end: the run prints no numbers, and neither does --summary until
all questions are done. --limit N is a quick try on N questions that do NOT count; give it a --tag.
Every question is saved at once in results/report_tests/; run again to continue.
"""

import argparse
import random
import sys
import time
from collections import Counter

import numpy as np

import play
import trim_control
from english_words import grouped_p
from experiment_tools import (answer_starts, change_sizes, log_probability, only_from, recorded, replay,
                              run_to_answer, without_words)
from gguf_session import GGUFSession
from make_two_step_extra import stands_in
from report_tests import Trials, one_token
from two_step_normal import load_items, text_agrees
from two_step_tables import KINDS

BAND, SCALE, NEW_WORDS, SEED = (15, 36), 2, 6, 0
PROMPTS = ("ASKED", "OTHER", "NEUTRAL")
WHOLE, TRIMMED = "whole", "trimmed"
INSIDE = (37, 38)                       # lens layers after the edit and before the output
FEWEST, FEWEST_WORDS, LOW = 30, 20, 0.2
SMALL_CUT = 0.3                         # "hardly trimmed": the part taken out is shorter than this share
ONLY = "ONLY THE ASKED FACT REACHES THE OUTPUT"
SIDES = ("old", "1", "2")               # the answers for the hidden word and for the two swap words
# measured fact b -> (how many questions at most, the facts a that OTHER may ask)
PLAN = {"capital": (8, ("currency", "first letter", "calling code")),
        "currency": (8, ("calling code", "first letter")),
        "first letter": (8, ("calling code", "currency")),
        "state capital": (12, ("postal code",)),
        "postal code": (12, ("state capital",))}
NEUTRAL = {"state capital": "My neighbor talked all evening about the US state where {} is located, and",
           "postal code": "My neighbor talked all evening about the US state where {} is located, and"}
NEUTRAL_COUNTRY = "My neighbor talked all evening about the country where {} is located, and"


# ---- The questions ----

def build(session, items, counted):
    """(questions that count, spare ones for a quick try). items: all our two-step questions."""
    pick, times_used = random.Random(SEED), Counter()
    chosen, spare = [], []
    for b, (most, others) in PLAN.items():
        found, asked = [], Counter()
        hidden_words = [i["hidden"] for i in items if i["kind"] == b and i["name"] in counted]
        pick.shuffle(hidden_words)
        for hidden in hidden_words:
            # --- The other fact: the kinds take turns ---
            for a in sorted(others, key=lambda kind: asked[kind]):
                question = make_question(session, hidden, a, b, pick, times_used)
                if question:
                    asked[a] += 1
                    found.append(question)
                    break
        chosen += found[:most]
        spare += found[most:]
    return chosen, spare


def make_question(session, hidden, a, b, pick, times_used):
    """One question with both facts and two fitting swap words, or None."""
    facts = {"b": KINDS[b]["facts"], "a": KINDS[a]["facts"]}
    clue = KINDS[b]["clues"][hidden]
    prompts = {"ASKED": KINDS[b]["template"].format(clue), "OTHER": KINDS[a]["template"].format(clue),
               "NEUTRAL": NEUTRAL.get(b, NEUTRAL_COUNTRY).format(clue)}
    starts = lambda word: {side: set(answer_starts(session, table[word])) for side, table in facts.items()}

    def fits(word):
        """Known in both tables, one token, and neither the word nor its answers stand in a prompt."""
        return (all(word in table for table in facts.values()) and one_token(session, " " + word) is not None
                and not any(stands_in(text, prompt) for text in (word, *(t[word] for t in facts.values()))
                            for prompt in prompts.values()))
    if not fits(hidden):
        return None
    # --- Two swap words: least used first, by chance among equals ---
    words = [hidden]
    for word in sorted(filter(fits, facts["b"]), key=lambda w: (times_used[w], pick.random())):
        # all answers of a and b must begin differently, also across the two facts
        taken = [group for other in words for group in starts(other).values()]
        own = starts(word)
        if word != hidden and len(words) < 3 and not own["a"] & own["b"] and not any(
                group & other for group in own.values() for other in taken):
            words.append(word)
    if len(words) < 3 or starts(hidden)["a"] & starts(hidden)["b"]:
        return None
    times_used.update(words[1:])
    return {"name": f"{b}/{hidden}", "b": b, "a": a, "words": words, "prompts": prompts,
            "answers": {side: [table[w] for w in words] for side, table in facts.items()}}


def likeness(session, lens, questions):
    """{name: cosine of (a1 minus a2) with (b1 minus b2) in lens directions, median over the edited layers}."""
    groups = {(q["name"], fact, n): answer_starts(session, q["answers"][fact][n])
              for q in questions for fact in ("a", "b") for n in (1, 2)}
    tokens = sorted({t for group in groups.values() for t in group})
    place, cosines = {t: i for i, t in enumerate(tokens)}, []
    for layer in range(BAND[0], BAND[1] + 1):
        directions = lens.unembed[tokens].astype(np.float32) @ lens.J(layer)
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        mean = lambda key: directions[[place[t] for t in groups[key]]].mean(0)
        apart = {(q["name"], fact): mean((q["name"], fact, 1)) - mean((q["name"], fact, 2))
                 for q in questions for fact in ("a", "b")}
        unit = {key: d / np.linalg.norm(d) for key, d in apart.items()}
        cosines.append([unit[q["name"], "a"] @ unit[q["name"], "b"] for q in questions])
    return {q["name"]: round(float(c), 3) for q, c in zip(questions, np.median(cosines, axis=0))}


# ---- One question ----

def starts_of(session, item):
    return {fact: {side: answer_starts(session, text) for side, text in zip(SIDES, texts)}
            for fact, texts in item["answers"].items()}


def measured(session, run, starts):
    """log p of the three answers of both facts, the top word and the text."""
    return {"log p": {fact: {side: round(log_probability(run.first_logits, group[side]), 4) for side in SIDES}
                      for fact, group in starts.items()},
            "top word": session.piece(int(np.argmax(run.first_logits))), "text": run.text}


def check_normal(session, item):
    """Does the model know both facts? ASKED and OTHER once each, nothing edited."""
    starts, row = starts_of(session, item), {"id": f"normal/{item['name']}", "right": True, "final prompts": {}, "texts": {}}
    for name, fact in (("ASKED", "b"), ("OTHER", "a")):
        prompt, run = run_to_answer(session, item["prompts"][name], NEW_WORDS)
        row["final prompts"][name], row["texts"][name] = prompt, run.text        # a bare space may have joined it
        row["right"] &= (int(np.argmax(run.first_logits)) in starts[fact]["old"]
                         and text_agrees(run.text, item["answers"][fact][0], len(run.new_tokens) == NEW_WORDS))
    return row


def lens_lead(words, layers, run, starts):
    """How far the lens puts answer 1 above answer 2, inside the model: {fact: [layers, prompt words]}."""
    lead = {}
    for fact, group in starts.items():
        rows = []
        for layer in layers:
            apart = (np.mean([words.concept(layer, t) for t in group["1"]], axis=0)
                     - np.mean([words.concept(layer, t) for t in group["2"]], axis=0))
            rows.append(run.residuals[layer] @ apart)
        lead[fact] = np.array(rows)
    return lead


def ask(session, lens, item, final_prompts):
    starts = starts_of(session, item)
    row = {"id": item["name"], **{k: item[k] for k in ("a", "b", "words", "answers")}, "prompts": {}}

    # --- The same two swaps in every prompt ---
    band = [l for l in lens.layers if BAND[0] <= l <= BAND[1]]
    inside = [l for l in lens.layers if BAND[0] <= l <= INSIDE[1]]          # where the lens is read
    hidden, *targets = (one_token(session, " " + w) for w in item["words"])
    answers = sorted({t for group in starts.values() for tokens in group.values() for t in tokens})
    words = trim_control.ExactDirections(lens, inside, [hidden, *targets, *answers])
    row["layers of the lens"], row["taken out"] = inside, [session.piece(t) for t in answers]
    for name in PROMPTS:
        prompt = final_prompts.get(name, item["prompts"][name])
        normal = session.run(prompt, NEW_WORDS)
        row["prompts"][name] = {"prompt": prompt, "normal": measured(session, normal, starts)}
        leads = {WHOLE: [], TRIMMED: []}

        def run(version, number, edits, changes):
            result = session.run(prompt, NEW_WORDS, edits=recorded(edits, changes), edit_new_tokens=False)
            row["prompts"][name][f"swap {number}, {version}"] = {**measured(session, result, starts),
                                                                 "change": change_sizes(changes)}
            leads[version].append(lens_lead(words, inside, result, starts))

        for number, target in enumerate(targets, 1):
            whole = {}
            run(WHOLE, number, only_from(play.swap_edits(words, hidden, target, band, normal.residuals, SCALE), 1), whole)
            run(TRIMMED, number, replay(without_words(words, whole, answers)), {})
        # D as the lens reads it inside: half the difference between the two swaps
        row["prompts"][name]["lens D"] = {version: {fact: np.round((one[fact] - two[fact]) / 2, 2).tolist() for fact in one}
                                          for version, (one, two) in leads.items()}
    return row


# ---- Running ----

def run_all(session, lens, args, trials, normal_rows):
    counted = set(next(r["names"] for r in normal_rows if r["id"] == "(counted)"))
    questions, spare = build(session, load_items(), counted)
    if args.limit:
        questions = spare[:args.limit]           # a quick try never touches a question that counts
    trials.check_settings({"model": args.model, "band": BAND, "scale": SCALE, "new words": NEW_WORDS, "seed": SEED,
                           "questions": questions, "n_ctx": args.n_ctx, "repack": False})
    if "(likeness)" not in trials.done:
        trials.add({"id": "(likeness)", "likeness": likeness(session, lens, questions)})

    # --- First all normal runs: they decide which questions count ---
    for number, item in enumerate(questions, 1):
        if f"normal/{item['name']}" not in trials.done:
            trials.add(check_normal(session, item))
            print(f"normal runs: done {number} of {len(questions)}")
    usable = usable_questions(trials.rows)
    n_words = len({q["words"][0] for q in usable})
    print(f"{len(usable)} of {len(questions)} questions are right in both prompts, {n_words} hidden words")
    if not args.limit and (len(usable) < FEWEST or n_words < FEWEST_WORDS):
        print(f"TOO FEW: the rule wants {FEWEST} questions and {FEWEST_WORDS} hidden words. No edited run.")
        return

    # --- Then the edited runs ---
    final = {r["id"]: r["final prompts"] for r in trials.rows if "final prompts" in r}
    for number, item in enumerate(usable, 1):
        if item["name"] in trials.done:
            continue
        start = time.time()
        row = ask(session, lens, item, final[f"normal/{item['name']}"])
        trials.add({**row, "seconds": round(time.time() - start, 1)})
        print(f"done {number} of {len(usable)}  ({time.time() - start:.0f}s)")


def usable_questions(rows):
    """The questions whose normal runs were right, once all normal runs are done; before that None."""
    by_id = {r["id"]: r for r in rows}
    questions = by_id.get("(settings)", {"questions": []})["questions"]
    if not questions or any(f"normal/{q['name']}" not in by_id for q in questions):
        return None
    return [q for q in questions if by_id[f"normal/{q['name']}"]["right"]]


# ---- Measures ----

def d_measure(rows, prompt, fact, version):
    """D per question: how far the two swaps drive answer 1 and answer 2 of one fact apart."""
    def lead(row, number):
        log_p = row["prompts"][prompt][f"swap {number}, {version}"]["log p"][fact]
        return log_p["1"] - log_p["2"]
    return np.array([(lead(r, 1) - lead(r, 2)) / 2 for r in rows])


def inside_measure(rows, prompt, version):
    """The lens's D of b after the edited layers: (at the last prompt word, mean over the other edited words)."""
    last, others = [], []
    for r in rows:
        table = np.array(r["prompts"][prompt]["lens D"][version]["b"])[[r["layers of the lens"].index(l) for l in INSIDE]]
        last.append(table[:, -1].mean())
        others.append(table[:, 1:-1].mean())
    return np.array(last), np.array(others)


def drawn_interval(measure, groups, share=0.90, seed=0, tries=10000):
    """Range of a number if we had drawn other hidden words. measure: summed arrays -> number per draw."""
    names, group = np.unique(groups, return_inverse=True)
    draw = np.random.default_rng(seed).integers(0, len(names), (tries, len(names)))
    values = measure(lambda x: np.bincount(group, weights=x)[draw].sum(1))
    return tuple(float(x) for x in np.quantile(values, [(1 - share) / 2, (1 + share) / 2]))


# ---- The rule ----

def apply_rule(d, hidden, kinds, like):
    """(verdict, share, its 90% interval). d: arrays "ASKED", "OTHER", "NEUTRAL" (D of b), "a in OTHER",
    and, for the trimmed swaps only, "inside, last word" and "inside, other words"; one value per question."""
    hidden, kinds, low = np.asarray(hidden), np.asarray(kinds), np.abs(like) < LOW
    above = lambda x, words=hidden, limit=0.01: bool(len(x)) and x.mean() > 0 and grouped_p(x, words) < limit
    asked, other = d["ASKED"], d["OTHER"]
    if len(asked) < FEWEST or len(set(hidden)) < FEWEST_WORDS:
        return "CANNOT BE JUDGED: too few questions or hidden words", None, None
    if not above(asked) or not above(d["a in OTHER"]):
        where = "ASKED" if not above(asked) else "OTHER"
        return f"CANNOT BE JUDGED: the swap does not work on the asked fact in {where}", None, None

    share = other.mean() / asked.mean()
    low_end, high_end = drawn_interval(lambda total: total(other) / total(asked), hidden)
    comes, more = above(other), above(asked - other)

    def in_most_kinds(*differences):
        no_letter = kinds != "first letter"
        return all(sum(x[kinds == k].mean() > 0 for k in set(kinds)) >= 4 and x[no_letter].mean() > 0 for x in differences)
    notes = []
    if more and high_end < 1 / 3:
        verdict = ONLY + (": mostly the asked one, a little comes along" if comes else "")
        deciding = (asked - other,)
        if above(d["NEUTRAL"]):
            notes.append("without a question the word does bring this fact along")
        if "inside, last word" in d:
            inside = [where for where in ("last word", "other words") if above(d[f"inside, {where}"], limit=0.005)]
            notes.append(f"it comes along inside ({' and '.join(inside)}) and is held back" if inside
                         else "inside, the lens does not see the other fact")
    elif comes and low_end > 1 / 2:
        verdict, deciding = "OTHER FACTS COME ALONG", (other,)
    elif comes and more:
        verdict, deciding = "BOTH: other facts come along, but the asked one more", (asked - other, other)
    else:
        return "UNCLEAR", share, (low_end, high_end)
    if not verdict.startswith("ONLY") and not above(other[low], hidden[low]):
        notes.append("could be likeness to the asked answer")
    if not in_most_kinds(*deciding):
        notes.append("carried by a few kinds")
    return "; ".join([verdict, *notes]), share, (low_end, high_end)


def with_share(verdict, share, ends):
    """The verdict and, if there is one, the share OTHER / ASKED with its 90% interval."""
    return verdict if share is None else f"{verdict} [share {share:.0%}, {ends[0]:.0%} to {ends[1]:.0%}]"


def join_verdicts(trimmed, whole):
    """One sentence from both results of apply_rule. "Only the asked fact" has no limit only if both say so."""
    t, w = trimmed[0], whole[0]
    if t.startswith(ONLY) and w.startswith(ONLY):
        return t
    if t.startswith(ONLY):
        lifts = "the whole swap also lifts facts nobody asked for; " if w.startswith(("OTHER FACTS", "BOTH")) else ""
        limited = "beyond the average push along the answers' directions, only the asked fact reaches the output"
        return f"{t.replace(ONLY, limited)}; {lifts}whole swap: {with_share(*whole)}"
    return f"{t}; of the whole swap only: {with_share(*whole)}"


def part_taken_out(row):
    """How long the part that trimming takes out is, as a share of the change. Median of both swaps in ASKED."""
    size = lambda name: np.linalg.norm(list(row["prompts"]["ASKED"][name]["change"].values()))
    ratios = [size(f"swap {n}, {TRIMMED}") / size(f"swap {n}, {WHOLE}") for n in (1, 2)]
    return float(np.median([np.sqrt(max(0, 1 - ratio ** 2)) for ratio in ratios]))


# ---- Totals ----

def summary(rows, is_try):
    usable = usable_questions(rows)
    if usable is None:
        print("The normal runs are not complete.")
        return
    used = [r for r in rows if "taken out" in r]
    if not used or len(used) < len(usable):
        print(f"{len(used)} of {len(usable)} questions done. Results are shown when all are done.")
        return
    likeness_of = next(r["likeness"] for r in rows if r["id"] == "(likeness)")
    hidden, kinds = [r["words"][0].lower() for r in used], np.array([r["b"] for r in used])
    like = np.array([likeness_of[r["id"]] for r in used])
    everything = next(r["questions"] for r in rows if r["id"] == "(settings)")
    print(f"\n{len(used)} questions, {len(set(hidden))} hidden words; {len(everything) - len(used)} dropped after the normal runs; "
          f"likeness under {LOW} in {sum(abs(like) < LOW)}")
    size = lambda r, p, v: np.linalg.norm(list(r["prompts"][p][f"swap 1, {v}"]["change"].values()))
    print("trimmed change against the whole one: " + ", ".join(
        f"{p} {np.median([size(r, p, TRIMMED) / size(r, p, WHOLE) for r in used]):.0%} as long" for p in PROMPTS))
    if is_try:
        print("\nA quick try on questions that do not count: no effects and no rule.")
        return

    # --- D of both facts in every prompt ---
    print(f"\n{'D':<26}" + "".join(f"{p:>30}" for p in PROMPTS))
    for version in (TRIMMED, WHOLE):
        for fact, name in (("b", "measured fact b"), ("a", "other fact a")):
            cells = []
            for prompt in PROMPTS:
                x = d_measure(used, prompt, fact, version)
                ends = drawn_interval(lambda total: total(x) / total(np.ones(len(x))), hidden)
                cells.append(f"{x.mean():+.2f} ({ends[0]:+.2f} to {ends[1]:+.2f})")
            print(f"{name + ', ' + version:<26}" + "".join(f"{c:>30}" for c in cells))
    table = {p: d_measure(used, p, "b", TRIMMED) for p in PROMPTS}
    print(f"\n{'trimmed D of b, per kind':<26}{'questions':>10}" + "".join(f"{p:>10}" for p in PROMPTS) + f"{'p of OTHER':>12}")
    groups = [(k, kinds == k) for k in PLAN if (kinds == k).any()]
    # the two state kinds are half of the questions, and each is the other's OTHER fact
    of_state = np.isin(kinds, ("state capital", "postal code"))
    groups += [("country kinds", ~of_state), ("state kinds", of_state)]
    groups += [(f"likeness under {LOW}", abs(like) < LOW), (f"likeness {LOW} and up", abs(like) >= LOW)]
    for name, group in groups:
        if group.any():
            print(f"{name:<26}{group.sum():>10}" + "".join(f"{table[p][group].mean():>+10.2f}" for p in PROMPTS)
                  + f"{grouped_p(table['OTHER'][group], np.array(hidden)[group]):>12.4f}")

    # --- Inside ---
    print(f"\nD of b as the lens reads it in layers {INSIDE[0]} and {INSIDE[1]}, trimmed (another scale than above)")
    for prompt in PROMPTS:
        values = inside_measure(used, prompt, TRIMMED)
        print(f"  {prompt:<8} " + "; ".join(f"{where} {x.mean():+.2f}, p {grouped_p(x, hidden):.4f}"
                                            for where, x in zip(("last word", "other words"), values)))

    # --- Questions where trimming takes out little: there the two scores should agree ---
    small = np.array([part_taken_out(r) for r in used]) < SMALL_CUT
    print(f"\nquestions where the part taken out is under {SMALL_CUT:.0%} as long as the change: {small.sum()} (no verdict)")
    if small.any():
        for version in (TRIMMED, WHOLE):
            asked, other = (d_measure(used, p, "b", version)[small].mean() for p in ("ASKED", "OTHER"))
            print(f"  {version:<8} ASKED {asked:+.2f}, OTHER {other:+.2f}, share {other / asked:.0%}")

    # --- The rule, once for the trimmed and once for the whole swaps ---
    results = {}
    for version in (TRIMMED, WHOLE):
        table = {p: d_measure(used, p, "b", version) for p in PROMPTS}
        table["a in OTHER"] = d_measure(used, "OTHER", "a", version)
        if version == TRIMMED:
            table["inside, last word"], table["inside, other words"] = inside_measure(used, "OTHER", TRIMMED)
        print(f"\n{version} swaps")
        for name, x in (("D(ASKED)", table["ASKED"]), ("D(a) in OTHER", table["a in OTHER"]), ("D(OTHER)", table["OTHER"]),
                        ("ASKED minus OTHER", table["ASKED"] - table["OTHER"]), ("D(NEUTRAL)", table["NEUTRAL"])):
            print(f"  {name:<18} {x.mean():+.2f}, p {grouped_p(x, hidden):.4f}")
        results[version] = apply_rule(table, hidden, kinds, like)
        print(f"  {with_share(*results[version])}")
    print(f"\nRULE: {join_verdicts(results[TRIMMED], results[WHOLE])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["qwen4"], default="qwen4")
    parser.add_argument("--limit", type=int, help="a quick try on N questions that do not count (needs --tag)")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--tag", default="", help="extra name for the results file")
    parser.add_argument("--summary", action="store_true", help="only print the totals, if all is done")
    args = parser.parse_args()
    if args.limit and not args.tag:
        parser.error("--limit needs a --tag, so that the quick try has its own file")
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    normal_rows = Trials(f"two_step_normal_{args.model}").rows
    if "(counted)" not in {r["id"] for r in normal_rows}:
        sys.exit("run src/two_step_normal.py first: it makes the list of questions that count")
    trials = Trials(f"asked_or_not_{args.model}" + (f"_{args.tag}" if args.tag else ""))
    if not args.summary:
        preset = play.MODELS[args.model]
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
        run_all(session, play.Lens(preset["pack"]), args, trials, normal_rows)
    summary(trials.rows, bool(args.tag))


if __name__ == "__main__":
    main()
