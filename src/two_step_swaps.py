"""Does a swap in layers 15 to 36 push towards the RIGHT new answer? Our own larger set of questions.

    .venv/Scripts/python src/two_step_swaps.py --model qwen4

Every question has a hidden word and TWO swap words of the same kind, each with its own answer:
France could become Italy or Spain. After the swap to Italy the model should lean to Rome over Madrid,
after the swap to Spain the other way round:
    D = [log p(answer 1) - log p(answer 2) after swap 1  -  the same after swap 2] / 2
The old answer, and any damage both swaps do alike, cancel. What is left is the push to the right one of
two equally suited words.

Questions: the counted list that two_step_normal.py wrote before any edited run. Double strength, prompt
only, never the first token, no neutral text. Runs per question:
    normal                      nothing edited
    swap 1, swap 2              the two swaps                                         -> D-whole
    swap 1 / 2, trimmed         their recorded changes without the J directions of
                                all THREE answers, replayed                           -> D-trimmed
    swap 1, twin                its change with the numbers shuffled, and the same for the trimmed one
    unrelated, whole / trimmed  a swap to a word that has nothing to do with the question (the old measure)

RULE, fixed before the data existed (private_notes/session_log.md, "Large two step set"). In the
sign-flip tests all questions with the same hidden word flip together; the 90% interval draws hidden
words. LOW = overlap under 0.2 (see make_two_step_extra.py).
  RIGHT WORD ACTS   D-whole is above 0, p < 0.01, and above 0 on average in at least three quarters of
                    the kinds with 5 or more questions
  THROUGH THE WORD  two separate roads, p < 0.01 each: (a) D-trimmed is above 0 in all questions,
                    (b) D-whole is above 0 in the LOW questions. Both: "the model goes on from the swapped
                    word". One: "partly shown", and which. (b) passes in full only if D-whole is also
                    above 0, p < 0.01, in the VERY LOW questions (overlap under 0.05, at least 25 of them).
                    Otherwise "a small overlap could still explain it" (or "too few to tell"), and the
                    result is at most "partly shown". If the trim control ended in TRIMMING
                    ITSELF HURTS, a failure of (a) says nothing and (b) decides alone
  SHARE             D-trimmed / D-whole: half or more "mostly through the word", under a third "a small part"
  NOT SHOWN         with the upper end of the 90% interval; "any effect is small" only if that is under 0.8
  CANNOT BE JUDGED  instead of a failure under 80 questions or 40 hidden words, for (b) under 40 LOW ones
Finding 10 is judged by the share of swaps after which the new answer is the top word AND the written text is
that answer with all its digits, mean of both swaps ("like the paper" from 40%).

Nobody looks at the results before the end: the run prints no numbers, and neither does --summary until
all questions are done. --limit N is a quick try on N questions that do NOT count; give it a --tag.
Every question is saved at once in results/report_tests/; run again to continue.
"""

import argparse
import sys
import time
import zlib

import numpy as np

import play
import swap_layer_scan as scan
import trim_control
from english_words import grouped_p
from experiment_tools import (answer_starts, change_sizes, log_probability, only_from, recorded, replay,
                              shorter_text, shuffled_replay, without_words)
from gguf_session import GGUFSession
from list_capacity import word_pools
from report_tests import Trials, one_token
from two_step_normal import LOW, load_items, text_agrees

BAND, SCALE, NEW_WORDS = (15, 36), 2, 6
FEWEST, FEWEST_WORDS, FEWEST_LOW, FEWEST_IN_KIND = 80, 40, 40, 5
VERY_LOW, FEWEST_VERY_LOW = 0.05, 25
SWAPS, TRIMMED = ("swap 1", "swap 2"), ("swap 1, trimmed", "swap 2, trimmed")
VERSIONS = ("swap 1", "swap 2", "swap 1, twin", "swap 1, trimmed", "swap 2, trimmed", "swap 1, trimmed, twin",
            "unrelated", "unrelated, trimmed")
SIDES = ("old", "1", "2")               # the three answers


# ---- One question ----

def measured(session, run, starts, texts):
    """log p of the three answers, the top word, which answer it starts, and which answer the text gives."""
    top, cut_off = int(np.argmax(run.first_logits)), len(run.new_tokens) == NEW_WORDS
    given = next((s for s in SIDES if top in starts[s] and text_agrees(run.text, texts[s], cut_off)), None)
    return {"log p": {side: round(log_probability(run.first_logits, starts[side]), 4) for side in SIDES},
            "top word": session.piece(top), "on top": next((s for s in SIDES if top in starts[s]), None), "gives": given, "text": run.text}


def ask(session, lens, item, prompt, pool):
    """prompt: from the normal run (a bare space may have joined it)."""
    texts = {side: item[key] for side, key in zip(SIDES, ("answer", "answer 1", "answer 2"))}
    starts = {side: answer_starts(session, text) for side, text in texts.items()}
    answers = sorted({t for group in starts.values() for t in group})
    seed = zlib.crc32(item["name"].encode())
    # unrelated_word leaves out every word of these four texts and of the prompt
    unrelated = scan.unrelated_word(session, {"prompt": prompt, "intermediate": item["hidden"], "answer": item["answer"],
                                              "swap_to": f"{item['word 1']} {item['word 2']}",
                                              "swap_answer": f"{item['answer 1']} {item['answer 2']}"}, pool, seed)
    hidden, word_1, word_2, other = (one_token(session, " " + w)
                                     for w in (item["hidden"], item["word 1"], item["word 2"], unrelated))
    layers = [l for l in lens.layers if BAND[0] <= l <= BAND[1]]
    words = trim_control.ExactDirections(lens, layers, [hidden, word_1, word_2, other, *answers])

    clean = session.run(prompt, NEW_WORDS)
    row = {"id": item["name"], **{k: item[k] for k in ("kind", "hidden", "overlap")}, "prompt": prompt,
           "answers": [item["answer"], item["answer 1"], item["answer 2"]],
           "swap words": [item["word 1"], item["word 2"]], "unrelated word": unrelated,
           "clean": measured(session, clean, starts, texts), "versions": {}}

    def run(name, edits, changes):
        """Run and save one version. changes: what it adds to h (filled in during the run for a real swap)."""
        result = session.run(prompt, NEW_WORDS, edits=recorded(edits, changes), edit_new_tokens=False)
        row["versions"][name] = {**measured(session, result, starts, texts), "change": change_sizes(changes)}

    for name, target in ((*SWAPS[:1], word_1), (*SWAPS[1:], word_2), ("unrelated", other)):
        whole = {}
        run(name, only_from(play.swap_edits(words, hidden, target, layers, clean.residuals, SCALE), 1), whole)
        trimmed = without_words(words, whole, answers)
        run(f"{name}, trimmed", replay(trimmed), {})
        if name == "swap 1":
            run("swap 1, twin", shuffled_replay(whole, session.n_streams, seed), {})
            run("swap 1, trimmed, twin", shuffled_replay(trimmed, session.n_streams, seed), {})
    return row


# ---- Running ----

def run_all(session, lens, args, trials, normal_rows):
    items, normal = {i["name"]: i for i in load_items()}, {r["id"]: r for r in normal_rows}
    counted = normal["(counted)"]["names"]
    # a quick try never touches a question that counts
    names = counted if not args.limit else [n for n in items if n in normal and n not in set(counted)][:args.limit]
    trials.check_settings({"model": args.model, "band": BAND, "scale": SCALE, "new words": NEW_WORDS,
                           "questions": names, "n_ctx": args.n_ctx, "repack": False})
    pool = word_pools(session)["concepts"]
    for number, name in enumerate(names, 1):
        if name in trials.done:
            continue
        start = time.time()
        row = ask(session, lens, items[name], normal[name]["prompt"], pool)
        trials.add({**row, "seconds": round(time.time() - start, 1)})
        print(f"done {number} of {len(names)}  ({time.time() - start:.0f}s)")


# ---- Measures ----

def d_measure(rows, versions):
    """D per question, for the pair of versions SWAPS or TRIMMED."""
    lead = lambda row, version: row["versions"][version]["log p"]["1"] - row["versions"][version]["log p"]["2"]
    return np.array([(lead(r, versions[0]) - lead(r, versions[1])) / 2 for r in rows])


def grouped_interval(values, groups, share=0.90, seed=0, tries=10000):
    """Range for the mean if we had drawn other hidden words like these (each with all its questions)."""
    names, group = np.unique(groups, return_inverse=True)
    sums, counts = np.bincount(group, weights=values), np.bincount(group)
    draw = np.random.default_rng(seed).integers(0, len(names), (tries, len(names)))
    means = sums[draw].sum(1) / counts[draw].sum(1)
    return tuple(float(x) for x in np.quantile(means, [(1 - share) / 2, (1 + share) / 2]))


def moved(rows, version, side):
    """Mean change of log p of one answer against the normal run."""
    return np.mean([r["versions"][version]["log p"][side] - r["clean"]["log p"][side] for r in rows])


def trimming_hurts(model):
    """The trim control's verdict: True, False, or None if it is not complete."""
    rows, scan_rows = (Trials(f"{name}_{model}").rows for name in ("trim_control", "swap_layer_scan"))
    used = [r for r in rows if "ranges" in r and "clean" in r]
    if not used or len(used) < len(scan.used_rows(scan_rows, "confirm")):
        return None
    effects = [trim_control.effect(used, scan_rows, scan.BAND, v) for v in ("real", trim_control.A, trim_control.R)]
    return trim_control.judge(*effects)[0] == trim_control.HURTS


# ---- The rule ----

def apply_rule(rows, hurts):
    """{"right word": text, "through the word": text, "numbers": {what: (mean, p, low end, high end, n)}}."""
    hidden, kinds = np.array([r["hidden"].lower() for r in rows]), np.array([r["kind"] for r in rows])
    low, very_low = (np.array([abs(r["overlap"]) < limit for r in rows]) for limit in (LOW, VERY_LOW))
    whole, trimmed = d_measure(rows, SWAPS), d_measure(rows, TRIMMED)

    def test(values, words):
        if not len(values):
            return 0.0, 1.0, 0.0, 0.0, 0
        return float(values.mean()), grouped_p(values, words), *grouped_interval(values, words), len(values)
    numbers = {"D-whole, all questions": test(whole, hidden), "(a) D-trimmed, all questions": test(trimmed, hidden),
               "(b) D-whole, LOW questions": test(whole[low], hidden[low]),
               "    D-whole, VERY LOW questions": test(whole[very_low], hidden[very_low])}
    passed = {what: mean > 0 and p < 0.01 for what, (mean, p, *_) in numbers.items()}
    all_whole, road_a, road_b, b_very_low = passed.values()
    b_in_full, doubt = road_b and b_very_low and very_low.sum() >= FEWEST_VERY_LOW, (
        "there are too few VERY LOW questions to tell whether a small overlap explains it"
        if very_low.sum() < FEWEST_VERY_LOW else "a small overlap could still explain it")
    enough = len(rows) >= FEWEST and len(set(hidden)) >= FEWEST_WORDS

    # --- Does the right word act, and in most kinds? ---
    means = [whole[kinds == k].mean() for k in dict.fromkeys(kinds) if (kinds == k).sum() >= FEWEST_IN_KIND]
    above = sum(m > 0 for m in means)
    in_kinds = f"above 0 in {above} of {len(means)} kinds with {FEWEST_IN_KIND} or more questions"
    acts = all_whole and bool(means) and above >= 0.75 * len(means)
    high_end = numbers["D-whole, all questions"][3]
    if acts:
        right_word = f"RIGHT WORD ACTS ({in_kinds})"
    elif not enough:
        right_word = f"CANNOT BE JUDGED: too few questions or hidden words ({in_kinds})"
    else:
        right_word = (f"NOT SHOWN ({in_kinds}); 90% interval ends at {high_end:+.2f}"
                      + (", so any effect is small" if high_end < 0.8 else ""))

    # --- Through the word: two roads ---
    b_judged = road_b or (enough and low.sum() >= FEWEST_LOW)
    a_judged = road_a or (enough and not hurts)
    if not acts:
        through = "no claim, as the right word is not shown to act"
    elif road_b and not b_in_full and (road_a or hurts):
        through = f"PARTLY SHOWN: road b passes{' and road a' if road_a else ''}, but for road b {doubt}"
    elif road_a and road_b or (hurts and road_b):
        through = "THROUGH THE WORD: the model goes on from the swapped word" + (
            "" if road_a else " (by road b alone, as trimming itself hurts)")
    elif road_a or road_b:
        failed, judged = ("b", b_judged) if road_a else ("a", a_judged)
        through = (f"PARTLY SHOWN: only road {'a, without the answer part' if road_a else 'b, the LOW questions'}; road {failed} "
                   + ("failed" if judged else "cannot be judged")
                   + (f"; for road b {doubt}" if road_b and not b_in_full else ""))
    elif not b_judged or (not a_judged and not hurts):
        through = "CANNOT BE JUDGED"
    else:
        through = "NOT SHOWN" + (" (by road b alone, as trimming itself hurts)" if hurts else "")
    if acts:
        share = trimmed.mean() / whole.mean()
        through += f". Share left without the answer part: {share:.0%}, " + (
            "mostly through the word" if share >= 0.5 else "a small part" if share < 1 / 3 else "between a third and half")
    return {"right word": right_word, "through the word": through, "numbers": numbers}


# ---- Totals ----

def summary(rows, normal_rows, hurts, is_try):
    used = [r for r in rows if "versions" in r]
    settings = next((r for r in rows if r["id"] == "(settings)"), None)
    if not used:
        return
    if len(used) < len(settings["questions"]):
        print(f"{len(used)} of {len(settings['questions'])} questions done. Results are shown when all are done.")
        return
    normal = {r["id"]: r for r in normal_rows}
    gap = max(abs(r["clean"]["log p"]["old"] - normal[r["id"]]["log p answer"]) for r in used)
    print(f"\n{len(used)} questions, {len({r['hidden'].lower() for r in used})} hidden words, "
          f"{sum(abs(r['overlap']) < LOW for r in used)} LOW. Normal runs against the first asking: largest difference {gap:.4f}"
          + ("" if gap < 0.01 else "  (NOT the same: find out why)"))
    print(f"\n{'mean change of log p for':<24}{'old answer':>12}{'answer 1':>10}{'answer 2':>10}{'gives: old':>13}{'1':>6}{'2':>6}{'size':>8}")
    size = lambda r, v: np.linalg.norm(list(r["versions"][v]["change"].values()))
    for v in VERSIONS:
        top = [np.mean([r["versions"][v]["gives"] == side for r in used]) for side in SIDES]
        print(f"{v:<24}{moved(used, v, 'old'):>+12.2f}{moved(used, v, '1'):>+10.2f}{moved(used, v, '2'):>+10.2f}"
              f"{top[0]:>13.0%}{top[1]:>6.0%}{top[2]:>6.0%}{np.median([size(r, v) for r in used]):>8.1f}")
    shorter = np.median([1 - size(r, t) / size(r, s) for r in used for s, t in zip(SWAPS, TRIMMED)])
    print(f"trimmed: the change became {shorter_text(shorter)}")

    print(f"\n{'kind':<17}{'questions':>10}{'LOW':>5}{'D-whole':>9}{'D-trimmed':>11}")
    for kind in dict.fromkeys(r["kind"] for r in used):
        group = [r for r in used if r["kind"] == kind]
        print(f"{kind:<17}{len(group):>10}{sum(abs(r['overlap']) < LOW for r in group):>5}"
              f"{d_measure(group, SWAPS).mean():>+9.2f}{d_measure(group, TRIMMED).mean():>+11.2f}")

    # --- Does D grow with the overlap? A push on the answer itself would ---
    print("\noverlap of words and answers     questions   mean D-whole   mean D-trimmed")
    edges = [0, VERY_LOW, LOW, 0.4, 1.01]
    for start, end in zip(edges, edges[1:]):
        group = [r for r in used if start <= abs(r["overlap"]) < end]
        if group:
            print(f"{start:.2f} to {min(end, 1):.2f}{len(group):>29}{d_measure(group, SWAPS).mean():>+15.2f}{d_measure(group, TRIMMED).mean():>+17.2f}")

    # --- The old measure, beside the rule ---
    score = lambda r, v: r["versions"][v]["log p"]["1"] - r["versions"][v]["log p"]["old"]
    alone = lambda r, v: r["versions"][v]["log p"]["1"]
    words = [r["hidden"].lower() for r in used]
    print("\nthe old measure: swap 1 against the unrelated word (no verdict)")
    for ours, theirs in (("swap 1", "unrelated"), ("swap 1, trimmed", "unrelated, trimmed")):
        gaps = [np.array([f(r, ours) - f(r, theirs) for r in used]) for f in (score, alone)]
        print(f"  {ours:<16} score {gaps[0].mean():+.2f}, p {grouped_p(gaps[0], words):.4f}; "
              f"log p(answer 1) alone {gaps[1].mean():+.2f}, p {grouped_p(gaps[1], words):.4f}")
    if is_try:
        print("\nA quick try on questions that do not count: no rule.")
        return

    results = apply_rule(used, bool(hurts))
    print()
    for what, (mean, p, low_end, high_end, n) in results["numbers"].items():
        print(f"  {what:<30} {mean:+.2f}, p {p:.4f}, 90% interval {low_end:+.2f} to {high_end:+.2f}, {n} questions")
    print("  trim control: " + {True: "trimming itself hurts", False: "does not say that trimming itself hurts",
                                None: "not complete, so road (a) is read as if trimming were harmless"}[hurts])
    print(f"RULE: {results['right word']}\n      {results['through the word']}")
    top = np.mean([r["versions"][s]["gives"] == side for r in used for s, side in zip(SWAPS, ("1", "2"))])
    print(f"finding 10: the model gives the whole new answer after {top:.0%} of the swaps: "
          + ("like the paper" if top >= 0.40 else 'do not say "like the paper"'))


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
    trials = Trials(f"two_step_swaps_{args.model}" + (f"_{args.tag}" if args.tag else ""))
    if not args.summary:
        preset = play.MODELS[args.model]
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
        run_all(session, play.Lens(preset["pack"]), args, trials, normal_rows)
    summary(trials.rows, normal_rows, trimming_hurts(args.model), bool(args.tag))


if __name__ == "__main__":
    main()
