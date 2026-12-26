"""Finding 14: does the hidden middle step act in earlier layers than the answer?

    .venv/Scripts/python src/middle_before_answer.py

"Nach fuenf kommt" is answered with "sechs", on the way through "six". We swap either the English word (the
middle step) or the foreign answer itself, in six windows of layers, and ask where each swap works.
Questions: the 21 counted ones of english_words.py (that test must have been run). Edits: double strength,
whole prompt but the first token, target amounts from the normal run.
    middle     old English word <-> new English word
    answer, whole word     " sechs" <-> " vier", whole words with a space, like the English ones
    answer, first token    the model's own answer token <-> first token of the new answer in the same spelling.
                           Often a mere piece ("h" for huit), and spelling is late by nature: never alone
    middle, answer part removed    the first change without its part along those four answer tokens
    twins of the first three at layers 31 to 34 only

    G = change of log p(new answer) - log p(old answer) against the normal run
    depth of an edit = mean of the windows' middle layers, weighted by G (G below 0 counts as 0)

RULE, fixed before any run (private_notes/session_log.md, "Finding 14"). Tests go by unordered word pair.
Worked out against each answer swap by itself:
  A question counts if both edits have a G of at least 1 in some window.
  CANNOT BE JUDGED   under 12 questions or 6 pairs, or an edit does not beat its twin at 31 to 34 (p < 0.05)
  REPLICATES         the answer acts at least 2 layers deeper, p < 0.01, the middle step is earlier in at least two
                     thirds of the questions, and without the answer part it still is (2 layers, p < 0.05)
  PARTLY             the middle step is earlier (p < 0.05), but another line is missed
                     (the line without the answer part needs 12 questions and 6 pairs with a depth)
  FAILED             anything else
Together, in this order: CANNOT BE JUDGED if the whole word swap cannot be judged; FAILED if either one failed;
REPLICATES if both replicate; else PARTLY.
A swap can only exchange what is there: an early answer swap is small because the answer is not there yet.
So say "the middle step is there and can be used earlier than the answer", never "the model stops using it".

Every question is saved at once; run again to continue. --smoke: one question that does not count.
"""

import argparse
import sys
import time
import zlib

import numpy as np

import play
from english_words import WordDirections, grouped_p
from experiment_tools import answer_starts, change_sizes, only_from, recorded, replay, shuffled_replay, without_words
from gguf_session import GGUFSession
from one_layer_swap import load_rows, pair_of, questions
from prefix_test import measured
from report_tests import Trials, one_token

WINDOWS = tuple((first, first + 3) for first in range(15, 36, 4))
TWIN_WINDOW, STRENGTH, NEW_WORDS = (31, 34), 2, 3
MIDDLE, TRIMMED = "middle", "middle, answer part removed"
ANSWERS = ("answer, whole word", "answer, first token")
EDITS = (MIDDLE, *ANSWERS, TRIMMED)
OFTEN = ("down", "far")                 # 8 of the 21 questions


def new_answer_token(session, item, old):
    """First token of the new answer, spelled as the model spells the old one.

    A capital is copied only if the listed old answer has none: German Tag keeps its own.
    """
    piece, word = session.piece(old), item["new answer"]
    if piece.strip()[:1].isupper() and not item["answer"][:1].isupper():
        word = word[:1].upper() + word[1:]
    return session.tokenize((" " if piece.startswith(" ") else "") + word)[0]


def amounts_apart(words, tokens, change, clean, layer):
    """At a window's first layer a double swap must move both amounts to their goal. Largest error."""
    to_amounts = np.linalg.pinv(np.stack([words.concept(layer, t) for t in tokens], axis=1))
    before, after = clean[layer] @ to_amounts.T, (clean[layer] + change) @ to_amounts.T
    goal = before + STRENGTH * (before[:, ::-1] - before)
    return float(np.abs(after - goal)[1:].max() / np.abs(before).max())


def ask(session, lens, item):
    """All runs of one question, or None if the old and the new answer start with the same token."""
    prompt = item["prompt"]
    clean = session.run(prompt, NEW_WORDS)
    old = int(np.argmax(clean.first_logits))
    new = new_answer_token(session, item, old)
    row = {"id": item["name"], **{k: item[k] for k in ("english", "new english", "answer", "new answer")},
           "answer tokens": [session.piece(old), session.piece(new)]}
    if old == new:
        return {**row, "skipped": "same first token"}
    starts = [answer_starts(session, item[k]) for k in ("new answer", "answer")]
    english = [one_token(session, " " + item[k]) for k in ("english", "new english")]
    whole = [one_token(session, " " + item[k]) for k in ("answer", "new answer")]
    if None in whole:
        return {**row, "skipped": "no whole word form"}
    words = WordDirections(lens, range(WINDOWS[0][0], WINDOWS[-1][1] + 1), [*english, *whole, old, new])
    row |= {"clean": measured(session, clean, *starts), "saved clean": item["clean"], "runs": {}, "amounts apart": 0.0, "first token": 0.0}
    seed, changes = zlib.crc32(item["name"].encode()), {}

    def run(window, version, edits):
        key = f"{window[0]}-{window[1]} {version}"
        changes[key] = {}
        result = session.run(prompt, NEW_WORDS, edits=recorded(edits, changes[key]), edit_new_tokens=False)
        length = np.sqrt(sum((c ** 2).sum() for c in changes[key].values()))
        usual = np.sqrt(sum((clean.residuals[l][1:] ** 2).sum() for l in changes[key]))
        row["runs"][key] = {**measured(session, result, *starts), "length": float(length), "share of h": float(length / usual),
                            "change": change_sizes(changes[key])}
        row["first token"] = max(row["first token"], *(float(np.abs(c[0]).max()) for c in changes[key].values()))
        return changes[key]

    for window in WINDOWS:
        layers = list(range(window[0], window[1] + 1))
        for version, pair in ((MIDDLE, english), (ANSWERS[0], whole), (ANSWERS[1], [old, new])):
            real = run(window, version, only_from(play.swap_edits(words, *pair, layers, clean.residuals, STRENGTH), 1))
            row["amounts apart"] = max(row["amounts apart"], amounts_apart(words, pair, real[layers[0]], clean.residuals, layers[0]))
            if version == MIDDLE:
                run(window, TRIMMED, replay(without_words(words, real, sorted({*whole, old, new}))))
            if window == TWIN_WINDOW:
                run(window, version + " twin", shuffled_replay(real, session.n_streams, seed))
    return row


def run_all(session, lens, args, trials, saved_rows):
    items = questions(saved_rows, args.smoke)
    for number, item in enumerate(items, 1):
        if item["name"] not in trials.done:
            start = time.time()
            trials.add(ask(session, lens, item))
            print(f"{number} of {len(items)} done ({time.time() - start:.0f}s)")


# ---- Summary ----

def G(row, version, window):
    gap = lambda run: run["log p new"] - run["log p old"]
    return gap(row["runs"][f"{window[0]}-{window[1]} {version}"]) - gap(row["clean"])


def gains(rows, version):
    """[questions, windows]"""
    return np.array([[G(r, version, w) for w in WINDOWS] for r in rows]).reshape(-1, len(WINDOWS))


def depth(gain):
    """Mean layer weighted by G; nan if it never works."""
    weights = np.maximum(gain, 0)
    total = weights.sum(1)
    return np.where(total > 0, weights @ [np.mean(w) for w in WINDOWS] / np.where(total > 0, total, 1), np.nan)


def pair_means(rows, values):
    names = [pair_of(r) for r in rows]
    return np.array([np.mean([v for v, n in zip(values, names) if n == name]) for name in dict.fromkeys(names)])


def later(rows, values):
    """(mean difference, p, 90% interval from drawing word pairs again), questions without a depth left out"""
    keep = ~np.isnan(values)
    rows, values = [r for r, k in zip(rows, keep) if k], values[keep]
    if not rows:
        return 0.0, 1.0, (0.0, 0.0)
    names, group = np.unique([pair_of(r) for r in rows], return_inverse=True)
    sums, sizes = np.bincount(group, weights=values), np.bincount(group)
    draws = np.random.default_rng(0).integers(0, len(names), (10000, len(names)))
    interval = np.quantile(sums[draws].sum(1) / sizes[draws].sum(1), [0.05, 0.95])
    return float(values.mean()), grouped_p(values, group), tuple(map(float, interval))


def twin_test(rows, version):
    d = np.array([G(r, version, TWIN_WINDOW) - G(r, version + " twin", TWIN_WINDOW) for r in rows])
    return float(d.mean()), grouped_p(d, [pair_of(r) for r in rows])


def counted_for(rows, answer):
    """The questions in which the middle swap and this answer swap both work somewhere."""
    return [r for r in rows if all((gains([r], v) >= 1).any() for v in (MIDDLE, answer))]


def one_verdict(rows, answer):
    """The rule against one of the two answer swaps. rows: all questions that were run."""
    rows = counted_for(rows, answer)
    if len(rows) < 12 or len({pair_of(r) for r in rows}) < 6:
        return "CANNOT BE JUDGED: too few questions in which both edits work"
    for version in (MIDDLE, answer):
        difference, p = twin_test(rows, version)
        if not (difference > 0 and p < 0.05):
            return f"CANNOT BE JUDGED: the {version} swap does not beat its twin at layers 31 to 34"
    deep = {v: depth(gains(rows, v)) for v in EDITS}
    difference, p, _ = later(rows, deep[answer] - deep[MIDDLE])
    if not (difference > 0 and p < 0.05):
        return "FAILED"
    trimmed, p_trimmed, _ = later(rows, deep[answer] - deep[TRIMMED])
    with_depth = [r for r, d in zip(rows, deep[TRIMMED]) if not np.isnan(d)]
    enough = len(with_depth) >= 12 and len({pair_of(r) for r in with_depth}) >= 6
    empty = np.mean((gains(rows, TRIMMED) < 1).all(1)) > 0.5
    lines = {"at least 2 layers, p < 0.01": difference >= 2 and p < 0.01,
             "earlier in two thirds of the questions": np.mean(deep[answer] > deep[MIDDLE]) >= 2 / 3,
             "also without the answer part": trimmed >= 2 and p_trimmed < 0.05 and enough and not empty}
    if all(lines.values()):
        return "REPLICATES"
    return "PARTLY; missed: " + ", ".join(k for k, ok in lines.items() if not ok) + (
        "\n  say: the early effect may be a push on the answer" if empty else "")


def verdict(rows):
    """Both answer swaps together, naming what each one says."""
    each = {answer: one_verdict(rows, answer) for answer in ANSWERS}
    kinds = [v.split(":")[0].split(";")[0] for v in each.values()]
    if kinds[0] == "CANNOT BE JUDGED":          # never rest on the word pieces alone
        together = "CANNOT BE JUDGED"
        each[ANSWERS[1]] += "\n      (says only that the middle step acts before the spelling)"
    elif "FAILED" in kinds:
        together = "FAILED"
    else:
        together = "REPLICATES" if set(kinds) == {"REPLICATES"} else "PARTLY"
    return together + "".join(f"\n    against {answer}: {v}" for answer, v in each.items())


def summary(rows, total):
    if len(rows) < total:
        print(f"{len(rows)} of {total} questions done; nothing is shown before the run is complete")
        return
    used = [r for r in rows if "runs" in r]
    for r in rows:
        if "skipped" in r:
            print(f"{r['id']} skipped: {r['skipped']}")
    print(f"{len(used)} questions run")
    for answer in ANSWERS:
        counted = counted_for(used, answer)
        if counted:
            print(f"\n=== AGAINST {answer.upper()}: {len(counted)} questions counted, {len({pair_of(r) for r in counted})} word pairs")
            answer_table(counted, answer)
            rest = [r for r in counted if r["english"] not in OFTEN]
            if rest and len(rest) < len(counted):
                print(f"without the {len(counted) - len(rest)} {' / '.join(OFTEN)} questions (no verdict):")
                differences(rest, answer)
    print("\nRULE: " + verdict(used))


def answer_table(counted, answer):
    shown = (MIDDLE, answer, TRIMMED)
    print(f"\n{'mean G at layers':<30}" + "".join(f"{f'{a}-{b}':>9}" for a, b in WINDOWS) + "    depth")
    for v in shown:
        g = gains(counted, v)
        print(f"{v:<30}" + "".join(f"{x:>+9.2f}" for x in g.mean(0)) + f"{np.nanmean(depth(g)):>9.1f}")
    print("length of the change as a share of h, and G for each hundredth of it")
    for v in shown:
        share = np.array([[r["runs"][f"{a}-{b} {v}"]["share of h"] for a, b in WINDOWS] for r in counted])
        print(f"{v:<30}" + "".join(f"{x:>9.1%}" for x in share.mean(0)))
        print(f"{'':<30}" + "".join(f"{x:>+9.2f}" for x in gains(counted, v).mean(0) / share.mean(0) / 100))
    print("new answer on top: " + "; ".join(f"{v} " + " ".join(str(sum(r["runs"][f"{a}-{b} {v}"]["new on top"] for r in counted)) for a, b in WINDOWS) for v in shown))
    for version in (MIDDLE, answer):
        print(f"{version} beyond its twin at 31 to 34: {{:+.2f}}, p {{:.4f}}".format(*twin_test(counted, version)))
    differences(counted, answer)


def differences(counted, answer):
    deep = {v: depth(gains(counted, v)) for v in EDITS}
    for v in (MIDDLE, TRIMMED):
        difference, p, (low, high) = later(counted, deep[answer] - deep[v])
        print(f"answer deeper than {v}: {difference:+.1f} layers ({low:+.1f} to {high:+.1f}), {difference / 40:.0%} of the depth, "
              f"p {p:.4f}, in {np.sum(deep[answer] > deep[v])} of {len(counted)}")


def smoke_report(row):
    apart = max(abs(row["clean"][k] - row["saved clean"][k]) for k in ("log p new", "log p old"))
    lengths = max(abs(row["runs"][f"31-34 {v} twin"]["length"] / row["runs"][f"31-34 {v}"]["length"] - 1) for v in (MIDDLE, *ANSWERS))
    checks = {"normal run as saved": apart < 0.01, "amounts exchanged": row["amounts apart"] < 1e-3,
              "twins as long": lengths < 1e-3, "first token untouched": row["first token"] == 0}
    print(f"answer tokens {row['answer tokens']}, normal run apart {apart:.4f}, amounts apart {row['amounts apart']:.1e}")
    for name, good in checks.items():
        print(f"  {'ok' if good else 'NO'}  {name}")
    return all(checks.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="one question that does not count, with checks")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials, saved_rows = Trials("middle_before_answer_qwen4" + ("_smoke" if args.smoke else "")), load_rows()
    if not args.summary:
        preset = play.MODELS["qwen4"]
        run_all(GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False), play.Lens(preset["pack"]), args, trials, saved_rows)
    if args.smoke:
        sys.exit(0 if smoke_report(next(r for r in trials.rows if "runs" in r)) else 1)
    summary(trials.rows, len(questions(saved_rows)))


if __name__ == "__main__":
    main()
