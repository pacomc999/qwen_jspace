"""Does it matter that our prompts are so short that the lens was never fitted there?

    .venv/Scripts/python src/prefix_test.py --model qwen4

The lens fit skipped the first 16 positions, but most two-step questions are 16 tokens or shorter.
So we ask each question twice: as it is, and after a neutral text of 24 to 32 tokens. Both times we
swap the hidden word (France -> Italy) at double strength in layers 15 to 36, on the question's own
words. "Fact", the first word, is never edited, nor is the neutral text.

Questions: probe-swap.json, where both swap words are one token and the model's top next word is the
right answer in BOTH versions. If it writes a bare space first (before digits) in either version, the
space joins the question in both.
Control: the real edit's recorded change, replayed with its numbers shuffled (new seed per question).

WRITE score E   change from the version's own normal run in log p(new answer) - log p(old answer),
                real edit minus shuffled twin.          D = E with prefix - E without
READ score      best rank of the hidden word over the question's words (without "Fact") and the
                layers, as log2, normal runs.           R = with prefix - without

RULE, fixed before any run (private_notes/session_log.md, "Prefix test"):
  first          E must be above 0 in one version (sign-flip test, p < 0.01), or the write half
                 CANNOT BE JUDGED
  MATTERS        mean D (or R) differs from 0, two-sided sign-flip test, p < 0.025
  DOES NOT       the whole 90% bootstrap interval of the mean lies within one third of the larger
  MATTER         mean E (for R: within 0.58, a factor 1.5 in rank)
  Both true: "real but too small to matter". Neither: "open".

Every question is saved at once in results/report_tests/; run again to continue, --summary to
only print the totals.
"""

import argparse
import json
import random
import sys
import time
import zlib

import numpy as np

import play
from experiment_tools import (PREFIXES, add_prefix, answer_starts, bootstrap_interval, change_sizes, final_rows,
                              log_probability, only_from, plain, recorded, shuffled_replay, sign_flip_p,
                              token_ranks)
from gguf_session import GGUFSession
from report_tests import PROMPTS, Trials, one_token

BAND, SCALE, NEW_WORDS = (15, 36), 2, 4
VERSIONS = ("plain", "prefix")


def load_questions():
    """The 90 two-step questions, in the same fixed order as swap_eval.py."""
    questions = json.loads((PROMPTS / "probe-swap.json").read_text(encoding="utf-8"))["items"]
    random.Random(0).shuffle(questions)
    return questions


# ---- One question ----

def both_versions(session, prompt, number):
    """{version: (prompt, first position of the question)}."""
    return {"plain": (prompt, 0), "prefix": add_prefix(session, prompt, number)}


def normal_runs(session, prompt, number):
    """Normal runs of both versions; a bare space before the answer joins both prompts."""
    for text in (prompt, prompt + " "):
        versions = both_versions(session, text, number)
        runs = {v: session.run(p, NEW_WORDS) for v, (p, _) in versions.items()}
        top = [session.piece(int(np.argmax(r.first_logits))) for r in runs.values()]
        if " " not in top:
            break
    return versions, runs


def measured(session, run, new, old):
    """What we keep of a run: both answers' log-probability, the top word and the raw text."""
    return {"log p new": round(log_probability(run.first_logits, new), 4),
            "log p old": round(log_probability(run.first_logits, old), 4),
            "top word": session.piece(int(np.argmax(run.first_logits))),
            "new on top": int(np.argmax(run.first_logits)) in new, "text": run.text}


def hidden_word_rank(lens, run, token, layers, first):
    """Best J-lens rank of the hidden word over the layers and the question's words, not "Fact"."""
    positions = np.arange(first + 1, len(run.prompt_tokens))
    rows = final_rows(lens, run.residuals, layers, positions)["J-lens"]
    return int(token_ranks(lens, rows, [token]).min())


def ask(session, lens, question, number, layers):
    """One question in both versions: normal, real swap, shuffled twin."""
    row = {"id": question["name"], "number": number}
    src, dst = (one_token(session, " " + question[k]) for k in ("intermediate", "swap_to"))
    if src is None or dst is None:
        return {**row, "skip": "a swap word is not one token"}
    old, new = (answer_starts(session, question[k]) for k in ("answer", "swap_answer"))
    if set(old) & set(new):
        return {**row, "skip": "old and new answer start with the same token"}
    versions, runs = normal_runs(session, question["prompt"].rstrip(), number)
    row["top words"] = {v: session.piece(int(np.argmax(r.first_logits))) for v, r in runs.items()}
    if not all(int(np.argmax(r.first_logits)) in old for r in runs.values()):
        return {**row, "skip": "not right in both versions"}

    seed = zlib.crc32(question["name"].encode())
    for version, (prompt, first) in versions.items():
        clean = runs.pop(version)
        out = {"prompt": prompt, "first": first, "clean": measured(session, clean, new, old),
               "hidden word rank": hidden_word_rank(lens, clean, src, layers, first)}
        swap = play.swap_edits(lens, src, dst, layers, clean.residuals, SCALE)
        changes = {}
        real = recorded(only_from(swap, first + 1), changes)
        out["real"] = measured(session, session.run(prompt, NEW_WORDS, real, False), new, old)
        twin = shuffled_replay(changes, session.n_streams, seed)
        out["shuffled"] = measured(session, session.run(prompt, NEW_WORDS, twin, False), new, old)
        out["change"] = change_sizes(changes)
        row[version] = out
    return row


def check_prefixes(session, questions):
    """The neutral texts must be the right length and name nothing the questions are about."""
    special = {plain(q[k]) for q in questions for k in ("intermediate", "swap_to", "answer", "swap_answer")}
    for prefix in PREFIXES:
        n = len(session.tokenize(prefix))
        words = {plain(w.strip(".,")) for w in prefix.split()}
        if not 24 <= n <= 32 or not prefix.endswith("\n") or words & special:
            sys.exit(f"this prefix does not fit ({n} tokens, shared words {words & special}): {prefix!r}")


def run_all(session, lens, args, trials):
    layers = [l for l in lens.layers if BAND[0] <= l <= BAND[1]]
    trials.check_settings({"model": args.model, "layers": layers, "scale": SCALE, "n_ctx": args.n_ctx,
                           "repack": False})
    questions = load_questions()
    check_prefixes(session, questions)
    counted = 0
    for number, question in enumerate(questions):
        if args.limit and counted >= args.limit:
            break
        if question["name"] not in trials.done:
            start = time.time()
            row = ask(session, lens, question, number, layers)
            row["seconds"] = round(time.time() - start, 1)
            trials.add(row)
            note = row.get("skip") or (f"E plain {effect(row, 'plain'):+.2f}, with prefix {effect(row, 'prefix'):+.2f}")
            print(f"{number + 1:>3} {question['name']:<34} {note}  ({row['seconds']:.0f}s)")
        counted += "skip" not in next(r for r in trials.rows if r["id"] == question["name"])


# ---- Totals and the rule ----

def effect(row, version):
    """The write score E of one question."""
    gap = lambda kind: row[version][kind]["log p new"] - row[version][kind]["log p old"]
    return gap("real") - gap("shuffled")       # the normal run cancels out


def judge(differences, margin):
    """MATTERS, DOES NOT MATTER, both or neither."""
    p, (low, high) = sign_flip_p(differences), bootstrap_interval(differences)
    differs, inside = p < 0.025, -margin <= low and high <= margin
    word = {(True, False): "MATTERS", (False, True): "DOES NOT MATTER",
            (True, True): "REAL BUT TOO SMALL TO MATTER", (False, False): "OPEN"}[differs, inside]
    return word, p, (low, high)


def summary(rows):
    used = [r for r in rows if "plain" in r]
    skips = [r["skip"] for r in rows if "skip" in r]
    print(f"\n{len(used)} questions counted; skipped: "
          + (", ".join(f"{skips.count(s)} {s}" for s in dict.fromkeys(skips)) or "none"))
    if len(used) < 2:
        return
    e = {v: np.array([effect(r, v) for r in used]) for v in VERSIONS}
    print(f"\n{'':<8}{'normal: old - new':>19}{'mean E':>9}{'p (E = 0)':>11}{'new on top: real':>18}"
          f"{'shuffled':>10}{'hidden word, middle rank':>26}")
    works = False
    for v in VERSIONS:
        p = sign_flip_p(e[v])
        works |= e[v].mean() > 0 and p < 0.01
        gap = np.mean([r[v]["clean"]["log p old"] - r[v]["clean"]["log p new"] for r in used])
        flips = [np.mean([r[v][k]["new on top"] for r in used]) for k in ("real", "shuffled")]
        middle = np.median([r[v]["hidden word rank"] for r in used])
        print(f"{v:<8}{gap:>19.2f}{e[v].mean():>+9.2f}{p:>11.4f}{flips[0]:>18.0%}{flips[1]:>10.0%}{middle:>26.0f}")
    show = lambda name, d, result, margin: print(
        f"{name}: {result[0]}   mean difference {np.mean(d):+.2f}, p {result[1]:.4f}, "
        f"90% interval {result[2][0]:+.2f} to {result[2][1]:+.2f}, margin {margin:.2f}")
    print("\nRULE (positive = more with the prefix; for READ, a higher and so worse rank)")
    d, margin = e["prefix"] - e["plain"], max(x.mean() for x in e.values()) / 3
    if works:
        show("WRITE", d, judge(d, margin), margin)
    else:
        print("WRITE: CANNOT BE JUDGED, the swap does nothing beyond its shuffled twin in either version")
    r = np.array([np.log2(x["prefix"]["hidden word rank"]) - np.log2(x["plain"]["hidden word rank"]) for x in used])
    show("READ ", r, judge(r, 0.58), 0.58)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=play.MODELS, default="qwen4")
    parser.add_argument("--limit", type=int, help="stop after this many counted questions (a quick try)")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--tag", default="", help="extra name for the results file")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials = Trials(f"prefix_test_{args.model}" + (f"_{args.tag}" if args.tag else ""))
    if not args.summary:
        preset = play.MODELS[args.model]
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
        run_all(session, play.Lens(preset["pack"]), args, trials)
    summary(trials.rows)


if __name__ == "__main__":
    main()
