"""In which layers does swapping the hidden word work best on Qwen 4?

    .venv/Scripts/python src/swap_layer_scan.py --model qwen4 [--prefix]

So far we swapped in layers 15 to 36, the depth range the paper found for Claude. Qwen 4 may keep
its workspace elsewhere. We try smaller windows, choose the best one on half of the two-step
questions, and test only that choice on the other half, which played no part in choosing.

Questions: probe-swap.json in a fixed shuffled order, even places choose, odd places confirm. Used if
both swap words are one token, old and new answer start differently, and the model's top next word
is the right answer (a bare space before digits joins the prompt first).
Edit: exchange the hidden word and the swap word (France -> Italy), prompt only, never "Fact".
Score: change in log p(new answer) - log p(old answer) at the first answer token, all spellings
added up.

CHOOSE    8 windows of 8 layers and the band 15 to 36, at x1 and x2, each real and shuffled (the real
          edit's recorded change with its numbers shuffled). Highest mean of real minus shuffled wins.
          The band's scale is picked the same way.
CONFIRM   only those two settings, each real, shuffled, and swapped to an unrelated word. That word
          is the stricter control, since a shuffled push is not a word at all.

RULE, fixed before any run (private_notes/session_log.md, swap layer scan), confirm half:
  WORKS        the chosen setting beats its shuffled twin and the unrelated word, both in the score
               and in log p(new) alone (paired sign-flip test, p < 0.01 in all four)
  FITS BETTER  WORKS, and real minus shuffled is larger than the band's, p < 0.05
               Otherwise: "works, not shown to be better than Claude's range"
  FAIL         WORKS does not hold
  "Like the paper" only if the new answer becomes the top word in 40% or more.

Every question is saved at once in results/report_tests/; run again to continue, --summary to
only print the totals. The choice is written to the file before the confirm half starts.
"""

import argparse
import sys
import time
import zlib
from functools import lru_cache

import numpy as np

import play
from experiment_tools import (add_prefix, answer_starts, change_sizes, only_from, plain, recorded,
                              run_to_answer, shuffled_replay, sign_flip_p)
from gguf_session import GGUFSession
from list_capacity import word_pools
from prefix_test import check_prefixes, load_questions, measured
from report_tests import Trials, one_token

WINDOWS = [(start, start + 7) for start in (4, 8, 12, 16, 20, 24, 28, 31)]
BAND, SCALES, NEW_WORDS = (15, 36), (1, 2), 3


def setting_name(window, scale):
    return f"{window[0]}-{window[1]} x{scale}"


SETTINGS = {setting_name(w, s): (w, s) for w in WINDOWS + [BAND] for s in SCALES}
BAND_SETTINGS = [setting_name(BAND, s) for s in SCALES]


# ---- One question ----

def unrelated_word(session, question, words, seed):
    """A fixed random everyday word that has nothing to do with this question."""
    own = {plain(w) for k in ("intermediate", "swap_to", "answer", "swap_answer") for w in question[k].split()}
    own |= {plain(w.strip(".,?")) for w in question["prompt"].split()}
    fitting = [w for w in words if plain(w) not in own and one_token(session, " " + w) is not None]
    return fitting[np.random.default_rng(seed).integers(len(fitting))]


def ask(session, lens, question, number, settings, words, use_prefix):
    """The normal run, then every setting as real, shuffled and (if words are given) unrelated."""
    row = {"id": question["name"], "place": number, "half": "confirm" if number % 2 else "choose"}
    src, dst = (one_token(session, " " + question[k]) for k in ("intermediate", "swap_to"))
    if src is None or dst is None:
        return {**row, "skip": "a swap word is not one token"}
    old, new = (answer_starts(session, question[k]) for k in ("answer", "swap_answer"))
    if set(old) & set(new):
        return {**row, "skip": "old and new answer start with the same token"}
    prompt, first = question["prompt"].rstrip(), 0
    if use_prefix:
        prompt, first = add_prefix(session, prompt, number // 2)     # both texts in both halves
    prompt, clean = run_to_answer(session, prompt, NEW_WORDS)
    row.update(prompt=prompt, clean=measured(session, clean, new, old), settings={})
    if int(np.argmax(clean.first_logits)) not in old:
        return {**row, "skip": "not right without an edit"}

    seed = zlib.crc32(question["name"].encode())        # one shuffle per question, for all settings
    if words:
        row["unrelated word"] = unrelated_word(session, question, words, seed)
    for name in settings:
        window, scale = SETTINGS[name]
        layers, changes = list(range(window[0], window[1] + 1)), {}

        def swap_to(token):
            return only_from(play.swap_edits(lens, src, token, layers, clean.residuals, scale), first + 1)

        def run(edits):
            return measured(session, session.run(prompt, NEW_WORDS, edits=edits, edit_new_tokens=False), new, old)

        out = {"real": run(recorded(swap_to(dst), changes))}
        out["shuffled"] = run(shuffled_replay(changes, session.n_streams, seed))
        if words:
            out["unrelated"] = run(swap_to(one_token(session, " " + row["unrelated word"])))
        row["settings"][name] = {**out, "change": change_sizes(changes)}
    return row


# ---- Scores, the choice and the rule ----

def score(row, name, kind, only_new=False):
    """Change in log p(new) - log p(old), or in log p(new) alone, against the normal run."""
    run, clean = row["settings"][name][kind], row["clean"]
    change = run["log p new"] - clean["log p new"]
    return change if only_new else change - (run["log p old"] - clean["log p old"])


def beats(rows, name, control, only_new=False):
    """Per question: how much further the real swap moves the score than the control."""
    return np.array([score(r, name, "real", only_new) - score(r, name, control, only_new) for r in rows])


def choose(rows):
    """(best setting, best scale of the band), both by the mean of real minus shuffled."""
    mean = {name: beats(rows, name, "shuffled").mean() for name in SETTINGS}
    return max(mean, key=mean.get), max(BAND_SETTINGS, key=mean.get)


def apply_rule(rows, chosen, band):
    """Returns (verdict, the tests as (what, mean, p))."""
    tests = [(f"{chosen} against {control}, {'log p(new) alone' if only_new else 'score'}",
              beats(rows, chosen, control, only_new), 0.01)
             for control in ("shuffled", "unrelated") for only_new in (False, True)]
    if chosen != band:
        tests.append((f"{chosen} against the band {band}",
                      beats(rows, chosen, "shuffled") - beats(rows, band, "shuffled"), 0.05))
    results = [(what, d.mean(), sign_flip_p(d), d.mean() > 0 and sign_flip_p(d) < limit)
               for what, d, limit in tests]
    if not all(ok for *_, ok in results[:4]):
        verdict = "FAIL"
    elif len(results) == 5 and results[4][3]:
        verdict = "WORKS and FITS BETTER than Claude's range"
    else:
        verdict = "WORKS, not shown to be better than Claude's range"
    return verdict, results


# ---- Running ----

def used_rows(rows, half):
    return [r for r in rows if r.get("half") == half and "skip" not in r]


def run_all(session, lens, args, trials):
    trials.check_settings({"model": args.model, "settings": list(SETTINGS), "prefix": args.prefix,
                           "n_ctx": args.n_ctx, "repack": False})
    lens.concept = lru_cache(maxsize=300)(lens.concept)     # the same few vectors, many times
    questions = load_questions()
    if args.prefix:
        check_prefixes(session, questions)

    def run_half(half, settings, words, limit):
        for number, question in enumerate(questions):
            if number % 2 != (half == "confirm") or question["name"] in trials.done:
                continue
            if limit and len(used_rows(trials.rows, half)) >= limit:
                return
            start = time.time()
            row = ask(session, lens, question, number, settings, words, args.prefix)
            row["seconds"] = round(time.time() - start, 1)
            trials.add(row)
            note = row.get("skip")
            if not note:
                gains = {name: beats([row], name, "shuffled")[0] for name in settings}
                best = max(gains, key=gains.get)
                note = f"best here: {best} ({gains[best]:+.2f} beyond shuffled)"
            print(f"{half} {number:>3} {question['name']:<34} {note}  ({row['seconds']:.0f}s)")

    run_half("choose", list(SETTINGS), None, args.limit)
    if args.limit:
        return                          # a quick try never makes the choice
    if "(choice)" not in trials.done:
        chosen, band = choose(used_rows(trials.rows, "choose"))
        trials.add({"id": "(choice)", "chosen": chosen, "band": band})
    choice = next(r for r in trials.rows if r["id"] == "(choice)")
    print(f"\nchosen on the first half: {choice['chosen']}; best of the band: {choice['band']}\n")
    settings = list(dict.fromkeys([choice["chosen"], choice["band"]]))
    run_half("confirm", settings, word_pools(session)["concepts"], None)


def summary(rows):
    share = lambda group, name, kind: np.mean([r["settings"][name][kind]["new on top"] for r in group])
    first, second = used_rows(rows, "choose"), used_rows(rows, "confirm")
    skips = [r["skip"] for r in rows if "skip" in r]
    print(f"\n{len(first)} questions to choose, {len(second)} to confirm; skipped: "
          + (", ".join(f"{skips.count(s)} {s}" for s in dict.fromkeys(skips)) or "none"))
    if first:
        print(f"\nCHOOSE{'':<8}{'real':>8}{'shuffled':>10}{'real - shuffled':>17}{'new on top: real':>18}{'shuffled':>10}")
        for name in SETTINGS:
            means = [np.mean([score(r, name, kind) for r in first]) for kind in ("real", "shuffled")]
            print(f"{name:<14}{means[0]:>+8.2f}{means[1]:>+10.2f}{means[0] - means[1]:>+17.2f}"
                  f"{share(first, name, 'real'):>18.0%}{share(first, name, 'shuffled'):>10.0%}")
    choice = next((r for r in rows if r["id"] == "(choice)"), None)
    if not choice or len(second) < 2:
        return
    print(f"\nCONFIRM{'':<7}{'real':>8}{'shuffled':>10}{'unrelated':>11}   new on top: real, shuffled, unrelated")
    for name in dict.fromkeys([choice["chosen"], choice["band"]]):
        kinds = ("real", "shuffled", "unrelated")
        means = [np.mean([score(r, name, kind) for r in second]) for kind in kinds]
        print(f"{name:<14}{means[0]:>+8.2f}{means[1]:>+10.2f}{means[2]:>+11.2f}   "
              + ", ".join(f"{share(second, name, kind):.0%}" for kind in kinds))
    verdict, results = apply_rule(second, choice["chosen"], choice["band"])
    print()
    for what, mean, p, ok in results:
        print(f"  {what}: {mean:+.2f}, p {p:.4f}  {'yes' if ok else 'no'}")
    top = share(second, choice["chosen"], "real")
    seen = sum(r.get("half") == "confirm" for r in rows)
    print(f"RULE: {verdict}. The new answer is on top in {top:.0%}"
          + (", like the paper" if top >= 0.40 and verdict != "FAIL" else ", so not \"like the paper\"")
          + ("" if seen == 45 else "  (not final: questions are missing)"))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=play.MODELS, default="qwen4")
    parser.add_argument("--prefix", action="store_true", help="a neutral text in front of every question")
    parser.add_argument("--limit", type=int, help="stop after this many counted questions of the first half")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--tag", default="", help="extra name for the results file")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials = Trials(f"swap_layer_scan_{args.model}" + ("_prefix" if args.prefix else "")
                    + (f"_{args.tag}" if args.tag else ""))
    if not args.summary:
        preset = play.MODELS[args.model]
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
        run_all(session, play.Lens(preset["pack"]), args, trials)
    summary(trials.rows)


if __name__ == "__main__":
    main()
