"""Follow-up to the layer scan: from which layers does the swapped word itself act?

    .venv/Scripts/python src/where_it_acts.py --model qwen4

A swap late in the model may work only because it pushes the answer word directly. So here every one of
the scan's 8 windows is also tested with the answer part taken out of the swap's change.

Taking the answer out is not enough: the smaller change still takes the old word ("France") away, and
that alone can lower the old answer. So a second control swaps to an UNRELATED word, also with the
answer part taken out. It takes the same old word away, but puts in a word that does not belong here.

Questions and settings: the confirm half of swap_layer_scan.py, double strength, prompt only, never
"Fact". The runs are made by the scan's own function, so shared rows must be the same: the summary
checks that. Per window:
    real                       the swap (needed only to record its change)
    answer removed             that change without its part along the lens directions of both answers
    answer removed, shuffled   the shuffled twin of that smaller change
and in the windows of the rule, the scan's winner 28-35 and the band 15-36:
    unrelated                  the swap to the scan's unrelated word (needed to record its change)
    unrelated, answer removed  that change without its part along the same two answers
Score = change in log p(new answer) - log p(old answer). Per question and window:
    W  = score of answer removed minus score of its shuffled twin
    W2 = score of answer removed minus score of unrelated, answer removed

Groups of windows, fixed before the run:  EARLY 4-11,  MIDDLE mean of 16-23 and 20-27,  LATE 31-38.

RULE (private_notes/session_log.md, "Follow-up to the layer scan" and "Taking the old word out is not
the same as acting through the new one"), paired sign-flip tests, p < 0.01 each:
  MIDDLE ACTS     W and W2 of MIDDLE are above 0, and answer removed also beats the trimmed unrelated
                  swap in log p(new) alone
                  If only W holds: "taking the old word out acts there; the new word is not shown to"
  HUMP            MIDDLE ACTS, and MIDDLE is above EARLY and above LATE, for W and for W2
  LATE STRONGER   LATE is above MIDDLE, for W and for W2: "the swap acts mostly near the output"
  Neither         "acts from the middle on, no hump shown" if MIDDLE ACTS, otherwise NOT SHOWN
  If a change became more than 25% shorter without the answers (median), a failure there cannot be
  judged. For LATE: then neither HUMP nor LATE STRONGER can be claimed.
  Fewer than 15 usable questions: CANNOT BE JUDGED.
  REASONS ON, for the scan's winner and for the band, joined with the scan's rows: answer removed beats
  its shuffled twin in the score, and the trimmed unrelated swap in the score and in log p(new) alone.
Limits: an edit in the middle is still there in the late layers, so MIDDLE ACTS alone does not show that
the middle layers use it. W compares the same swap, not pushes of the same size.

Every question is saved at once in results/report_tests/; run again to continue, --summary to
only print the totals.
"""

import argparse
import sys
import time
from functools import lru_cache

import numpy as np

import play
import swap_layer_scan as scan
from experiment_tools import MOST_REMOVED, sign_flip_p, taken_out
from gguf_session import GGUFSession
from list_capacity import word_pools
from prefix_test import load_questions
from report_tests import Trials

VERSIONS = ("real", "answer removed", "answer removed, shuffled")
TWIN, TRIMMED = "answer removed, shuffled", "unrelated, answer removed"        # the two controls
NEW_WORD = ("unrelated", TRIMMED)
EARLY, MIDDLE, LATE = ("4-11",), ("16-23", "20-27"), ("31-38",)
WINNER = "28-35"                        # chosen by the scan on the other half of the questions
WITH_NEW_WORD = EARLY + MIDDLE + LATE + (WINNER,)
PLAN = {name: VERSIONS + (NEW_WORD if name in WITH_NEW_WORD else ()) for name in scan.WINDOWS}
PLAN[scan.BAND] = NEW_WORD              # the scan has the other versions of the band


# ---- Running ----

class SessionWithSizes:
    """The model session, which also remembers how long h is in the latest run without edits."""

    def __init__(self, session):
        self.session, self.size_of_h = session, {}

    def __getattr__(self, name):            # everything else comes from the real session
        return getattr(self.session, name)

    def run(self, prompt, new_words=0, edits=None, **more):
        result = self.session.run(prompt, new_words, edits=edits, **more)
        if not edits:
            self.size_of_h = {str(l): round(float(np.linalg.norm(h[1:])), 2) for l, h in result.residuals.items()}
        return result


def run_all(session, lens, args, trials):
    trials.check_settings({"model": args.model, "ranges": scan.RANGES, "plan": PLAN, "scale": scan.SCALE,
                           "new words": scan.NEW_WORDS, "n_ctx": args.n_ctx, "repack": False})
    lens.concept = lru_cache(maxsize=1000)(lens.concept)
    words = word_pools(session)["concepts"]         # the scan's pool, so the same unrelated words
    session, counted = SessionWithSizes(session), 0
    for number, question in enumerate(load_questions()):
        if number % 2 == 0:                 # the scan's choosing half
            continue
        if args.limit and counted >= args.limit:
            break
        if question["name"] not in trials.done:
            start = time.time()
            row = scan.ask(session, lens, question, number, PLAN, words, False)
            if "skip" not in row:
                row["size of h"] = session.size_of_h
            row["seconds"] = round(time.time() - start, 1)
            trials.add(row)
            note = row.get("skip") or "W " + ", ".join(f"{n} {effect([row], [n])[0]:+.1f}" for n in scan.WINDOWS)
            print(f"{number:>3} {question['name']:<34} {note}  ({row['seconds']:.0f}s)")
        counted += "skip" not in next(r for r in trials.rows if r["id"] == question["name"])


# ---- Measures ----

def effect(rows, windows, control=TWIN, only_new=False):
    """W per question (W2 with the control TRIMMED), averaged over the windows of a group."""
    return np.mean([scan.gain(rows, n, "answer removed", control, only_new) for n in windows], axis=0)


def shorter(rows, name, whole="real", trimmed="answer removed"):
    """How much shorter a change became without its answer part (median over questions)."""
    size = lambda r, version: np.linalg.norm(list(r["ranges"][name][version]["change"].values()))
    return float(np.median([1 - size(r, trimmed) / size(r, whole) for r in rows]))


def share_of_h(row, name, version="answer removed"):
    """Length of the change as a share of h, averaged over the window's layers."""
    change = row["ranges"][name][version]["change"]
    return float(np.mean([size / row["size of h"][layer] for layer, size in change.items()]))


def test(differences):
    """(mean, p, is it clearly above 0?)."""
    mean, p = float(differences.mean()), sign_flip_p(differences)
    return mean, p, mean > 0 and p < 0.01


def apply_rule(rows):
    """(verdict, the comparisons as {what: (mean, p, clearly above 0)})."""
    results = {}
    for measure, control in (("W", TWIN), ("W2", TRIMMED)):
        early, middle, late = (effect(rows, group, control) for group in (EARLY, MIDDLE, LATE))
        results |= {f"{measure}: MIDDLE above 0": test(middle), f"{measure}: MIDDLE above EARLY": test(middle - early),
                    f"{measure}: MIDDLE above LATE": test(middle - late), f"{measure}: LATE above MIDDLE": test(late - middle)}
    results["log p(new) alone: MIDDLE above the trimmed unrelated swap"] = test(effect(rows, MIDDLE, TRIMMED, True))

    clear = {what: result[2] for what, result in results.items()}
    both = lambda what: clear[f"W: {what}"] and clear[f"W2: {what}"]
    acts = both("MIDDLE above 0") and clear["log p(new) alone: MIDDLE above the trimmed unrelated swap"]
    late_judged = shorter(rows, LATE[0]) <= MOST_REMOVED
    middle_judged = max(shorter(rows, name) for name in MIDDLE) <= MOST_REMOVED

    # --- What the middle does, in words ---
    if acts:
        middle_says = "MIDDLE ACTS"
    elif clear["W: MIDDLE above 0"]:
        middle_says = "in the middle, taking the old word out acts there; the new word is not shown to"
    else:
        middle_says = "NOT SHOWN"
    if not acts and not middle_judged:
        middle_says += " (cannot be judged: the change became too short)"

    if not late_judged:
        verdict = (middle_says + (", and it is above EARLY" if acts and both("MIDDLE above EARLY") else "")
                   + "; LATE cannot be judged")
    elif acts and both("MIDDLE above EARLY") and both("MIDDLE above LATE"):
        verdict = "HUMP: the middle windows act more than the early and the late one"
    elif both("LATE above MIDDLE"):
        verdict = "LATE STRONGER: the swap acts mostly near the output" + (
            "; it also acts from the middle, but no hump" if acts else
            "; " + middle_says if clear["W: MIDDLE above 0"] else "")
    else:
        verdict = "acts from the middle on, no hump shown" if acts else middle_says
    return verdict, results


def reasons_on(rows, scan_rows, name):
    """(number of questions, verdict, tests) for one range, with the scan's runs beside ours."""
    theirs = {r["id"]: r for r in scan.used_rows(scan_rows, "confirm")}
    joined = [{**r, "ranges": {name: {**theirs[r["id"]]["ranges"][name], **r["ranges"][name]}}}
              for r in rows if r["id"] in theirs]
    if len(joined) < scan.FEWEST:
        return len(joined), "CANNOT BE JUDGED: too few questions that both files have", {}
    results = {"above its shuffled twin, score": test(effect(joined, [name])),
               "above the trimmed unrelated swap, score": test(effect(joined, [name], TRIMMED)),
               "above the trimmed unrelated swap, log p(new) alone": test(effect(joined, [name], TRIMMED, True))}
    if all(clear for *_, clear in results.values()):
        verdict = "REASONS ON: works through the new word, without the answer part"
    elif shorter(joined, name) > MOST_REMOVED:
        verdict = "whether it reasons on cannot be judged: the change became too short"
    elif results["above its shuffled twin, score"][2]:
        verdict = "taking the old word out acts; the new word is not shown to"
    else:
        verdict = "may only push the answer itself"
    return len(joined), verdict, results


# ---- Totals ----

def compare_with_scan(rows, scan_rows):
    """Largest difference in log p between our rows and the scan's, over all versions both have."""
    theirs, gaps = {r["id"]: r for r in scan_rows if r.get("half") == "confirm" and "skip" not in r}, []
    for row in rows:
        other = theirs.get(row["id"])
        if not other:
            continue
        pairs = [(row["clean"], other["clean"])]
        pairs += [(runs[v], other["ranges"][n][v]) for n, runs in row["ranges"].items() for v in runs
                  if v in other["ranges"].get(n, {})]
        gaps += [abs(a[k] - b[k]) for a, b in pairs for k in ("log p new", "log p old")]
    return (len(gaps) // 2, max(gaps)) if gaps else (0, None)


def summary(rows, scan_rows):
    used, skips = scan.used_rows(rows, "confirm"), [r["skip"] for r in rows if "skip" in r]
    print(f"\n{len(used)} questions counted; skipped: "
          + (", ".join(f"{skips.count(s)} {s}" for s in dict.fromkeys(skips)) or "none"))
    if not used:
        return
    shared, gap = compare_with_scan(used, scan_rows)
    print("check against the scan: no shared rows yet" if not shared else
          f"check against the scan: {shared} shared runs, largest difference in log p {gap:.4f} "
          + ("(the same)" if gap < 0.01 else "(NOT the same: find out why before using these numbers)"))

    print("\ntaken out = how long the part taken out is as a share of the change")
    print(f"{'':<9}{'real':>8}{'removed':>9}{'twin':>8}{'W':>8}{'shorter':>9}{'taken out':>11}{'share of h':>12}{'W per 1% of h':>15}"
          "   replies with new answer / only the swapped-in word: real, removed")
    for name in scan.WINDOWS:
        means = [np.mean([scan.score(r, name, v) for r in used]) for v in VERSIONS]
        w, share = effect(used, [name]), np.array([share_of_h(r, name) for r in used])
        words = ["{} / {}".format(*scan.replies(used, name, v)) for v in VERSIONS[:2]]
        print(f"{name:<9}{means[0]:>+8.2f}{means[1]:>+9.2f}{means[2]:>+8.2f}{w.mean():>+8.2f}"
              f"{shorter(used, name):>9.0%}{taken_out(shorter(used, name)):>11.0%}{np.median(share):>12.1%}"
              f"{np.mean(w / np.maximum(100 * share, 1e-9)):>+15.2f}   {words[0]}, {words[1]}")

    # --- The second control: the old word out, an unrelated word in, no answer part ---
    print("\nunrelated, answer removed (W2 = answer removed minus this one)")
    print(f"{'':<9}{'score':>8}{'log p(new)':>12}{'W2':>8}{'W2 in log p(new)':>18}{'shorter':>9}{'taken out':>11}{'share of h':>12}")
    for name in PLAN:
        if TRIMMED not in PLAN[name]:
            continue
        score, new = (np.mean([scan.score(r, name, TRIMMED, only_new) for r in used]) for only_new in (False, True))
        has_both = "answer removed" in PLAN[name]           # for the band they are below, with the scan's runs
        w2 = [f"{effect(used, [name], TRIMMED, only_new).mean():+.2f}" if has_both else "-" for only_new in (False, True)]
        print(f"{name:<9}{score:>+8.2f}{new:>+12.2f}{w2[0]:>8}{w2[1]:>18}{shorter(used, name, *NEW_WORD):>9.0%}"
              f"{taken_out(shorter(used, name, *NEW_WORD)):>11.0%}"
              f"{np.median([share_of_h(r, name, TRIMMED) for r in used]):>12.1%}")

    # --- The rule ---
    missing = "" if len(used) + len(skips) == 45 else "  (not final: questions are missing)"
    show = lambda results: [print(f"  {what}: {mean:+.2f}, p {p:.4f}  {'yes' if clear else 'no'}")
                            for what, (mean, p, clear) in results.items()]
    print()
    if len(used) < scan.FEWEST:
        print(f"RULE: CANNOT BE JUDGED, only {len(used)} usable questions" + missing)
        return
    verdict, results = apply_rule(used)
    show(results)
    print(f"RULE: {verdict}" + missing)

    # --- The scan's open line: does the swap work through the new word? ---
    choice = next((r["winner"] for r in scan_rows if r["id"] == "(choice)"), None)
    if choice != WINNER:
        print(f"\nREASONS ON is left out: the scan's winner is {choice}, not {WINNER}")
        return
    for name in (WINNER, scan.BAND):
        count, verdict, results = reasons_on(used, scan_rows, name)
        print(f"\n{name}, answer removed, {count} questions")
        show(results)
        print(f"RULE ({name}): {verdict}" + missing)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["qwen4"], default="qwen4")
    parser.add_argument("--limit", type=int, help="stop after this many counted questions (a quick try)")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--tag", default="", help="extra name for the results file")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials = Trials(f"where_it_acts_{args.model}" + (f"_{args.tag}" if args.tag else ""))
    if not args.summary:
        preset = play.MODELS[args.model]
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
        run_all(session, play.Lens(preset["pack"]), args, trials)
    summary(trials.rows, Trials(f"swap_layer_scan_{args.model}").rows)


if __name__ == "__main__":
    main()
