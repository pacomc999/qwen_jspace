"""Follow-up to the layer scan: from which layers does the swapped word itself act?

    .venv/Scripts/python src/where_it_acts.py --model qwen4

A swap late in the model may work only because it pushes the answer word directly. So here every one of
the scan's 8 windows is also tested with the answer part taken out of the swap's change.

Questions and settings: the confirm half of swap_layer_scan.py, double strength, prompt only, never
"Fact". The runs are made by the scan's own function, so shared rows must be the same: the summary
checks that. Per window:
    real                       the swap (needed only to record its change)
    answer removed             that change without its part along the lens directions of both answers
    answer removed, shuffled   the shuffled twin of that smaller change
W = score with the answer removed minus the score of its twin, per question and window.
Score = change in log p(new answer) - log p(old answer).

Groups of windows, fixed before the run:  EARLY 4-11,  MIDDLE mean of 16-23 and 20-27,  LATE 31-38.

RULE (private_notes/session_log.md, "Follow-up to the layer scan"), paired sign-flip tests:
  MIDDLE ACTS     W of MIDDLE is above 0, p < 0.01
  HUMP            MIDDLE ACTS, and MIDDLE is above EARLY and above LATE, p < 0.01 each
  LATE STRONGER   LATE is above MIDDLE, p < 0.01: "the swap acts mostly near the output"
  Neither         "acts from the middle on, no hump shown" if MIDDLE ACTS, otherwise NOT SHOWN
  If the LATE change became more than 25% shorter without the answers (median), LATE cannot be judged:
  then neither HUMP nor LATE STRONGER can be claimed.
  Fewer than 15 usable questions: CANNOT BE JUDGED.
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
from experiment_tools import MOST_REMOVED, sign_flip_p
from gguf_session import GGUFSession
from prefix_test import load_questions
from report_tests import Trials

VERSIONS = ("real", "answer removed", "answer removed, shuffled")
PLAN = {name: VERSIONS for name in scan.WINDOWS}
EARLY, MIDDLE, LATE = ("4-11",), ("16-23", "20-27"), ("31-38",)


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
    trials.check_settings({"model": args.model, "ranges": scan.WINDOWS, "scale": scan.SCALE,
                           "new words": scan.NEW_WORDS, "n_ctx": args.n_ctx, "repack": False})
    lens.concept = lru_cache(maxsize=1000)(lens.concept)
    session, counted = SessionWithSizes(session), 0
    for number, question in enumerate(load_questions()):
        if number % 2 == 0:                 # the scan's choosing half
            continue
        if args.limit and counted >= args.limit:
            break
        if question["name"] not in trials.done:
            start = time.time()
            row = scan.ask(session, lens, question, number, PLAN, None, False)
            if "skip" not in row:
                row["size of h"] = session.size_of_h
            row["seconds"] = round(time.time() - start, 1)
            trials.add(row)
            note = row.get("skip") or "W " + ", ".join(f"{n} {effect([row], [n])[0]:+.1f}" for n in PLAN)
            print(f"{number:>3} {question['name']:<34} {note}  ({row['seconds']:.0f}s)")
        counted += "skip" not in next(r for r in trials.rows if r["id"] == question["name"])


# ---- Measures ----

def effect(rows, windows):
    """W per question, averaged over the windows of a group."""
    return np.mean([scan.gain(rows, n, "answer removed", "answer removed, shuffled") for n in windows], axis=0)


def share_of_h(row, name, version="answer removed"):
    """Length of the change as a share of h, averaged over the window's layers."""
    change = row["ranges"][name][version]["change"]
    return float(np.mean([size / row["size of h"][layer] for layer, size in change.items()]))


def apply_rule(rows):
    """(verdict, may LATE be judged?, the comparisons as {what: (mean, p)})."""
    early, middle, late = (effect(rows, group) for group in (EARLY, MIDDLE, LATE))
    test = lambda differences: (float(differences.mean()), sign_flip_p(differences))
    results = {"MIDDLE above 0": test(middle), "MIDDLE above EARLY": test(middle - early),
               "MIDDLE above LATE": test(middle - late)}
    yes = {what: mean > 0 and p < 0.01 for what, (mean, p) in results.items()}
    late_judged = scan.share_removed(rows, LATE[0]) <= MOST_REMOVED
    acts = yes["MIDDLE above 0"]
    late_stronger = results["MIDDLE above LATE"][0] < 0 and results["MIDDLE above LATE"][1] < 0.01

    if not late_judged:
        verdict = ("MIDDLE ACTS" + (", and it is above EARLY" if yes["MIDDLE above EARLY"] else "")
                   if acts else "NOT SHOWN") + "; LATE cannot be judged"
    elif all(yes.values()):
        verdict = "HUMP: the middle windows act more than the early and the late one"
    elif late_stronger:
        verdict = "LATE STRONGER: the swap acts mostly near the output" + (
            "; it also acts from the middle, but no hump" if acts else "")
    else:
        verdict = "acts from the middle on, no hump shown" if acts else "NOT SHOWN"
    return verdict, late_judged, results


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

    print(f"\n{'':<9}{'real':>8}{'removed':>9}{'twin':>8}{'W':>8}{'shorter':>9}{'share of h':>12}{'W per 1% of h':>15}"
          "   replies with new answer / only the swapped-in word: real, removed")
    for name in PLAN:
        means = [np.mean([scan.score(r, name, v) for r in used]) for v in VERSIONS]
        w, share = effect(used, [name]), np.array([share_of_h(r, name) for r in used])
        words = ["{} / {}".format(*scan.replies(used, name, v)) for v in VERSIONS[:2]]
        print(f"{name:<9}{means[0]:>+8.2f}{means[1]:>+9.2f}{means[2]:>+8.2f}{w.mean():>+8.2f}"
              f"{scan.share_removed(used, name):>9.0%}{np.median(share):>12.1%}"
              f"{np.mean(w / np.maximum(100 * share, 1e-9)):>+15.2f}   {words[0]}, {words[1]}")

    # --- The rule ---
    missing = "" if len(used) + len(skips) == 45 else "  (not final: questions are missing)"
    if len(used) < scan.FEWEST:
        print(f"\nRULE: CANNOT BE JUDGED, only {len(used)} usable questions" + missing)
        return
    verdict, late_judged, results = apply_rule(used)
    print()
    for what, (mean, p) in results.items():
        print(f"  {what}: {mean:+.2f}, p {p:.4f}")
    if not late_judged:
        print(f"  the LATE change became {scan.share_removed(used, LATE[0]):.0%} shorter without the answers")
    print(f"RULE: {verdict}" + missing)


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
