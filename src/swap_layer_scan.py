"""In which layers does swapping the hidden word work best on Qwen 4?

    .venv/Scripts/python src/swap_layer_scan.py --model qwen4

So far we swapped in layers 15 to 36, the depth range the paper found for Claude. Qwen 4 may keep
its workspace elsewhere. We try smaller windows, choose the best one on half of the two-step
questions, and test only that choice on the other half, which played no part in choosing.

Questions: probe-swap.json in a fixed shuffled order, even places choose, odd places confirm. Used if
both swap words are one token, old and new answer start differently, and the model's top next word
is the right answer (a bare space before digits joins the prompt first).
Edit: exchange the hidden word and the swap word (France -> Italy), prompt only, never "Fact".
Score: change in log p(new answer) - log p(old answer) at the first answer token, all spellings
added up.

Double strength everywhere (single strength barely acts on Qwen 4).

Saved beside the score, for no verdict: "predicted push", the lens's own reading of the change at the
last prompt word (new answer minus old answer, per layer). It is what a direct push on the answer
would give. The summary also counts replies with the new answer, and those with only the swapped-in word.

CHOOSE    8 windows of 8 layers, each real and shuffled (the real edit's recorded change with its
          numbers shuffled). Highest mean of real minus shuffled wins. The band 15 to 36 is not in
          the choice: it edits 22 layers and could win just by pushing more.
CONFIRM   the winner; the rival, which is the best window that shares no layer with the winner; and
          the band. Versions:
            real, shuffled             all three
            unrelated                  winner and band: swapped to a word that has nothing to do
                                       with the question. Stricter, as a shuffled push is no word
            answer removed             winner and band: the real edit's recorded change without its
                                       part along the lens directions of the old and new answer
            answer removed, shuffled   the shuffled twin of that smaller change

RULE, fixed before any run (private_notes/session_log.md, swap layer scan and its changes), confirm
half, paired sign-flip tests:
  WORKS        the winner beats its shuffled twin and the unrelated word, both in the score and in
               log p(new) alone, p < 0.01 in all four. Otherwise FAIL
  LOCATED      it beats the rival (real minus shuffled), p < 0.05. Only then "these layers rather
               than those"
  FITS BETTER  it beats the band (real minus shuffled), p < 0.05: 8 layers here do more than 22
  REASONS ON   "answer removed" beats its own shuffled twin in the score, p < 0.01. That alone may come
               from taking the old word out, so whether the model goes on from the new word stays
               open here: where_it_acts.py decides it, with the trimmed unrelated swap as control
               A failure "cannot be judged" if the change became more than 25% shorter (median)
  Fewer than 15 usable questions: CANNOT BE JUDGED.
  "Like the paper" only if the new answer becomes the top word in 40% or more.
--prefix only if the prefix test says WRITE MATTERS in favour of the prefix.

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
from experiment_tools import (MOST_REMOVED, add_prefix, answer_starts, change_sizes, holds_word, only_from, plain,
                              predicted_push, push_directions, recorded, replay, run_to_answer, shorter_text, shuffled_replay, sign_flip_p,
                              without_words)
from gguf_session import GGUFSession
from list_capacity import word_pools
from prefix_test import check_prefixes, load_questions, measured
from report_tests import Trials, one_token

WINDOWS = {f"{start}-{start + 7}": (start, start + 7) for start in (4, 8, 12, 16, 20, 24, 28, 31)}
BAND = "15-36"
RANGES = {**WINDOWS, BAND: (15, 36)}
SCALE, NEW_WORDS, FEWEST = 2, 5, 15
BASIC = ("real", "shuffled")
FULL = BASIC + ("unrelated", "answer removed", "answer removed, shuffled")


# ---- One question ----

def unrelated_word(session, question, words, seed):
    """A fixed random everyday word that has nothing to do with this question."""
    own = {plain(w) for k in ("intermediate", "swap_to", "answer", "swap_answer") for w in question[k].split()}
    own |= {plain(w.strip(".,?")) for w in question["prompt"].split()}
    fitting = [w for w in words if plain(w) not in own and one_token(session, " " + w) is not None]
    return fitting[np.random.default_rng(seed).integers(len(fitting))]


def ask(session, lens, question, number, plan, words, use_prefix):
    """The normal run, then every layer range of the plan: {range: versions to run}."""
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
    row.update(prompt=prompt, clean=measured(session, clean, new, old), ranges={})
    if int(np.argmax(clean.first_logits)) not in old:
        return {**row, "skip": "not right without an edit"}

    seed = zlib.crc32(question["name"].encode())        # one shuffle per question, for all ranges
    if any("unrelated" in versions for versions in plan.values()):
        row["unrelated word"] = unrelated_word(session, question, words, seed)
    edited = sorted({l for name in plan for l in range(RANGES[name][0], RANGES[name][1] + 1)})
    directions = push_directions(lens, edited, new, old)
    for name, versions in plan.items():
        layers = list(range(RANGES[name][0], RANGES[name][1] + 1))
        changes = {version: {} for version in versions}

        def swap_to(token):
            swap = play.swap_edits(lens, src, token, layers, clean.residuals, SCALE)
            return only_from(swap, first + 1)

        out = {}
        for version in versions:        # "real" comes first: the others reuse its recorded change
            if version == "real":
                edits = swap_to(dst)
            elif version == "unrelated":
                edits = swap_to(one_token(session, " " + row["unrelated word"]))
            elif version == "answer removed":
                edits = replay(without_words(lens, changes["real"], old + new))
            elif version == "unrelated, answer removed":        # only where_it_acts.py asks for this one
                edits = replay(without_words(lens, changes["unrelated"], old + new))
            else:
                twin_of = "real" if version == "shuffled" else "answer removed"
                edits = shuffled_replay(changes[twin_of], session.n_streams, seed)
            run = session.run(prompt, NEW_WORDS, edits=recorded(edits, changes[version]), edit_new_tokens=False)
            out[version] = {**measured(session, run, new, old), "change": change_sizes(changes[version]),
                            "predicted push": predicted_push(directions, changes[version])}
        row["ranges"][name] = out
    return row


# ---- Scores, the choice and the rule ----

def score(row, name, version, only_new=False):
    """Change in log p(new) - log p(old), or in log p(new) alone, against the normal run."""
    run, clean = row["ranges"][name][version], row["clean"]
    change = run["log p new"] - clean["log p new"]
    return change if only_new else change - (run["log p old"] - clean["log p old"])


def gain(rows, name, version="real", control="shuffled", only_new=False):
    """Per question: how much further one version moves the score than another."""
    return np.array([score(r, name, version, only_new) - score(r, name, control, only_new) for r in rows])


def choose(rows):
    """(winner, best window that shares no layer with it), by the mean of real minus shuffled."""
    mean = {name: gain(rows, name).mean() for name in WINDOWS}
    winner = max(mean, key=mean.get)
    start, end = WINDOWS[winner]
    apart = [name for name, (a, b) in WINDOWS.items() if b < start or a > end]
    return winner, max(apart, key=mean.get)


def share_removed(rows, name):
    """How much shorter the change became without its answer part (median over questions)."""
    size = lambda r, version: np.linalg.norm(list(r["ranges"][name][version]["change"].values()))
    return float(np.median([1 - size(r, "answer removed") / size(r, "real") for r in rows]))


def share_left(rows, name):
    """How much of the swap's effect is left without the answer part, twins taken off."""
    whole = gain(rows, name).mean()
    return gain(rows, name, "answer removed", "answer removed, shuffled").mean() / whole if whole > 0 else float("nan")


def replies(rows, name, version):
    """(replies that hold the new answer, replies that hold only the swapped-in word)."""
    questions = {q["name"]: q for q in load_questions()}
    answered, only_word = 0, 0
    for row in rows:
        question, text = questions[row["id"]], row["ranges"][name][version]["text"]
        right = holds_word(text, question["swap_answer"])
        answered += right
        only_word += not right and holds_word(text, question["swap_to"])
    return answered, only_word


def apply_rule(rows, winner, rival):
    """{verdict: [(what is compared, mean, p, passed), ...]}."""
    def test(what, differences, limit):
        mean, p = differences.mean(), sign_flip_p(differences)
        return what, float(mean), p, bool(mean > 0 and p < limit)

    ours = gain(rows, winner)
    removed = {name: test(f"{name} without the answer part, against its own shuffled twin",
                          gain(rows, name, "answer removed", "answer removed, shuffled"), 0.01)
               for name in (winner, BAND)}
    return {
        "WORKS": [test(f"{winner} against {control}, {'log p(new) alone' if only_new else 'score'}",
                       gain(rows, winner, "real", control, only_new), 0.01)
                  for control in ("shuffled", "unrelated") for only_new in (False, True)],
        "LOCATED": [test(f"{winner} against the rival {rival}", ours - gain(rows, rival), 0.05)],
        "FITS BETTER": [test(f"{winner} against the band {BAND}", ours - gain(rows, BAND), 0.05)],
        "REASONS ON": [removed[winner]],
        "REASONS ON (band)": [removed[BAND]]}


# ---- Running ----

def used_rows(rows, half):
    return [r for r in rows if r.get("half") == half and "skip" not in r]


def run_all(session, lens, args, trials):
    trials.check_settings({"model": args.model, "ranges": RANGES, "scale": SCALE, "prefix": args.prefix,
                           "n_ctx": args.n_ctx, "repack": False})
    lens.concept = lru_cache(maxsize=300)(lens.concept)     # the same few vectors, many times
    questions = load_questions()
    if args.prefix:
        check_prefixes(session, questions)

    def run_half(half, plan, words, limit):
        for number, question in enumerate(questions):
            if number % 2 != (half == "confirm") or question["name"] in trials.done:
                continue
            if limit and len(used_rows(trials.rows, half)) >= limit:
                return
            start = time.time()
            row = ask(session, lens, question, number, plan, words, args.prefix)
            row["seconds"] = round(time.time() - start, 1)
            trials.add(row)
            note = row.get("skip") or "beyond shuffled: " + ", ".join(
                f"{name} {gain([row], name)[0]:+.1f}" for name in plan)
            print(f"{half} {number:>3} {question['name']:<34} {note}  ({row['seconds']:.0f}s)")

    run_half("choose", {name: BASIC for name in WINDOWS}, None, args.limit)
    if args.limit:
        return                          # a quick try never makes the choice
    if "(choice)" not in trials.done:
        winner, rival = choose(used_rows(trials.rows, "choose"))
        trials.add({"id": "(choice)", "winner": winner, "rival": rival})
    choice = next(r for r in trials.rows if r["id"] == "(choice)")
    print(f"\nchosen on the first half: {choice['winner']}; rival without shared layers: {choice['rival']}\n")
    plan = {choice["winner"]: FULL, choice["rival"]: BASIC, BAND: FULL}
    run_half("confirm", plan, word_pools(session)["concepts"], None)


def summary(rows):
    first, second = used_rows(rows, "choose"), used_rows(rows, "confirm")
    skips = [r["skip"] for r in rows if "skip" in r]
    print(f"\n{len(first)} questions to choose, {len(second)} to confirm; skipped: "
          + (", ".join(f"{skips.count(s)} {s}" for s in dict.fromkeys(skips)) or "none"))

    def table(title, group, plan):
        size = lambda run: np.linalg.norm(list(run["change"].values()))
        print(f"\n{title}\n{'layers':<9}{'version':<27}{'score':>8}{'log p(new)':>12}{'new on top':>12}{'size':>8}")
        for name, versions in plan.items():
            for version in versions:
                runs = [r["ranges"][name][version] for r in group]
                print(f"{name:<9}{version:<27}{np.mean([score(r, name, version) for r in group]):>+8.2f}"
                      f"{np.mean([score(r, name, version, True) for r in group]):>+12.2f}"
                      f"{np.mean([x['new on top'] for x in runs]):>12.0%}{np.median([size(x) for x in runs]):>8.1f}")

    if first:
        table("CHOOSE (mean change against the normal run)", first, {name: BASIC for name in WINDOWS})
    choice = next((r for r in rows if r["id"] == "(choice)"), None)
    if not choice or not second:
        return
    winner, rival = choice["winner"], choice["rival"]
    table(f"CONFIRM: winner {winner}, rival {rival}, band {BAND}", second, {winner: FULL, rival: BASIC, BAND: FULL})
    for name in (winner, BAND):
        print(f"answer part removed in {name}: the change became {shorter_text(share_removed(second, name))}, "
              f"{share_left(second, name):.0%} of the effect is left")
        for version in ("real", "answer removed"):
            answered, only_word = replies(second, name, version)
            print(f"  {version}: {answered} of {len(second)} replies hold the new answer, {only_word} only the swapped-in word")
    missing = "" if sum(r.get("half") == "confirm" for r in rows) == 45 else "  (not final: questions are missing)"
    if len(second) < FEWEST:
        print(f"RULE: CANNOT BE JUDGED, only {len(second)} usable questions" + missing)
        return
    results = apply_rule(second, winner, rival)
    passed = {verdict: all(ok for *_, ok in tests) for verdict, tests in results.items()}
    print()
    for verdict, tests in results.items():
        for what, mean, p, ok in tests:
            print(f"  {verdict:<18} {what}: {mean:+.2f}, p {p:.4f}  {'yes' if ok else 'no'}")
    if not passed["WORKS"]:
        print("RULE: FAIL" + missing)
        return
    inside = WINDOWS[winner][0] >= 15 and WINDOWS[winner][1] <= 36
    say = [f"WORKS in layers {winner}",
           "LOCATED: these layers rather than the rival's" if passed["LOCATED"] else "not shown to be special to these layers",
           ("FITS BETTER: " + ("a narrower part of Claude's range does more than all of it" if inside
                               else "8 layers here do more than Claude's 22")) if passed["FITS BETTER"]
           else "not shown to be better than Claude's range",
           "without the answer part it beats its shuffled twin; whether through the new word is open, "
           "see where_it_acts.py" if passed["REASONS ON"]
           else "whether it reasons on cannot be judged" if share_removed(second, winner) > MOST_REMOVED
           else "may only push the answer itself"]
    top = np.mean([r["ranges"][winner]["real"]["new on top"] for r in second])
    print("RULE: " + "; ".join(say) + f". New answer on top in {top:.0%}: "
          + ("like the paper" if top >= 0.40 else "do not say \"like the paper\"") + missing)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=play.MODELS, default="qwen4")
    parser.add_argument("--prefix", action="store_true", help="a neutral text in front (only if the prefix test favours it)")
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
