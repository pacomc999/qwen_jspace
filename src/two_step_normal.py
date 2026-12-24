"""Which of our own two-step questions does Qwen 4 answer right? One run each, nothing is edited.

    .venv/Scripts/python src/two_step_normal.py --model qwen4

Questions: data/two_step_extra.json (see make_two_step_extra.py). A question is usable if
  - the model's top next word starts the right answer, and
  - the written text agrees: its first words are the answer. The last written word may be cut off.
Then the list of questions for the edited runs is fixed and written into the results file, before any
edited run exists: no kind may be more than 15% of the list, what is too much is dropped with a fixed
seed. The list is only made once all questions were asked.

Every question is saved at once in results/report_tests/; run again to continue, --summary to only
print the totals.
"""

import argparse
import json
import random
import re
import sys
import time

import numpy as np

import play
from experiment_tools import answer_starts, log_probability, plain, run_to_answer
from gguf_session import GGUFSession
from report_tests import ROOT, Trials

FILE = ROOT / "data" / "two_step_extra.json"
NEW_WORDS, MOST_OF_ONE_KIND, SEED, LOW = 6, 0.15, 0, 0.2


def load_items():
    return json.loads(FILE.read_text(encoding="utf-8"))["items"]


def text_agrees(text, answer, cut_off):
    """Are the first words of the text the answer? cut_off: the model was stopped, so the last word may be unfinished.

    Signs and spaces do not count, 'four' and '4' are the same. '79' is not a '7'.
    """
    words = lambda t: [plain(w) for w in re.findall(r"\w+", t)]
    said, wanted = words(text), words(answer)
    if wanted and said[:len(wanted)] == wanted:
        return True
    # the text ends inside the answer, for example "Tallah" or "Baton Rou"
    if not cut_off or not said or len(said) > len(wanted):
        return False
    whole, last = said[:-1], said[-1]
    return whole == wanted[:len(whole)] and wanted[len(whole)].startswith(last)


def ask(session, item):
    prompt, run = run_to_answer(session, item["prompt"], NEW_WORDS)
    starts, top = answer_starts(session, item["answer"]), int(np.argmax(run.first_logits))
    cut_off = len(run.new_tokens) == NEW_WORDS
    right_start, agrees = top in starts, text_agrees(run.text, item["answer"], cut_off)
    return {"id": item["name"], **{k: item[k] for k in ("kind", "hidden", "answer", "overlap")}, "prompt": prompt,
            "top word": session.piece(top), "text": run.text, "log p answer": round(log_probability(run.first_logits, starts), 4),
            "right start": right_start, "text agrees": agrees, "usable": right_start and agrees}


def choose(usable):
    """The questions that count: no kind above 15% of the whole list. usable: rows. Returns ids in file order."""
    by_kind = {}
    for row in usable:
        by_kind.setdefault(row["kind"], []).append(row["id"])
    # --- The largest limit per kind that still is 15% of what is left ---
    limit = max((c for c in range(1, len(usable) + 1)
                 if c <= MOST_OF_ONE_KIND * sum(min(len(ids), c) for ids in by_kind.values())), default=0)
    pick = random.Random(SEED)
    kept = {i for ids in by_kind.values() for i in (pick.sample(ids, limit) if len(ids) > limit else ids)}
    return [row["id"] for row in usable if row["id"] in kept]


def run_all(session, args, trials):
    items = load_items()
    # the questions themselves stand in the settings: a changed data file needs a new --tag
    trials.check_settings({"model": args.model, "new words": NEW_WORDS, "n_ctx": args.n_ctx, "repack": False,
                           "questions": [[i["name"], i["prompt"], i["answer"]] for i in items]})
    # one of each kind in turn, so that a stopped run is still balanced
    turn, order = {}, []
    for item in items:
        turn[item["kind"]] = turn.get(item["kind"], -1) + 1
        order.append((turn[item["kind"]], item))
    order = [item for _, item in sorted(order, key=lambda pair: pair[0])][:args.limit]
    for number, item in enumerate(order, 1):
        if item["name"] in trials.done:
            continue
        start = time.time()
        row = ask(session, item)
        trials.add({**row, "seconds": round(time.time() - start, 1)})
        print(f"{number:>3} {'yes' if row['usable'] else ' no'}  {row['id']:<30} wants {row['answer']:<14} got {row['text']!r}")
    asked = {r["id"]: r for r in trials.rows}
    if all(i["name"] in asked for i in items) and "(counted)" not in trials.done:
        trials.add({"id": "(counted)", "names": choose([asked[i["name"]] for i in items if asked[i["name"]]["usable"]])})


def summary(rows):
    asked = [r for r in rows if "usable" in r]
    if not asked:
        return
    counted = next((set(r["names"]) for r in rows if r["id"] == "(counted)"), None)
    print(f"\n{'kind':<17}{'asked':>6}{'usable':>8}{'counted':>9}{'counted, low overlap':>22}")
    line = lambda name, group: print(
        f"{name:<17}{len(group):>6}{sum(r['usable'] for r in group):>8}"
        + (f"{sum(r['id'] in counted for r in group):>9}{sum(r['id'] in counted and abs(r['overlap']) < LOW for r in group):>22}"
           if counted is not None else f"{'-':>9}{'-':>22}"))
    for kind in dict.fromkeys(r["kind"] for r in asked):
        line(kind, [r for r in asked if r["kind"] == kind])
    line("all", asked)
    print(f"right start but another text: {sum(r['right start'] and not r['text agrees'] for r in asked)}")
    if counted is None:
        print("the list of counted questions is made when all were asked")
        return
    chosen = [r for r in asked if r["id"] in counted]
    print(f"counted: {len(chosen)} questions of {len({r['kind'] for r in chosen})} kinds with "
          f"{len({r['hidden'].lower() for r in chosen})} hidden words (aim: 120; at least 80, 8 kinds, 40 words)")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["qwen4"], default="qwen4")
    parser.add_argument("--limit", type=int, help="only the first N questions (a quick try)")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--tag", default="", help="extra name for the results file")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials = Trials(f"two_step_normal_{args.model}" + (f"_{args.tag}" if args.tag else ""))
    if not args.summary:
        session = GGUFSession(play.MODELS[args.model]["gguf"], n_ctx=args.n_ctx, repack=False)
        run_all(session, args, trials)
    summary(trials.rows)


if __name__ == "__main__":
    main()
