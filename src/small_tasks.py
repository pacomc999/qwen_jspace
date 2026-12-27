"""Finding 22: which kinds of task suffer when the top J-space directions are removed?

    .venv/Scripts/python src/small_tasks.py --smoke      (one item per task that does not count, only checks)
    .venv/Scripts/python src/small_tasks.py              (about 2 hours)
    .venv/Scripts/python src/small_tasks.py --summary
    .venv/Scripts/python src/small_tasks.py --wordings   (no edits: which wording gets one word answers?)

In the paper 14 tasks are run without the J-space: recall and writing suffer, shallow tasks do not. Here 8 small tasks
with one word answers. SHALLOW, the answer stands in the prompt: sentiment, odd one out, passage, acceptable sentence.
DEEP, it must be found: analogy, translation, one step fact, two step fact (questions remove_jspace.py has not used).
30 items each in a fixed order; the first 20 that Qwen gets right without an edit count.

The edit is PAPER of remove_jspace.py: the lens's 10 top words of the normal run, never one of the model's 10 next words
or the answer, are removed at every prompt word but the first. LIGHT: layers 15 to 21. STRONG: 15 to 36. TWIN: the
STRONG change with its numbers shuffled. Score: the first written word is the right answer. FALL = share now wrong.

RULE, fixed before the items (private_notes/session_log.md, "22, small tasks"). This edit already hurts plain text, so only
the difference between the two groups counts.
  PARTLY (the most it can give), at LIGHT or at STRONG: the mean fall of the 4 deep tasks is at least 25 points above
  that of the 4 shallow ones, p < 0.01 (items shuffled between the groups, 10000 times), at least 3 deep tasks fall more
  than every shallow one but one, and TWIN costs at most 10 points on average.  FAILED: else.
  Added in the review, before any run: the difference must also be 25 points against odd one out and passage alone (a broken
  model still gets half of the two-answer tasks right), and 25 points larger than the same difference under TWIN.
  Added 27 Dec after the wording run, before any counted item: also 25 points when a reply that gives NO WORD (a gap, dots, a
  quiz, "important to consider") counts as not fallen. Without an edit 145 of 147 wrong replies were of that kind, so an
  edit could change the form of the reply and not what Qwen knows.
  CANNOT BE JUDGED: under 15 items in more than one task or under 5 in any, or STRONG costs every task 80 points or more while LIGHT costs none
  more than 10.
WORDINGS, added 27 Dec after the smoke run and before any counted item: Qwen gave 0 of 30 translations as the first word, it
put them in quotes or made a quiz of the sentence. For translation and analogy the first wording in the list with 20 of 30
right is taken, else the best one (translation in the order 0, 2, 1: the short list form last, as short deep prompts could
help the result). Under 15 right, or under 5 right "no" in acceptable: a new wording must be written. Only the answers without an edit are looked at.
Wording: "tasks whose answer must be produced suffer more than tasks whose answer is there".

Every item is saved at once; run again to continue. Nothing is shown before all items are done.
"""

import argparse
import json
import random
import re
import sys
import zlib

import numpy as np

import play
import report_tests
from experiment_tools import NUMBERS, recorded, shuffled_replay
from gguf_session import GGUFSession
from remove_jspace import NEW_WORDS, Directions, first_word_right, removal_edits, why_not, words_to_remove
from report_tests import Trials
from two_step_normal import load_items

DATA = report_tests.ROOT / "data" / "small_tasks.json"
LIGHT, STRONG, WANTED, FEWEST, TOP, SEED = range(15, 22), range(15, 37), 20, 15, 10, 2
OPEN = ("odd one out", "passage")            # shallow tasks with more than two possible answers
VERSIONS, NAME, MOST_PER_KIND = ("light", "strong", "twin"), "small_tasks_qwen4", 4


# The first wording is the one the items were written with. {0}, {1}, {2}: the parts found by PARTS
PARTS = {"translation": r'The (\w+) word "(\w+)" means in English', "analogy": r"(\w+) is to (\w+) as (\w+) is to"}
WORDINGS = {"translation": ('The {0} word "{1}" means in English', "{0}: {1}\nEnglish:", "The {0} word {1} translates into English as"),
            "analogy": ("{0} is to {1} as {2} is to", "Analogy: {0} is to {1} as {2} is to", "{0} : {1} = {2} :",
                        # written after the first three gave at most 9 of 30: gaps ("____") and quizzes instead of a word
                        "Roof is to house as lid is to box.\n{0} is to {1} as {2} is to",
                        "Roof is to house as lid is to box.\nLock is to key as screw is to screwdriver.\n{0} is to {1} as {2} is to")}

ORDER = {"translation": (0, 2, 1), "analogy": (0, 1, 2, 3, 4)}
CHOSEN = {"translation": 1, "analogy": 3}    # by the rule above: 30 of 30 right each


# ---- Items ----

def two_step_items():
    """Counted two step questions that remove_jspace.py never tried, at most 4 per kind, 30 of them, in a fixed order.

    Only words of three letters or more as answers: digits are always among the model's next words, so the edit spares them.
    """
    normal = Trials("two_step_normal_qwen4").rows
    counted = set(next(r for r in normal if r["id"] == "(counted)")["names"])
    for file in ("remove_jspace_v4_qwen4_top10", "remove_jspace_v4_qwen4_top10_word_answers"):
        counted -= {i.split("/", 1)[1] for i in Trials(file).done if "/" in i}
    is_word = lambda answer: len(answer) >= 3 and answer.isalpha() and answer.lower() not in NUMBERS
    items = [i for i in load_items() if i["name"] in counted and is_word(i["answer"])]
    random.Random(SEED).shuffle(items)
    chosen, per_kind = [], {}
    for i in items:
        if per_kind.get(i["kind"], 0) < MOST_PER_KIND:
            per_kind[i["kind"]] = per_kind.get(i["kind"], 0) + 1
            chosen.append({"prompt": i["prompt"], "answer": i["answer"]})
    return chosen[:30]


def reworded(task, item, wording):
    return WORDINGS[task][wording].format(*re.match(PARTS[task], item["prompt"]).groups())


def material(two_step=None, as_written=False):
    """({task: items}, the shallow tasks, the deep tasks). as_written: without the chosen wordings"""
    data = json.loads(DATA.read_text(encoding="utf-8"))
    for task, wording in ({} if as_written else CHOSEN).items():
        data["tasks"][task] = [{**i, "prompt": reworded(task, i, wording)} for i in data["tasks"][task]]
    return {**data["tasks"], "two step fact": two_step or two_step_items()}, data["shallow"], data["deep"]


# ---- Runs ----

def try_item(session, lens, item, name):
    """Normal run, then the three edits. Items that are wrong without an edit are only noted."""
    wrong, prompt, clean, _, starts = why_not(session, {**item, "kind": None})
    row = {"id": name, "answer": item["answer"], "normal": clean.text}
    if wrong:
        return {**row, "skip": wrong}
    layers = list(STRONG)
    keep = [int(t) for t in np.argsort(-clean.first_logits)[:10]] + starts
    directions = {l: Directions(lens, l, starts) for l in layers}
    words = words_to_remove(session, lens, {l: clean.residuals[l][1:] for l in layers}, layers, TOP, keep)
    del clean
    changes = {}
    for version in VERSIONS:
        edits = (shuffled_replay(changes["strong"], session.n_streams, zlib.crc32(name.encode())) if version == "twin" else
                 removal_edits(directions, {l: words[l] for l in (LIGHT if version == "light" else STRONG)}, keep_answer=False))
        changes[version] = {}
        run = session.run(prompt, NEW_WORDS, edits=recorded(edits, changes[version]), edit_new_tokens=False)
        row[version] = {"text": run.text, "right": first_word_right(run.text, item["answer"], len(run.new_tokens) == NEW_WORDS),
                        "size": float(np.sqrt(sum((c.astype(np.float64) ** 2).sum() for c in changes[version].values()))),
                        "layers": sorted(changes[version])}
    return row


def try_wordings(session, trials, tasks):
    """Every task without an edit; translation and analogy in each wording. Two step facts are known to be right."""
    for task, items in tasks.items():
        for w, wording in enumerate(WORDINGS.get(task, (None,))):
            for n, item in enumerate(items if task != "two step fact" else []):
                name = f"{task}/{w}/{n}"
                if name in trials.done:
                    continue
                prompt = reworded(task, item, w) if wording else item["prompt"]
                wrong, _, run, _, _ = why_not(session, {**item, "prompt": prompt, "kind": None})
                trials.add({"id": name, "task": task, "wording": w, "right": wrong is None, "answer": item["answer"], "text": run.text})
    report_wordings(trials.rows, tasks)


def report_wordings(rows, tasks):
    for task in tasks:
        rights = [sum(r["right"] for r in rows if r["task"] == task and r["wording"] == w) for w in range(len(WORDINGS.get(task, (None,))))]
        if task in WORDINGS:
            enough = [w for w in ORDER[task] if rights[w] >= WANTED]
            best = enough[0] if enough else int(np.argmax(rights))
            print(f"{task}: right {rights} of 30, " + (f"wording {best} is taken" if rights[best] >= FEWEST else "NO wording is good enough"))
        elif task != "two step fact":
            by_answer = {a: sum(r["right"] for r in rows if r["task"] == task and r["answer"] == a) for a in ("yes", "no", "positive", "negative")}
            print(f"{task}: right {rights[0]} of 30" + "".join(f", {a} {n}" for a, n in by_answer.items() if n))


def run_all(session, lens, trials, tasks, smoke=False):
    """Task by task in turns, so that a broken off run is balanced. Smoke: the last item of each task, which may count for
    nothing because only the first 20 right ones do."""
    counted, position = {t: 0 for t in tasks}, {t: 0 for t in tasks}
    wanted = 1 if smoke else WANTED
    while True:
        open_tasks = [t for t in tasks if counted[t] < wanted and position[t] < len(tasks[t])]
        if not open_tasks:
            break
        for task in open_tasks:
            number = len(tasks[task]) - 1 - position[task] if smoke else position[task]
            name = f"{task}/{number}"
            if name not in trials.done:
                trials.add({**try_item(session, lens, tasks[task][number], name), "task": task})
                print(f"{name} done")
            counted[task] += "skip" not in next(r for r in trials.rows if r["id"] == name)
            position[task] += 1
    if "(complete)" not in trials.done:
        trials.add({"id": "(complete)"})


# ---- Summary ----

def no_word(text):
    """The reply gives no answer at all: a gap, dots, a quiz or a remark about the question."""
    start = text.strip().lower()
    return not start[:1].isalpha() or start.startswith(("what", "which", "located", "important", "not possible"))


def falls(rows, tasks, version, only_words=False):
    """{task: 1 for every counted item that is wrong now}. only_words: replies without any word count as not fallen"""
    lost = lambda r: not r[version]["right"] and not (only_words and no_word(r[version]["text"]))
    return {t: np.array([lost(r) for r in rows if r.get("task") == t and "skip" not in r], float) for t in tasks}


def group_difference(by_task, deep, shallow):
    return np.mean([by_task[t].mean() for t in deep]) - np.mean([by_task[t].mean() for t in shallow])


def shuffled_p(by_task, deep, shallow, tries=10000):
    """How often is the difference this large if the items are dealt to the tasks at random?"""
    names, rng = [*deep, *shallow], np.random.default_rng(0)
    borders = np.cumsum([len(by_task[t]) for t in names])[:-1]
    pool, real = np.concatenate([by_task[t] for t in names]), group_difference(by_task, deep, shallow)
    hits = sum(group_difference(dict(zip(names, np.split(rng.permutation(pool), borders))), deep, shallow) >= real - 1e-9
               for _ in range(tries))
    return (hits + 1) / (tries + 1)


def judge(rows, shallow, deep):
    tasks = [*shallow, *deep]
    by = {v: falls(rows, tasks, v) for v in VERSIONS}
    if sum(len(by["light"][t]) < FEWEST for t in tasks) > 1:
        return "CANNOT BE JUDGED: too few right answers in more than one task", {}
    if min(len(by["light"][t]) for t in tasks) < 5:
        return "CANNOT BE JUDGED: a task with under 5 right answers", {}
    mean = {v: {t: by[v][t].mean() for t in tasks} for v in VERSIONS}
    if min(mean["strong"].values()) >= 0.8 and max(mean["light"].values()) <= 0.1:
        return "CANNOT BE JUDGED: strong breaks everything, light nothing", {}
    twin, numbers, passed = np.mean(list(mean["twin"].values())), {}, []
    for v in ("light", "strong"):
        difference, p = group_difference(by[v], deep, shallow), shuffled_p(by[v], deep, shallow)
        second = sorted(mean[v][t] for t in shallow)[-2]
        above = sum(mean[v][t] > second for t in deep)
        open_only = group_difference(by[v], deep, OPEN)
        beyond_twin = difference - group_difference(by["twin"], deep, shallow)
        words_only = group_difference(falls(rows, tasks, v, True), deep, shallow)
        numbers[v] = {"difference": difference, "without the replies that give no word": words_only, "against the open tasks": open_only, "beyond twin": beyond_twin, "p": p, "deep tasks above all shallow ones but one": above}
        if min(difference, open_only, beyond_twin, words_only) >= 0.25 - 1e-9 and p < 0.01 and above >= 3 and twin <= 0.10:
            passed.append(v)
    numbers["twin costs"] = twin
    return (f"PARTLY: deep tasks suffer more, at {' and '.join(passed)}" if passed else "FAILED"), numbers


def summary(rows, shallow, deep):
    if "(complete)" not in {r["id"] for r in rows}:
        print(f"{sum('light' in r for r in rows)} items done; nothing is shown before the run is complete")
        return
    by = {v: falls(rows, [*shallow, *deep], v) for v in VERSIONS}
    print("points lost       items  " + "  ".join(f"{v:>6}" for v in VERSIONS))
    for group, tasks in (("shallow", shallow), ("deep", deep)):
        for t in tasks:
            print(f"  {t:<15}{len(by['light'][t]):>5}  " + "  ".join(f"{100 * by[v][t].mean():>6.0f}" if len(by[v][t]) else "     -" for v in VERSIONS) + f"  {group}")
    print("share of items lost to a reply that gives no word")
    for t in [*shallow, *deep]:
        used = [r for r in rows if r.get("task") == t and "skip" not in r]
        print(f"  {t:<15}{'':>7}" + "  ".join(f"{100 * np.mean([not r[v]['right'] and no_word(r[v]['text']) for r in used]):>6.0f}" if used else "     -" for v in VERSIONS))
    for t, answers in (("sentiment", ("positive", "negative")), ("acceptable", ("yes", "no"))):
        used = [r["answer"] for r in rows if r.get("task") == t and "skip" not in r]
        print(f"  counted in {t}: " + ", ".join(f"{a} {used.count(a)}" for a in answers))
    result, numbers = judge(rows, shallow, deep)
    for k, v in numbers.items():
        print(f"  {k}: " + (", ".join(f"{a} {b:.3g}" for a, b in v.items()) if isinstance(v, dict) else f"{v:.0%}"))
    print("RULE: " + result)


def smoke_report(rows):
    good, used = True, [r for r in rows if "light" in r]
    for r in used:
        sizes_ok = abs(r["twin"]["size"] / r["strong"]["size"] - 1) < 1e-3 and 0 < r["light"]["size"] < r["strong"]["size"]
        layers_ok = r["light"]["layers"] == list(LIGHT) and r["strong"]["layers"] == list(STRONG)
        print(f"  {r['id']}: twin as large {'ok' if sizes_ok else 'NO'}, layers {'ok' if layers_ok else 'NO'}")
        good &= sizes_ok and layers_ok
    return good and len(used) == 8


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="one item per task from the end of the list, only checks")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--wordings", action="store_true", help="no edits: how many answers are right in which wording")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    tasks, shallow, deep = material(as_written=args.wordings)
    if args.wordings:
        try_wordings(GGUFSession(play.MODELS["qwen4"]["gguf"], n_ctx=args.n_ctx, repack=False), Trials(NAME + "_wordings"), tasks)
        return
    trials = Trials(NAME + ("_smoke" if args.smoke else ""))
    if not args.summary:
        preset = play.MODELS["qwen4"]
        run_all(GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False), play.Lens(preset["pack"]), trials, tasks, args.smoke)
    if args.smoke:
        sys.exit(0 if smoke_report(trials.rows) else 1)
    summary(trials.rows, shallow, deep)


if __name__ == "__main__":
    main()
