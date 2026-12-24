"""One vector, many functions: does the same swap (France -> China) work in every kind of question?

    .venv/Scripts/python src/many_functions.py --model qwen4

The paper: swapping France for China changes the capital, the language, the continent and the
currency, always with the same two vectors (53% of the swaps work at double strength). So the
workspace holds "China" itself, in a form that many later steps can use.

Questions: flexible-generalization.json, 4 categories x 4 functions x 4 arguments. First all normal
runs, then every swap between two arguments that are both answered right (at most 192).
Edit: exchange the two words' amounts, layers 15 to 36, at every word of the question, at
double strength. The first word of a prompt is never edited, new words neither. Two functions START
with the argument ("France is a country on the continent of", "three squared equals"). Only those two
get a neutral text in front, so that the word itself can be edited there too.
Control: the real edit's recorded change with its numbers shuffled, once per function and argument.
Answer removed: the real edit's recorded change without its part along the lens directions of the old
and the new answer. A swap of France for China may push "French" towards "Chinese" directly, because
the words are related. What still works here is not explained by the
directions of the answers' first tokens. Reported beside the rule.

Score: the written text begins with the new argument's answer. Number words and digits are equal, and
in "square" 25 counts for the file's "twenty" (twenty-five). Pairs with equal answers are skipped.
Also saved: the rank of the new answer, and whether the text begins with the swapped-in word itself.

RULE, fixed before any run (private_notes/session_log.md, test 5):
  PASS      40% or more of the swaps work, more than 20% in at least 3 of the 4 categories, and the
            shuffled twin gives the new answer in 5% or less
  PARTLY    only the countries work (more than 20% there and in no other category)
  FAIL      under 15% of the swaps work
  Anything else is IN BETWEEN. The rule is also shown for the 14 functions without the neutral text.
  Wording: "many functions use the swapped word" only if at least half of the successes survive when
  the answer part is removed. Otherwise "mostly a direct push on the answer", or "cannot be judged" if
  that made the change more than 25% shorter. The first wording also needs the answer removed runs to
  give the swapped-in target's answer at least 3 times as often as an average OTHER target's (same
  question, a different answer). Otherwise "but a favourite other answer could explain it" is added.
Loading = how strongly the argument's own vector stands in h (cosine at the best word, mean over the
layers). A link with success over the 16 arguments is claimed only above a rank correlation of 0.5,
and even then the category could explain it.

Every run is saved at once in results/report_tests/; run again to continue, --summary to only print
the totals.
"""

import argparse
import json
import re
import sys
import time
import zlib
from functools import lru_cache

import numpy as np

import play
from experiment_tools import (add_prefix, answer_starts, beats_other_targets, change_sizes, only_from, plain, recorded, replay,
                              run_to_answer, shorter_text, shuffled_replay, survival_wording, without_words)
from gguf_session import GGUFSession
from report_tests import PROMPTS, Trials, one_token

BAND, SCALE, NEW_WORDS = (15, 36), 2, 3
# How the bigger numbers of "double" and "square" may be written
SAME_NUMBER = {"fourteen": "14", "eighteen": "18", "twenty": "25", "forty": "49", "eighty": "81"}


# ---- Questions and scoring ----

def load_functions():
    """All 16 functions, one of each category in turn, so that a stopped run is still balanced."""
    categories = json.loads((PROMPTS / "flexible-generalization.json").read_text(encoding="utf-8"))["categories"]
    return [{**c["funcs"][i], "category": c["name"], "args": c["args"]} for i in range(4) for c in categories]


def begins_with(text, answer):
    """Is the first word of the text this answer? ' 7' and ' seven' are equal."""
    first = (re.findall(r"\w+", text) or [""])[0]
    same = lambda word: SAME_NUMBER.get(plain(word), plain(word))
    return same(first) == same(answer)


def starts_of(session, answer):
    """First tokens of every spelling of an answer, the digits of the bigger numbers included."""
    starts = set(answer_starts(session, answer))
    if answer in SAME_NUMBER:
        starts |= set(answer_starts(session, SAME_NUMBER[answer]))
    return sorted(starts)


def result(run, answers, old, new, starts):
    """starts: the first tokens of the new answer."""
    better = run.first_logits > run.first_logits[starts].max()
    return {"text": run.text, "gives new answer": begins_with(run.text, answers[new]),
            "keeps old answer": begins_with(run.text, answers[old]),
            "says the word": begins_with(run.text, new), "rank of new answer": int(better.sum()) + 1}


def loading(lens, residuals, token, layers, first):
    """Cosine of h with the argument's vector: best word per layer, mean over the layers."""
    best = []
    for layer in layers:
        h = residuals[layer][first:]
        best.append((h @ lens.concept(layer, token) / np.linalg.norm(h, axis=1)).max())
    return round(float(np.mean(best)), 4)


# ---- One function ----

def needs_prefix(function):
    """The first word of a prompt is never edited, so a question may not start with the argument."""
    return function["template"].startswith("{arg}")


def normal_runs(session, function, number, layers):
    """{argument: (prompt, first word to edit, run)}."""
    runs = {}
    for arg in function["args"]:
        prompt, first = function["template"].replace("{arg}", arg), 0
        if needs_prefix(function):
            prompt, first = add_prefix(session, prompt, number)
        prompt, run = run_to_answer(session, prompt, NEW_WORDS)
        run.residuals = {l: run.residuals[l] for l in layers}      # the other layers only cost memory
        runs[arg] = (prompt, max(first, 1), run)
    return runs


def try_pair(session, lens, function, old, new, normal, token_of, with_twin, trials):
    """One swap, the same without its answer part, and a shuffled twin if wanted. Skips what is saved."""
    name, (prompt, first, clean) = function["name"], normal
    old_starts, starts = (starts_of(session, function["answers"][arg]) for arg in (old, new))
    wanted = ["swap", "answer removed"] + (["shuffled"] if with_twin else [])
    make_id = lambda kind: f"{name}/{old} to {new}/{kind}"
    if all(make_id(kind) in trials.done for kind in wanted):
        return
    real = {}                   # the swap's recorded change; the other two are made from it
    for kind in wanted:
        if kind == "shuffled":
            edits = shuffled_replay(real, session.n_streams, zlib.crc32(make_id(kind).encode()))
        elif kind == "answer removed":
            edits = replay(without_words(lens, real, old_starts + starts))
        else:
            swap = play.swap_edits(lens, token_of[old], token_of[new], list(clean.residuals), clean.residuals, SCALE)
            edits = only_from(swap, first)
        changes = real if kind == "swap" else {}
        run = session.run(prompt, NEW_WORDS, edits=recorded(edits, changes), edit_new_tokens=False)
        if make_id(kind) not in trials.done:
            trials.add({"id": make_id(kind), "kind": kind, "function": name, "category": function["category"],
                        "from": old, "to": new, "change": change_sizes(changes),
                        **result(run, function["answers"], old, new, starts)})


def try_function(session, lens, function, number, layers, trials):
    name, answers, args = function["name"], function["answers"], function["args"]
    token_of = {arg: one_token(session, " " + arg) for arg in args}

    # --- The normal runs decide which swaps can be tried ---
    runs, right = normal_runs(session, function, number, layers), []
    for arg, (prompt, first, run) in runs.items():
        ok = begins_with(run.text, answers[arg]) and token_of[arg] is not None
        right += [arg] if ok else []
        if f"{name}/{arg}" not in trials.done:
            trials.add({"id": f"{name}/{arg}", "kind": "normal", "function": name,
                        "category": function["category"], "arg": arg, "prompt": prompt, "text": run.text,
                        "right": ok,
                        "loading": loading(lens, run.residuals, token_of[arg], layers, first) if ok else None})

    # --- Every swap between two right arguments with different answers ---
    for old in right:
        targets = [a for a in right if plain(answers[a]) != plain(answers[old])]
        for i, new in enumerate(targets):
            # one twin per argument, and not always for the same target
            with_twin = i == args.index(old) % len(targets)
            try_pair(session, lens, function, old, new, runs[old], token_of, with_twin, trials)
    trials.add({"id": f"{name}/(done)", "kind": "done"})


def run_all(session, lens, args, trials):
    layers = [l for l in lens.layers if BAND[0] <= l <= BAND[1]]
    trials.check_settings({"model": args.model, "layers": layers, "scale": SCALE,
                           "neutral text for": [f["name"] for f in load_functions() if needs_prefix(f)],
                           "n_ctx": args.n_ctx, "repack": False})
    lens.concept = lru_cache(maxsize=500)(lens.concept)     # the same few vectors, many times
    for number, function in enumerate(load_functions()[:args.limit]):
        if f"{function['name']}/(done)" in trials.done:
            continue
        start = time.time()
        try_function(session, lens, function, number, layers, trials)
        rows = [r for r in trials.rows if r.get("function") == function["name"]]
        works = [r["gives new answer"] for r in rows if r["kind"] == "swap"]
        print(f"{function['category']:<10}{function['name']:<13} right without an edit: "
              f"{sum(r.get('right', False) for r in rows)} of 4, swaps that work: {sum(works)} of "
              f"{len(works)}  ({time.time() - start:.0f}s)")


# ---- Totals and the rule ----

def rank_correlation(a, b):
    """Spearman: the correlation of the ranks; equal values share their mean rank."""
    ranks = [np.array([np.mean(np.where(np.sort(x) == v)[0]) for v in x]) for x in (np.array(a), np.array(b))]
    return float(np.corrcoef(*ranks)[0, 1]) if min(r.std() for r in ranks) > 0 else 0.0


def apply_rule(works, control):
    """works: {category: yes/no per swap}; control: yes/no per shuffled twin."""
    overall = np.mean(np.concatenate(list(works.values())))
    good = [c for c, w in works.items() if len(w) and np.mean(w) > 0.20]
    if overall < 0.15:
        return "FAIL"
    if overall >= 0.40 and len(good) >= 3 and np.mean(control) <= 0.05:
        return "PASS"
    return "PARTLY" if good == ["countries"] else "IN BETWEEN"


def hits_on_others(runs, functions):
    """(how often a text gives the answer of another target, how many run and target pairs there are).

    Other targets: swapped in for the same argument of the same question, with a different answer.
    """
    answers, hits, chances = {f["name"]: f["answers"] for f in functions}, 0, 0
    for run in runs:
        answer_of = answers[run["function"]]
        targets = {r["to"] for r in runs if (r["function"], r["from"]) == (run["function"], run["from"])}
        others = {plain(answer_of[t]): answer_of[t] for t in targets
                  if plain(answer_of[t]) != plain(answer_of[run["to"]])}
        hits += sum(begins_with(run["text"], answer) for answer in others.values())
        chances += len(others)
    return hits, chances


def summary(rows):
    functions = load_functions()
    categories = list(dict.fromkeys(f["category"] for f in functions))

    def pick(kind, **same):
        return [r for r in rows if r.get("kind") == kind and all(
            r[key] == value for key, value in same.items())]

    def share(group, key="gives new answer"):
        return f"{np.mean([r[key] for r in group]):.0%}" if group else "-"

    if not pick("swap"):
        return
    print(f"\n{'':<20}{'right':>7}{'swaps':>7}{'work':>7}{'answer removed':>16}{'shuffled':>10}{'middle rank':>13}"
          f"{'says the word':>15}{'keeps old answer':>18}")

    def line(label, **same):
        swaps, normal = pick("swap", **same), pick("normal", **same)
        middle = f"{np.median([r['rank of new answer'] for r in swaps]):.0f}" if swaps else "-"
        print(f"{label:<20}{sum(r['right'] for r in normal):>4}/{len(normal):<2}{len(swaps):>7}{share(swaps):>7}"
              f"{share(pick('answer removed', **same)):>16}{share(pick('shuffled', **same)):>10}{middle:>13}"
              f"{share(swaps, 'says the word'):>15}{share(swaps, 'keeps old answer'):>18}")

    for category in categories:
        line(category, category=category)
        for function in functions:
            if function["category"] == category and pick("normal", function=function["name"]):
                line("    " + function["name"], function=function["name"])
    line("all")

    # --- How much of the change was the answer part? ---
    size = lambda r: np.linalg.norm(list(r["change"].values()))
    whole = {(r["function"], r["from"], r["to"]): size(r) for r in pick("swap")}
    shorter = [1 - size(r) / whole[r["function"], r["from"], r["to"]] for r in pick("answer removed")]
    if shorter:
        print(f"\nanswer removed: the change became {shorter_text(np.median(shorter))}")
    works_without = {(r["function"], r["from"], r["to"]) for r in pick("answer removed") if r["gives new answer"]}
    successes = [(r["function"], r["from"], r["to"]) for r in pick("swap") if r["gives new answer"]]
    survived = sum(key in works_without for key in successes)

    # --- Is it the swapped-in target, or a favourite answer? ---
    removed = pick("answer removed")
    other_hits, chances = hits_on_others(removed, functions)
    own_hits = sum(r["gives new answer"] for r in removed)
    if chances:
        print(f"answer removed: {own_hits} of {len(removed)} ({own_hits / len(removed):.0%}) give the swapped-in target's "
              f"answer, {other_hits} of {chances} ({other_hits / chances:.0%}) that of an average other target")
        # only targets really swapped in count, so an argument the model got wrong is no target
        swapped_in = {}
        for r in removed:
            swapped_in.setdefault((r["function"], r["from"]), set()).add(r["to"])
        numbers = [len(targets) for targets in swapped_in.values()]
        print("  targets swapped in per question and argument: "
              + ", ".join(f"{n} targets for {numbers.count(n)}" for n in sorted(set(numbers), reverse=True))
              + f"; other targets to compare with: {chances / len(removed):.1f} per run on average")

    # --- Loading: does a word that stands out more swap better? ---
    points = []
    for arg in dict.fromkeys(r["arg"] for r in pick("normal")):
        strong = [r["loading"] for r in pick("normal", arg=arg) if r["right"]]
        works = [r["gives new answer"] for r in pick("swap", **{"from": arg})]
        if strong and works:
            points.append((np.mean(strong), np.mean(works)))
    if len(points) > 3:
        link = rank_correlation(*zip(*points))
        print(f"\nloading against success over {len(points)} arguments: rank correlation {link:+.2f}"
              + (" (the category could explain it)" if link > 0.5 else " (not above 0.5, so no claim)"))

    def verdict(names):
        chosen = lambda kind: [r for r in pick(kind) if r["function"] in names]
        works = {c: np.array([r["gives new answer"] for r in chosen("swap") if r["category"] == c], bool)
                 for c in categories}
        control = [r["gives new answer"] for r in chosen("shuffled")]
        return apply_rule(works, control) if control else "-"

    missing = "" if len(pick("done")) == len(functions) else "  (not final: functions are missing)"
    plain_ones = [f["name"] for f in functions if not needs_prefix(f)]
    print(f"RULE: {verdict([f['name'] for f in functions])}" + missing)
    print(f"  over the {len(plain_ones)} functions without a neutral text: {verdict(plain_ones)}")
    if shorter:
        print("  wording: " + survival_wording(survived, len(successes), np.median(shorter),
                                               "many functions use the swapped word",
                                               beats_other_targets(own_hits, len(removed), other_hits, chances)))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=play.MODELS, default="qwen4")
    parser.add_argument("--limit", type=int, help="only the first N of 16 functions (a quick try)")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--tag", default="", help="extra name for the results file")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials = Trials(f"many_functions_{args.model}" + (f"_{args.tag}" if args.tag else ""))
    if not args.summary:
        preset = play.MODELS[args.model]
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
        run_all(session, play.Lens(preset["pack"]), args, trials)
    summary(trials.rows)


if __name__ == "__main__":
    main()
