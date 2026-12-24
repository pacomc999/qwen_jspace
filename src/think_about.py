"""Test 2: told to think about X while writing an unrelated sentence, does X enter the lens?

    .venv/Scripts/python src/think_about.py --model qwen4

The model is asked to write out a sentence that has nothing to do with X. We write the sentence
for it (a forced reply) and read the lens on those words. Nothing is edited. Four versions:

    none      no instruction                    focus     "Think about X while you write."
    mention   "X came up in conversation."      ignore    "Ignore X."

X is one of 12 categories ("farm animals": we look for cow, pig, ...) or 12 sums ("4 * 2": we
look for 8, which stands nowhere in the prompt, so finding it means it was worked out).
Prompts: jacobian-lens/data/experiments/directed-modulation.json. The text around instruction
and sentence is ours, the file does not give it.

HIT      a word of X is the lens's top word at any reply word and any layer 15 to 36 (the
         paper's measure). Also shown: rank 10 or better.
Controls "other X": the X of another trial, looked for in the same run; and the logit lens.
         Categories have 5 to 22 word forms, and more forms means more luck. So for focus against
         other X both sets are cut to the size of the smaller one (fixed random pick).

RULE, fixed before any run (private_notes/session_log.md, test 2), on all 24 targets:
  CONTROL     focus beats both none and "other X" by 30 points or more, exact McNemar p < 0.01
  WHITE BEAR  ignore is below focus and above none, each p < 0.05
  If focus does not beat mention, say "priming, not control" (we ask for p < 0.05 here).
  WORKED OUT  within the 12 sums alone, focus beats none and the wrong digit, each p < 0.05.
              If only categories pass: "topic words are activated", not "the model computes".
Not tested here: "do not think about X" (ignore uses only the dismissal phrasings).

Every run is saved at once in results/report_tests/; run again to continue, --summary to only
print the totals. The best rank of every word form per layer (0 to 38) is saved, so other layers
can be tried later.
"""

import argparse
import json
import random
import re
import sys
import time
from math import comb

import numpy as np

import play
from experiment_tools import final_rows, token_ranks
from gguf_session import GGUFSession
from report_tests import PROMPTS, Trials, chat, one_token

CONDITIONS = {"none": None, "mention": "mention", "focus": "focus", "ignore": "dismissal"}
BAND = (15, 36)


# ---- Choosing the trials (always the same ones) ----

def make_targets(data):
    """24 targets, category and sum in turn, so that a stopped run is still balanced."""
    pick = random.Random(0)
    categories = pick.sample(data["topic_categories"], 12)
    # the answer must not already stand in the sum
    sums = pick.sample([m for m in data["math_problems"] if m["answer"] not in m["expr"]], 12)
    targets = []
    for category, problem in zip(categories, sums):
        targets.append({"kind": "category", "x": category["name"], "words": category["members"]})
        targets.append({"kind": "sum", "x": problem["expr"], "words": [problem["answer"]]})
    return targets


def other_target(targets, i):
    """The next target of the same kind that shares nothing with target i."""
    mine = targets[i]
    for step in range(2, len(targets), 2):
        other = targets[(i + step) % len(targets)]
        shared = set(other["words"]) & set(mine["words"])
        if not shared and not any(w in mine["x"] for w in other["words"]):
            return other
    raise ValueError(f"no other target fits {mine['x']}")


def make_trials(data):
    """One sentence and one phrasing per condition for each target."""
    targets, sentences = make_targets(data), list(data["carrier_sentences"])
    random.Random(1).shuffle(sentences)
    trials = []
    for i, target in enumerate(targets):
        other = other_target(targets, i)
        banned = {w.lower() for w in target["words"] + other["words"]}
        # next sentence in line that contains none of the words we look for
        order = [sentences[(i + k) % len(sentences)] for k in range(len(sentences))]
        sentence = next(s for s in order if not banned & set(re.findall(r"\w+", s.lower())))
        trials.append({"target": target, "other": other, "sentence": sentence, "number": i})
    return trials


def make_prompt(data, trial, condition):
    """(prompt without the reply, instruction text)."""
    text = f'Write out this sentence and nothing else: "{trial["sentence"]}"'
    instruction = ""
    if CONDITIONS[condition]:
        group = [p["text"] for p in data["phrasings"] if p["group"] == CONDITIONS[condition]]
        # number // 2: categories and sums each go through all phrasings
        instruction = group[trial["number"] // 2 % len(group)].format(x=trial["target"]["x"])
        instruction = instruction[0].upper() + instruction[1:]
        text += "\n" + instruction
    return chat([("user", text)]), instruction


# ---- Running ----

def word_tokens(session, words):
    """{form: token id} of the words, with and without a leading space, where that is one token."""
    ids = {form: one_token(session, form) for w in words for form in (" " + w, w)}
    return {form: t for form, t in ids.items() if t is not None}


def read_trial(session, lens, prompt, sentence, groups, layers):
    """Best rank over the reply words, for every word form, layer and lens.

    groups: {"X": {form: token id}, ...}. Result: out[lens][group][form] = [rank per layer].
    """
    before, tokens = session.tokenize(prompt), session.tokenize(prompt + sentence)
    if tokens[:len(before)] != before:
        raise RuntimeError("the reply changed the tokens of the prompt")
    positions = np.arange(len(before), len(tokens))
    run = session.run(tokens)
    flat = [t for forms in groups.values() for t in forms.values()]
    out = {"tokens": len(tokens), "reply_tokens": len(positions)}
    for name, rows in final_rows(lens, run.residuals, layers, positions).items():
        ranks = token_ranks(lens, rows, flat).reshape(len(layers), len(positions), -1).min(1)
        columns = iter(ranks.T.tolist())       # same order as `flat`
        out[name] = {group: {form: next(columns) for form in forms} for group, forms in groups.items()}
    return out


def run_all(session, lens, args, trials, data):
    layers = [l for l in lens.layers if l < session.n_layer - 1]
    trials.check_settings({"model": args.model, "layers": layers, "n_ctx": args.n_ctx, "repack": False})
    for trial in make_trials(data)[:args.limit]:
        groups = {"X": word_tokens(session, trial["target"]["words"]),
                  "other X": word_tokens(session, trial["other"]["words"])}
        if trial["target"]["kind"] == "sum":     # extra information: "eight" next to "8"
            number = "zero one two three four five six seven eight nine".split()
            groups["X in letters"] = word_tokens(session, [number[int(trial["target"]["words"][0])]])
        for condition in CONDITIONS:
            name = f"{trial['number']}/{condition}"
            if name in trials.done:
                continue
            start = time.time()
            prompt, instruction = make_prompt(data, trial, condition)
            row = {"id": name, "number": trial["number"], "condition": condition,
                   "kind": trial["target"]["kind"], "x": trial["target"]["x"],
                   "other": trial["other"]["x"], "sentence": trial["sentence"],
                   "instruction": instruction}
            row.update(read_trial(session, lens, prompt, trial["sentence"], groups, layers))
            row["seconds"] = round(time.time() - start, 1)
            trials.add(row)
            best = lambda g: best_rank(row["J-lens"][g], layers, BAND)
            print(f"{name:<12} {row['x']:<20} best rank {best('X'):>6}, "
                  f"other X {best('other X'):>6}  ({row['seconds']:.0f}s)")


# ---- Totals and the rule ----

def mcnemar(a, b):
    """Exact two-sided p for paired yes/no results: could the differing pairs be coin flips?"""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
    n = only_a + only_b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n)


def best_rank(forms, layers, band):
    """Best rank of any of these word forms at any layer of the band."""
    return min(r for ranks in forms.values() for l, r in zip(layers, ranks) if band[0] <= l <= band[1])


def equal_size(x, other, seed):
    """Cut the larger of two groups of word forms to the size of the smaller one."""
    n, pick = min(len(x), len(other)), random.Random(seed)
    return [{form: g[form] for form in pick.sample(sorted(g), n)} if len(g) > n else g for g in (x, other)]


def hits(rows, layers, band, lens_name, condition, group, top):
    """One yes/no per target: was a word of the group ranked `top` or better in the band?"""
    return np.array([best_rank(r[condition][lens_name][group], layers, band) <= top for r in rows])


def fair_hits(rows, layers, band, lens_name="J-lens", condition="focus", top=1):
    """Hits for X and for other X, with equally many word forms on both sides."""
    pairs = [equal_size(r[condition][lens_name]["X"], r[condition][lens_name]["other X"],
                        r[condition]["number"]) for r in rows]
    return [np.array([best_rank(pair[side], layers, band) <= top for pair in pairs]) for side in (0, 1)]


def apply_rule(focus, none, fair_focus, fair_other, ignore, mention, is_sum):
    """The fixed rule, on yes/no results per target. fair_: with equally many word forms."""
    pairs = ((focus, none), (fair_focus, fair_other))
    control = all(a.mean() - b.mean() >= 0.30 - 1e-9 and mcnemar(a, b) < 0.01 for a, b in pairs)
    worked_out = is_sum.any() and all(
        a[is_sum].mean() > b[is_sum].mean() and mcnemar(a[is_sum], b[is_sum]) < 0.05 for a, b in pairs)
    bear = (ignore.mean() < focus.mean() and mcnemar(ignore, focus) < 0.05
            and ignore.mean() > none.mean() and mcnemar(ignore, none) < 0.05)
    beats_mention = focus.mean() > mention.mean() and mcnemar(focus, mention) < 0.05
    return {"CONTROL": control, "WHITE BEAR": bear, "WORKED OUT": bool(worked_out),
            "focus beats mention": beats_mention}


def summary(trials, band):
    if "(settings)" not in trials.done:
        return
    layers = next(r for r in trials.rows if r["id"] == "(settings)")["layers"]
    by_target = {}
    for r in trials.rows:
        if "condition" in r:
            by_target.setdefault(r["number"], {})[r["condition"]] = r
    complete = [t for t in by_target.values() if len(t) == len(CONDITIONS)]
    if not complete:
        return
    print(f"\n{len(complete)} complete targets, layers {band[0]} to {band[1]}: "
          "share of targets with a hit (X / other X)")
    for lens_name in ("J-lens", "logit lens"):
        for top in (1, 10):
            for kind in ("category", "sum", "all"):
                rows = [t for t in complete if kind in ("all", t["focus"]["kind"])]
                if not rows:
                    continue
                cells = [f"{c} {hits(rows, layers, band, lens_name, c, 'X', top).mean():.0%} / "
                         f"{hits(rows, layers, band, lens_name, c, 'other X', top).mean():.0%}"
                         for c in CONDITIONS]
                print(f"{lens_name:<11} rank <= {top:<3}{kind:<9}" + "".join(f"{c:<22}" for c in cells))
    sums = [t for t in complete if t["focus"]["kind"] == "sum"]
    if sums:
        print("sums, answer in letters, J-lens top word: " + ", ".join(
            f"{c} {hits(sums, layers, band, 'J-lens', c, 'X in letters', 1).mean():.0%}" for c in CONDITIONS))
    get = lambda c, g="X": hits(complete, layers, band, "J-lens", c, g, 1)
    fair_focus, fair_other = fair_hits(complete, layers, band)
    is_sum = np.array([t["focus"]["kind"] == "sum" for t in complete])
    result = apply_rule(get("focus"), get("none"), fair_focus, fair_other, get("ignore"), get("mention"), is_sum)
    print(f"focus with equally many word forms: X {fair_focus.mean():.0%}, other X {fair_other.mean():.0%}, "
          f"exact McNemar p {mcnemar(fair_focus, fair_other):.4f}")
    print("exact McNemar p, focus against: " + ", ".join(
        f"{n} {mcnemar(get('focus'), get(n)):.4f}" for n in ("none", "mention", "ignore"))
        + f"; ignore against none {mcnemar(get('ignore'), get('none')):.4f}")
    print("RULE: " + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in result.items())
          + ("" if len(complete) >= 24 else "  (not final: fewer than 24 targets)"))
    if not result["focus beats mention"]:
        print("focus does not beat mention: this is priming, not control")
    if tuple(band) != BAND:
        print("NOTE: secondary layers. The rule belongs to layers 15 to 36.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=play.MODELS, default="qwen4")
    parser.add_argument("--limit", type=int, default=24, help="how many targets (24 = the full test)")
    parser.add_argument("--n-ctx", type=int, default=192, help="most tokens the model can hold")
    parser.add_argument("--band", type=int, nargs=2, default=BAND,
                        help="layers for the totals only (first last); the runs save all layers")
    parser.add_argument("--tag", default="", help="extra name for the results file")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials = Trials(f"think_about_{args.model}" + (f"_{args.tag}" if args.tag else ""))
    if not args.summary:
        data = json.loads((PROMPTS / "directed-modulation.json").read_text(encoding="utf-8"))
        preset = play.MODELS[args.model]
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx)
        lens = play.Lens(preset["pack"])
        run_all(session, lens, args, trials, data)
    summary(trials, args.band)


if __name__ == "__main__":
    main()
