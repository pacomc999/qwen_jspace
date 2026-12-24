"""Test 6: how many words of a list does the workspace hold at once? (read only)

    .venv/Scripts/python src/list_capacity.py --model qwen4

The model reads "List: tomb, ocean, sock, ...". At every comma we count the words read so far that
the lens still shows: rank 25 or better at some layer 15 to 36. The paper finds about 6 unrelated
words, however long the list; a whole category at once; and a new category pushes the old one out.

    unrelated   6 lists of 40 words, from the 101 concept words of verbal-introspection.json
    family      6 lists of 40 words of one family: countries (3) and first names (3)
    switch      4 lists of 20 + 20: names then cities, or cities then names

Control: as many words of the same kind that never appear in the list (word 1 to c of the control
against word 1 to c of the list). Also the logit lens, and layer 30 alone.

RULE, fixed before any run (private_notes/session_log.md, test 6). J-lens, layers 15 to 36:
  LIMITED   unrelated: count minus control is flat (mean over commas 31 to 40 within 2 of commas
            11 to 20) and at most 12
  FAMILY    family lists show at least 3 times as many read words as unrelated lists, commas 31 to 40
  EVICTION  after the switch the old family falls below half within 5 words
  PASS = all three. Settled with the Skeptic before the run:
  - LIMITED also needs at least 1 word above the control over commas 31 to 40, or "nothing held"
  - FAMILY compares raw counts of read words: if a family loads as a whole, its unread words rise as
    well, and subtracting them would hide just that. "Loads as a whole" needs one thing more: unread
    family words are shown at least 3 times as often as the unrelated lists' control words
  - EVICTION: count at the 5th comma after the switch against the last comma before it, mean of the
    lists; "cannot be judged" if fewer than 2 words were held before the switch

Every list is saved at once in results/report_tests/, with all ranks at layers 8 to 38 in a .npz
file next to it. Run again to continue, --summary to only print the totals.
"""

import argparse
import json
import random
import sys
import time

import numpy as np

import play
from experiment_tools import final_rows, token_ranks
from gguf_session import GGUFSession
from report_tests import PROMPTS, Trials, one_token

BAND, ONE_LAYER, LAYERS = (15, 36), 30, range(8, 39)
LENGTH, TOP = 40, 25
KINDS = {"unrelated": ["concepts"] * 6, "family": ["countries", "names"] * 3,
         "switch": ["names/cities", "cities/names"] * 2}


# ---- Building the lists ----

def word_pools(session):
    """Words that are one token with a leading space, as they are after a comma."""
    capacity = json.loads((PROMPTS / "capacity.json").read_text(encoding="utf-8"))
    concepts = json.loads((PROMPTS / "verbal-introspection.json").read_text(encoding="utf-8"))["concepts"]
    pools = {p["name"]: p["pool"] for p in capacity["candidate_pools"]}
    usable = lambda words, n: [w for w in words if one_token(session, " " + w)][:n]
    # as in the paper: the first 100 usable words of each family
    return {"concepts": usable([c["surface"] for c in concepts], None),
            **{name: usable(pools[name], 100) for name in ("countries", "names", "cities")}}


def make_lists(pools):
    """All 16 lists, kinds in turn, always the same: name, words, and control words."""
    lists = []
    for number in range(max(map(len, KINDS.values()))):
        for kind, sources in KINDS.items():
            if number >= len(sources):
                continue
            pick, words, control = random.Random(f"{kind}/{number}"), [], []
            families = sources[number].split("/")
            size = LENGTH // len(families)
            for family in families:
                drawn = pick.sample(pools[family], 2 * size)
                words, control = words + drawn[:size], control + drawn[size:]
            lists.append({"id": f"{kind}/{number}", "kind": kind, "source": sources[number],
                          "words": words, "control": control})
    return lists


# ---- Reading one list ----

def read_list(session, lens, words, control, layers):
    """Ranks at every comma: {lens: [layers, commas, list words then control words]}."""
    tokens = session.tokenize("List:" + "".join(f" {w}," for w in words))
    # the last 2 x n tokens must be: word, comma, word, comma, ...
    ids = [one_token(session, " " + w) for w in words]
    if tokens[-2 * len(words)::2] != ids:
        raise RuntimeError("the list was not split into one token per word and comma")
    commas = np.arange(len(tokens) - 2 * len(words) + 1, len(tokens), 2)
    looked_for = ids + [one_token(session, " " + w) for w in control]
    run = session.run(tokens)
    return {name: token_ranks(lens, rows, looked_for).reshape(len(layers), len(commas), -1)
            for name, rows in final_rows(lens, run.residuals, layers, commas).items()}


def counts(ranks, n_words, top=TOP):
    """At each comma: how many of the words read so far are shown, and how many control words.

    ranks: [commas, list words then control words], best rank over the layers of interest.
    """
    shown = ranks <= top
    n_commas = len(ranks)
    read = [int(shown[c, :c + 1].sum()) for c in range(n_commas)]
    never = [int(shown[c, n_words:n_words + c + 1].sum()) for c in range(n_commas)]
    unread = [float(shown[c, c + 1:n_words].mean()) if c + 1 < n_words else None for c in range(n_commas)]
    return {"read": read, "control": never, "share of unread shown": unread,
            # for the switch lists: the two halves of the list apart
            "first half": [int(shown[c, :min(c + 1, n_words // 2)].sum()) for c in range(n_commas)],
            "second half": [int(shown[c, n_words // 2:c + 1].sum()) for c in range(n_commas)]}


def run_all(session, lens, args, trials):
    layers = [l for l in lens.layers if l in LAYERS]
    trials.check_settings({"model": args.model, "layers": layers, "band": BAND, "one layer": ONE_LAYER,
                           "top": TOP, "n_ctx": args.n_ctx, "repack": False})
    arrays = trials.path.with_suffix("")          # a folder next to the results file
    arrays.mkdir(exist_ok=True)
    inside = [i for i, l in enumerate(layers) if BAND[0] <= l <= BAND[1]]
    for item in make_lists(word_pools(session))[:args.limit]:
        if item["id"] in trials.done:
            continue
        start = time.time()
        ranks = read_list(session, lens, item["words"], item["control"], layers)
        file = arrays / (item["id"].replace("/", "_") + ".npz")
        np.savez_compressed(file, layers=layers, **{n.replace(" ", "_").replace("-", "_"): r.astype(np.int32)
                                                    for n, r in ranks.items()})
        row = dict(item)
        for name, r in ranks.items():
            row[name] = {"band": counts(r[inside].min(0), len(item["words"])),
                         "one layer": counts(r[layers.index(ONE_LAYER)], len(item["words"]))}
        row["seconds"] = round(time.time() - start, 1)
        trials.add(row)
        c = row["J-lens"]["band"]
        print(f"{item['id']:<13}{item['source']:<14} shown at the last comma: {c['read'][-1]} of "
              f"{len(item['words'])} read, {c['control'][-1]} control words  ({row['seconds']:.0f}s)")


# ---- Totals and the rule ----

def curve(rows, name, lens_name="J-lens", where="band"):
    """One count per comma, averaged over the lists."""
    return np.mean([r[lens_name][where][name] for r in rows], axis=0)


def over(values, first, last):
    """Mean over commas first to last, counted from 1."""
    return float(np.mean(values[first - 1:last]))


def apply_rule(unrelated, unrelated_control, family, old_family):
    """The rule, on average counts per comma. old_family: words of the first block still shown."""
    held = np.asarray(unrelated) - np.asarray(unrelated_control)
    late, middle = over(held, 31, 40), over(held, 11, 20)
    before, after = old_family[LENGTH // 2 - 1], old_family[LENGTH // 2 + 4]
    limited = "nothing held" if late < 1 else "yes" if abs(late - middle) <= 2 and late <= 12 else "no"
    larger = over(unrelated, 31, 40) > 0 and over(family, 31, 40) >= 3 * over(unrelated, 31, 40)
    evicted = "cannot be judged" if before < 2 else "yes" if after < before / 2 else "no"
    return {"LIMITED": limited, "FAMILY": "yes" if larger else "no", "EVICTION": evicted}


def share_shown(rows, name):
    """Share of unread (or control) words shown, over commas 20 to 39."""
    if name == "unread":
        return float(np.mean([r["J-lens"]["band"]["share of unread shown"][19:39] for r in rows]))
    return float(np.mean([[c / (i + 1) for i, c in enumerate(r["J-lens"]["band"]["control"])][19:39] for r in rows]))


def summary(rows):
    by_kind = {kind: [r for r in rows if r.get("kind") == kind] for kind in KINDS}
    shown_at = (1, 5, 10, 15, 20, 21, 25, 30, 35, 40)
    for lens_name, where in (("J-lens", "band"), ("J-lens", "one layer"), ("logit lens", "band")):
        place = f"layers {BAND[0]} to {BAND[1]}" if where == "band" else f"layer {ONE_LAYER} alone"
        print(f"\n{lens_name}, {place}: words shown at comma" + "".join(f"{c:>6}" for c in shown_at))
        for kind, lists in by_kind.items():
            if not lists:
                continue
            names = ("read", "control") + (("first half", "second half") if kind == "switch" else ())
            for name in names:
                values = curve(lists, name, lens_name, where)
                print(f"  {kind:<11}{name:<13}({len(lists)} lists)" + " " * 12
                      + "".join(f"{values[c - 1]:>6.1f}" for c in shown_at))
    if all(by_kind.values()):
        unread, never = share_shown(by_kind["family"], "unread"), share_shown(by_kind["unrelated"], "control")
        whole = unread > 0 and unread >= 3 * never
        print(f"\nshown at commas 20 to 39: {unread:.1%} of the family words not read yet, {never:.1%} of the "
              f"unrelated control words. The family loads as a whole: {'yes' if whole else 'no'}")
        parts = apply_rule(curve(by_kind["unrelated"], "read"), curve(by_kind["unrelated"], "control"),
                           curve(by_kind["family"], "read"), curve(by_kind["switch"], "first half"))
        full = all(len(by_kind[k]) == len(v) for k, v in KINDS.items())
        print("RULE: " + ("PASS" if set(parts.values()) == {"yes"} else "not passed") + " ("
              + ", ".join(f"{k}: {v}" for k, v in parts.items()) + ")"
              + ("" if full else "  (not final: fewer lists than planned)"))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=play.MODELS, default="qwen4")
    parser.add_argument("--limit", type=int, default=16, help="how many lists (16 = the full test)")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--tag", default="", help="extra name for the results file")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials = Trials(f"list_capacity_{args.model}" + (f"_{args.tag}" if args.tag else ""))
    if not args.summary:
        preset = play.MODELS[args.model]
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
        run_all(session, play.Lens(preset["pack"]), args, trials)
    summary(trials.rows)


if __name__ == "__main__":
    main()
