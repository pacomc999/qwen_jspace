"""Swap a hidden word at ONE layer: does the old word come back in the layers after it?

    .venv/Scripts/python src/one_layer_swap.py

Our swaps edit 22 layers in a row. If later layers would write the old word again after a single swap,
the word directions behave like a live display; if nothing restores it, that is what a memory would do.
The question is Paco's own. The paper has no such test, so it never counts in the scorecard.

Questions: the 21 counted ones of english_words.py ("Nach fuenf kommt" -> six swapped for four), with the
same partners and unrelated words. That test must have been run: its saved rows are read here.
Runs per question: normal, then at each layer L of 20, 25, 28, 31 (single strength, prompt only, never
the first token):
    swap        old English word <-> new English word
    twin        the change the swap made, with its numbers shuffled: a push without a meaning
    unrelated   old English word <-> a word that has nothing to do with the question
The English word enters the lens around layer 30, so layers 28 and 31 decide; 20 and 25 only describe.

What is measured, at every layer l after L, up to 35:
    d = the change made at L          D = state of the edited run at l minus state of the normal run at l
    s(word, x) = the lens score of the word for x at layer l, minus the mean score of all words
    K(word) = sum of s(word, D) / sum of s(word, d), sums over questions: 1 = the change is still there
              in full, 0 = back to normal
    T       = sum of (D . d) / sum of (d . d) for the twin: how much of any push is left
The session returns a layer's state BEFORE the edit at that layer, so D starts at layer L + 1.

RULE, fixed before any run (private_notes/session_log.md, "One layer swap"), for 28 and 31 apart, read at
L + 4, at the last prompt word. A question counts at L only if the normal run shows the old word there
(rank 50 or better, and better than the new word). 90% intervals draw whole unordered word pairs.
    COMES BACK    K(old) at most 0.50, upper end below 0.75, and T - K(old) at least 0.25, lower end above 0
    STAYS OUT     K(old) at least 0.80, lower end above 0.60
    PARTLY BACK   anything else
    USED          the answers move more than with the twin, p < 0.05 (sign-flip over word pairs)
  CANNOT BE JUDGED with fewer than 10 questions or 6 word pairs. No verdict if the twin's T at L + 1 is not
  between 0.8 and 1.2: then a change is not simply carried along, and K has no fixed meaning.

Every question is saved at once; run again to continue, --summary to only print the totals. No effect is
printed before the run is complete. A quick check on one question that does not count: --smoke.
"""

import argparse
import json
import sys
import time
import zlib

import numpy as np

import play
from english_words import WordDirections, grouped_p
from experiment_tools import answer_starts, only_from, recorded, shuffled_replay, token_ranks
from gguf_session import GGUFSession
from list_capacity import word_pools
from prefix_test import measured
from report_tests import ROOT, Trials, one_token
from swap_layer_scan import unrelated_word

EDIT_LAYERS, DECIDING, LAST_LAYER, LATER = (20, 25, 28, 31), (28, 31), 35, 4
VERSIONS, WORDS = ("swap", "twin", "unrelated"), ("old", "new", "unrelated")
STRENGTH, NEW_WORDS = 1, 3
MOST_RANK, FEWEST, FEWEST_PAIRS = 50, 10, 6
SMOKE_QUESTION = "spanish-opposite-big"
SPOTS = ("last", "all")                         # the last prompt word, and the mean over all edited words


# ---- The questions, from the saved rows of english_words.py ----

def load_rows():
    file = ROOT / "results" / "report_tests" / "english_words_qwen4.jsonl"
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]


def questions(rows, smoke=False):
    """The normal rows of the counted questions, or of the one question for the quick check."""
    counted = next(r for r in rows if r["id"] == "(choice)")["names"]
    if smoke:
        assert SMOKE_QUESTION not in counted
    normal = {r["name"]: r for r in rows if r["id"].startswith("normal")}
    return [normal[name] for name in ([SMOKE_QUESTION] if smoke else counted)]


def pick_unrelated(session, item, pool):
    """The same unrelated word as in english_words.py: same function, same seed."""
    as_question = {"intermediate": item["english"], "swap_to": item["new english"], "answer": item["answer"],
                   "swap_answer": item["new answer"], "prompt": item["prompt"]}
    return unrelated_word(session, as_question, pool, zlib.crc32(item["name"].encode()))


# ---- One question: 13 runs ----

def mean_word_row(lens, size=8192):
    """The mean of all rows of the word matrix."""
    total = np.zeros(lens.unembed.shape[1], np.float64)
    for start in range(0, len(lens.unembed), size):
        total += lens.unembed[start:start + size].astype(np.float32).sum(0, dtype=np.float64)
    return (total / len(lens.unembed)).astype(np.float32)


def edited_runs(session, lens, item, prompt, clean, tokens):
    """{(L, version): (run, change made at L)} for every edited layer and version."""
    words, runs = WordDirections(lens, EDIT_LAYERS, tokens), {}
    old, new, unrelated = tokens
    seed = zlib.crc32(item["name"].encode())

    def run(layer, version, edits):
        changes = {}
        result = session.run(prompt, NEW_WORDS, edits=recorded(edits, changes), edit_new_tokens=False)
        runs[layer, version] = (result, changes[layer])

    def swap(layer, target):
        return only_from(play.swap_edits(words, old, target, [layer], clean.residuals, STRENGTH), 1)

    for layer in EDIT_LAYERS:
        run(layer, "swap", swap(layer, new))
        run(layer, "twin", shuffled_replay({layer: runs[layer, "swap"][1]}, session.n_streams, seed))
        run(layer, "unrelated", swap(layer, unrelated))
    return runs


def lens_readings(lens, clean, runs, tokens, mean_row):
    """Everything the summary needs, per run and later layer (see the measures at the top of this file)."""
    directions = lens.unembed[list(tokens)].astype(np.float32) - mean_row       # [3 words, d]
    out = {key: {"layers": [], "D": {s: [] for s in SPOTS}, "d": {s: [] for s in SPOTS},
                 "D.d": {s: [] for s in SPOTS}, "d.d": {s: [] for s in SPOTS}} for key in runs}
    rank_rows, rank_places = [], []
    for layer in range(min(EDIT_LAYERS), LAST_LAYER + 1):
        J, normal = lens.J(layer), clean.residuals[layer]
        rank_rows.append(J @ normal[-1])
        rank_places.append(("normal", layer))
        for key, (run, change) in runs.items():
            if layer < key[0]:
                continue
            # at layer L itself D is 0: the state is stored before the edit
            difference, note = run.residuals[layer] - normal, out[key]
            note["layers"].append(layer)
            for spot, part in (("last", slice(-1, None)), ("all", slice(1, None))):
                note["D"][spot].append((directions @ (J @ difference[part].mean(0))).tolist())
                note["d"][spot].append((directions @ (J @ change[part].mean(0))).tolist())
                note["D.d"][spot].append(float((difference[part] * change[part]).sum()))
                note["d.d"][spot].append(float((change[part] ** 2).sum()))
            if layer > key[0]:
                rank_rows.append(J @ run.residuals[layer][-1])
                rank_places.append((key, layer))
    # --- Ranks of the three words, with one pass over all words ---
    ranks = {}
    for (key, layer), row in zip(rank_places, token_ranks(lens, np.stack(rank_rows), tokens).tolist()):
        ranks.setdefault(key, {})[str(layer)] = row
    return out, ranks


def ask(session, lens, item, pool, mean_row):
    old_answer, new_answer = (answer_starts(session, item[k]) for k in ("answer", "new answer"))
    other = pick_unrelated(session, item, pool)
    tokens = [one_token(session, " " + w) for w in (item["english"], item["new english"], other)]
    clean = session.run(item["prompt"], NEW_WORDS)
    runs = edited_runs(session, lens, item, item["prompt"], clean, tokens)
    readings, ranks = lens_readings(lens, clean, runs, tokens, mean_row)
    row = {"id": item["name"], "english": item["english"], "new english": item["new english"],
           "unrelated word": other, "language": item["language"],
           "clean": measured(session, clean, new_answer, old_answer), "clean before": item["clean"],
           "normal ranks": ranks["normal"], "runs": {}}
    for (layer, version), (run, change) in runs.items():
        row["runs"][f"{layer} {version}"] = {
            **measured(session, run, new_answer, old_answer), **readings[layer, version],
            "ranks": ranks[layer, version],
            # for the quick check: these two must be 0
            "difference at L": float(np.abs(run.residuals[layer] - clean.residuals[layer]).max()),
            "change at the first word": float(np.abs(change[0]).max())}
    return row


def run_all(session, lens, args, trials, saved_rows):
    trials.check_settings({"layers": EDIT_LAYERS, "last layer": LAST_LAYER, "strength": STRENGTH,
                           "new words": NEW_WORDS, "n_ctx": args.n_ctx, "smoke": args.smoke, "repack": False})
    pool, mean_row = word_pools(session)["concepts"], mean_word_row(lens)
    saved_word = {r["name"]: r["unrelated word"] for r in saved_rows if r["id"].startswith("swap ")}
    items = questions(saved_rows, args.smoke)
    for number, item in enumerate(items, 1):
        if item["name"] in trials.done:
            continue
        start = time.time()
        row = ask(session, lens, item, pool, mean_row)
        if row["unrelated word"] != saved_word.get(item["name"], row["unrelated word"]):
            sys.exit(f"{item['name']}: not the unrelated word of english_words.py")
        row["seconds"] = round(time.time() - start, 1)
        trials.add(row)
        print(f"{number} of {len(items)}: {item['name']} saved  ({row['seconds']:.0f}s)")


# ---- The measures, over all counted questions ----

def pair_of(row):
    """Six for four and four for six are the same pair."""
    return " / ".join(sorted((row["english"], row["new english"])))


def present(row, layer):
    """Does the normal run show the old word at this layer, and before the new one?"""
    old, new, _ = row["normal ranks"][str(layer)]
    return old <= MOST_RANK and old < new


def part(row, layer, version, later, what, spot="last"):
    """One saved number, or three (one per word), of one run at one later layer."""
    run = row["runs"][f"{layer} {version}"]
    return np.array(run[what][spot][run["layers"].index(later)])


def draws(rows, tries=10000, seed=0):
    """How often each question is used: first line once each, then draws of whole word pairs."""
    names, group = np.unique([pair_of(r) for r in rows], return_inverse=True)
    picks = np.random.default_rng(seed).integers(0, len(names), (tries, len(names)))
    counts = np.stack([(picks == i).sum(1) for i in range(len(names))], axis=1)
    return np.vstack([np.ones(len(rows), int), counts[:, group]])


def kept(rows, layer, version, later, word, weights, spot="last"):
    """K for one word, or for "gap" (the swapped-in word minus the old one), for every draw."""
    target = 2 if version == "unrelated" else 1
    pick = {"old": np.eye(3)[0], "new": np.eye(3)[target], "gap": np.eye(3)[target] - np.eye(3)[0]}[word]
    D, d = (weights @ np.array([part(r, layer, version, later, what, spot) @ pick for r in rows]) for what in "Dd")
    return D / d


def push_left(rows, layer, version, later, weights, spot="last"):
    """T: how much of the change is left along its own direction, for every draw."""
    top, bottom = (weights @ np.array([part(r, layer, version, later, what, spot) for r in rows]) for what in ("D.d", "d.d"))
    return top / bottom


def with_range(values):
    """(value, low, high): the first is the real one, the others are the draws."""
    low, high = np.nanquantile(values[1:], [0.05, 0.95])
    return float(values[0]), float(low), float(high)


def right_signs(rows, layer, version, later):
    """The swap must push the old word down and the other word up, or K means nothing."""
    total = sum(part(r, layer, version, later, "d") for r in rows)
    return total[0] < 0 < total[2 if version == "unrelated" else 1]


def answer_moves(rows, layer):
    """(mean, p): how much further the answers move with the swap than with its twin."""
    gap = lambda r, version: r["runs"][f"{layer} {version}"]["log p new"] - r["runs"][f"{layer} {version}"]["log p old"]
    more = np.array([gap(r, "swap") - gap(r, "twin") for r in rows])
    return float(more.mean()), grouped_p(more, [pair_of(r) for r in rows])


def verdict(rows, layer):
    """(verdict, notes) for one deciding layer. rows: only the questions that count there."""
    pairs = {pair_of(r) for r in rows}
    if len(rows) < FEWEST or len(pairs) < FEWEST_PAIRS:
        return f"CANNOT BE JUDGED: {len(rows)} questions, {len(pairs)} word pairs", []
    later, weights = layer + LATER, draws(rows)
    if not right_signs(rows, layer, "swap", later):
        return "CANNOT BE JUDGED: the change does not swap the words in the later layer's lens", []
    gate = push_left(rows, layer, "twin", layer + 1, weights)[0]
    if not 0.8 <= gate <= 1.2:
        return f"NO VERDICT: one layer on, {gate:.2f} of a shuffled push is left, so nothing is simply carried along", []

    # --- Does the old word come back? ---
    old, new = (kept(rows, layer, "swap", later, w, weights) for w in ("old", "new"))
    push = push_left(rows, layer, "twin", later, weights)
    (k, low, high), (lead, lead_low, _) = with_range(old), with_range(push - old)
    notes = []
    if k <= 0.50 and high < 0.75 and lead >= 0.25 and lead_low > 0:
        result = "COMES BACK"
        other = (kept(rows, layer, "unrelated", later, "old", weights)[0]
                 if right_signs(rows, layer, "unrelated", later) else float("nan"))
        if not other <= 0.50:
            notes.append("only against this new word")
        more, more_low, _ = with_range(new - old)
        notes.append("the old word in particular is supplied again" if more >= 0.25 and more_low > 0
                     else "the later layers undo the edit, old and new word alike")
    elif k >= 0.80 and low > 0.60:
        result = "STAYS OUT"
    else:
        result = f"PARTLY BACK (K of the old word {k:.2f})"

    # --- Does the answer still depend on it? ---
    moved, p = answer_moves(rows, layer)
    used = moved > 0 and p < 0.05
    notes.append(f"{'USED' if used else 'not shown to be USED'}: answers move {moved:+.2f} more than with the twin, p {p:.4f}")
    return result, notes


# ---- Totals ----

def show(values):
    return "{:5.2f} ({:.2f} to {:.2f})".format(*with_range(values))


def layer_table(rows, layer, weights):
    print(f"  {'read at':<8}{'K old word':>23}{'K new word':>23}{'K new minus old':>23}{'T, twin':>23}{'same, swap':>12}"
          f"{'K old, unrelated':>18}{'carried on':>12}{'K old, all words':>18}")
    # the gap the swap made at L, read with the lens of L itself
    made = sum(part(r, layer, "swap", layer, "d") @ [-1, 1, 0] for r in rows)
    for later in range(layer + 1, LAST_LAYER + 1):
        carried = sum(part(r, layer, "swap", later, "D") @ [-1, 1, 0] for r in rows) / made
        print(f"  {later:<8}" + "".join(f"{show(kept(rows, layer, 'swap', later, w, weights)):>23}" for w in ("old", "new", "gap"))
              + f"{show(push_left(rows, layer, 'twin', later, weights)):>23}"
              + f"{push_left(rows, layer, 'swap', later, weights)[0]:>12.2f}"
              + f"{kept(rows, layer, 'unrelated', later, 'old', weights)[0]:>18.2f}{carried:>12.2f}"
              + f"{kept(rows, layer, 'swap', later, 'old', weights, 'all')[0]:>18.2f}"
              + ("   <- decides" if layer in DECIDING and later == layer + LATER else ""))


def rank_line(rows, layer):
    """Middle ranks of the old and the new word, normal and after the swap."""
    middle = lambda ranks: " / ".join(f"{np.median([r[i] for r in ranks]):.0f}" for i in (0, 1))
    cells = []
    for later in range(layer + 1, LAST_LAYER + 1):
        normal = [r["normal ranks"][str(later)] for r in rows]
        after = [r["runs"][f"{layer} swap"]["ranks"][str(later)] for r in rows]
        cells.append(f"{later}: {middle(normal)} -> {middle(after)}")
    print("  middle rank of old / new word, normal -> after the swap:  " + ";  ".join(cells))


def still_in_top_ten(rows, layer, at=32):
    """Of the questions whose old word is in the normal top 10 at layer 32: how many still have it after the edit?"""
    had = [r for r in rows if r["normal ranks"][str(at)][0] <= 10]
    left = {v: sum(r["runs"][f"{layer} {v}"]["ranks"][str(at)][0] <= 10 for r in had) for v in VERSIONS}
    print(f"  old word in the lens's top 10 at layer {at}: normally in {len(had)} questions, after the edit still in "
          + ", ".join(f"{n} ({v})" for v, n in left.items()))


def quick_check(row):
    """The checks the rule asks for before the full run."""
    size = lambda run: run["d.d"]["all"][0] ** 0.5
    for layer in EDIT_LAYERS:
        swap, twin = (row["runs"][f"{layer} {v}"] for v in ("swap", "twin"))
        old, new, _ = swap["d"]["last"][0]
        checks = {"state before the edit is the normal one": swap["difference at L"] == 0,
                  "first word untouched": swap["change at the first word"] == 0,
                  "old word pushed down": old < 0, "new word pushed up": new > 0,
                  "twin as long as the swap": abs(size(twin) / size(swap) - 1) < 1e-3}
        print(f"layer {layer}: " + ", ".join(f"{name} {'ok' if good else 'NO'}" for name, good in checks.items())
              + f"   (old {old:+.3f}, new {new:+.3f}, length {size(swap):.2f} and {size(twin):.2f})")
    apart = max(abs(row["clean"][k] - row["clean before"][k]) for k in ("log p old", "log p new"))
    print(f"normal run as in english_words.py: {'ok' if apart < 0.01 else 'NO'} (log p apart by {apart:.4f})")


def summary(rows, total):
    rows = [r for r in rows if "runs" in r]
    if len(rows) < total:
        print(f"{len(rows)} of {total} questions done; nothing is shown before the run is complete")
        return
    results = {}
    for layer in EDIT_LAYERS:
        used = [r for r in rows if present(r, layer)]
        print(f"\nSWAP AT LAYER {layer}: old word present in {len(used)} of {len(rows)} questions, "
              f"{len({pair_of(r) for r in used})} word pairs")
        still_in_top_ten(rows, layer)
        if used:
            layer_table(used, layer, draws(used))
            rank_line(used, layer)
            tops = {v: sum(r["runs"][f"{layer} {v}"]["new on top"] for r in used) for v in VERSIONS}
            print("  new answer on top: " + ", ".join(f"{v} {n}" for v, n in tops.items()))
        if layer in DECIDING:
            results[layer], notes = verdict(used, layer)
            print(f"RULE, layer {layer}: {results[layer]}" + "".join(f"\n    {note}" for note in notes))
    kinds = {result.split(" (")[0].split(":")[0] for result in results.values()}
    agree = len(kinds) == 1 and kinds <= {"COMES BACK", "STAYS OUT", "PARTLY BACK"}
    print("\n" + ("28 and 31 agree" if agree else "no general sentence: name each layer"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="one question that does not count, with checks")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials, saved_rows = Trials("one_layer_swap_qwen4" + ("_smoke" if args.smoke else "")), load_rows()
    if not args.summary:
        preset = play.MODELS["qwen4"]
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
        run_all(session, play.Lens(preset["pack"]), args, trials, saved_rows)
    if args.smoke:
        quick_check(next(r for r in trials.rows if "runs" in r))
    else:
        summary(trials.rows, len(questions(saved_rows)))


if __name__ == "__main__":
    main()
