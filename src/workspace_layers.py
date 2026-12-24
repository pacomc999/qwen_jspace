"""Test 1: in which layers does the model hold a "workspace"? (read only, nothing is edited)

    .venv/Scripts/python src/workspace_layers.py --model qwen4

The paper finds three regions in Claude: early layers, a workspace (38 to 92% of the way
through) and a last region that only prepares the next word. We look for the same in three curves:

kurtosis   do a few words stick out in the lens? (excess kurtosis of all word scores)
staying    is the lens's top word at one position still the top word 1 to 5 positions later?
           Minus what shuffled positions would give (worked out exactly, no shuffling needed)
next word  is the lens's top word the word that really comes next in the text? (top 1 and top 5)

Data: 12 held-out WikiText prompts (number 900 and up), first 100 tokens, the first 4 positions
skipped. Layers 0 to 38: the last layer (39) only keeps the final token. Control: logit lens.

RULE, fixed before any run (private_notes/session_log.md, test 1):
  onset    first layer above the midpoint between the mean over layers 2 to 8 and the maximum
           (we look from layer 2 on), for kurtosis and for staying
  PASS     both onsets in layers 11 to 19, and staying drops by at least a third from its peak
           by layer 38
  PARTLY   one of the two onsets
  FAIL     neither, or no rise
  An onset only counts if the curve is higher over layers 15 to 36 than over layers 2 to 8 in at
  least 10 of the 12 prompts (same share for fewer), so that a flat noisy curve cannot pass by luck.
  Added by us, as the rule does not say: both onsets but no drop also counts as PARTLY.

Confirmation run on 12 new prompts (own results file), rule fixed before that run:

    .venv/Scripts/python src/workspace_layers.py --model qwen4 --first-prompt 912 --tag confirm

  CONFIRMED  staying, averaged over layers 24 to 36, is above its average over layers 14 to 23 in
             at least 10 of the 12 prompts
  Secondary, no verdict: the same curves after taking away each layer's mean state, the part of h
  that is the same everywhere. The mean comes from the 11 other prompts, never from the one being
  read. The lens is linear, so we take the mean away from its output, which gives the same numbers.
  This last step needs no model and starts when all 12 prompts are read.

Every prompt is saved at once in results/report_tests/; run again to continue, --summary to
only print the totals.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import play
from experiment_tools import final_rows, top_words_and_kurtosis
from gguf_session import GGUFSession
from report_tests import Trials

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "wikitext_prompts.jsonl"
FIRST_PROMPT, N_TOKENS, SKIP, FAR = 900, 100, 4, 5
CURVES = ("kurtosis", "staying", "top 1", "top 5")


# ---- Measuring one prompt ----

def staying(top, far=FAR):
    """How often the top word is the same 1 to `far` positions later, minus chance."""
    same = np.mean([np.mean(top[:-step] == top[step:]) for step in range(1, far + 1)])
    counts = np.unique(top, return_counts=True)[1]
    chance = (counts * (counts - 1)).sum() / (len(top) * (len(top) - 1))
    return float(same - chance)


def measure_prompt(session, lens, text, layers, keep=None):
    """All curves for one prompt, one number per layer.

    keep: a dict that receives what the mean state step needs later (confirmation run only).
    """
    tokens = session.tokenize(text)
    run = session.run(tokens[:N_TOKENS])
    # positions where we also know which word really comes next
    positions = np.arange(SKIP, min(N_TOKENS, len(tokens) - 1))
    next_words = np.array(tokens)[positions + 1]
    row = {"positions": len(positions)}
    lens_rows = final_rows(lens, run.residuals, layers, positions)
    if keep is not None:
        keep.update(mean_state=np.stack([run.residuals[l][positions].mean(0) for l in layers]),
                    rows=lens_rows["J-lens"].reshape(len(layers), len(positions), -1), next_words=next_words)
    for name, rows in lens_rows.items():
        ids, kurtosis = top_words_and_kurtosis(lens, rows)
        ids = ids.reshape(len(layers), len(positions), -1)
        row[name] = {
            "kurtosis": [round(float(k), 3) for k in kurtosis.reshape(len(layers), -1).mean(1)],
            "staying": [round(staying(top[:, 0]), 4) for top in ids],
            "top 1": [round(float(np.mean(top[:, 0] == next_words)), 4) for top in ids],
            "top 5": [round(float(np.mean((top == next_words[:, None]).any(1))), 4) for top in ids],
            "top words": ids[:, :, 0].tolist()}
    return row


def without_mean(lens, trials, folder, numbers):
    """The J-lens curves again, after taking away the mean over all OTHER prompts, layer by layer."""
    saved = lambda number, what: np.load(folder / f"prompt_{number}.npz")[what]
    means = {n: saved(n, "rows").mean(1, dtype=np.float64) for n in numbers}       # [layers, d] each
    for number in numbers:
        if f"without mean {number}" in trials.done:
            continue
        start = time.time()
        others = np.mean([means[n] for n in numbers if n != number], axis=0)
        rows, next_words = saved(number, "rows"), saved(number, "next_words")
        n_layers, n_positions, width = rows.shape
        centred = (rows - others[:, None]).astype(np.float32).reshape(-1, width)
        ids, kurtosis = top_words_and_kurtosis(lens, centred)
        ids = ids.reshape(n_layers, n_positions, -1)
        trials.add({"id": f"without mean {number}", "mean from": [n for n in numbers if n != number],
                    "without mean": {
                        "kurtosis": [round(float(k), 3) for k in kurtosis.reshape(n_layers, -1).mean(1)],
                        "staying": [round(staying(top[:, 0]), 4) for top in ids],
                        "top 1": [round(float(np.mean(top[:, 0] == next_words)), 4) for top in ids],
                        "top 5": [round(float(np.mean((top == next_words[:, None]).any(1))), 4) for top in ids],
                        "top words": ids[:, :, 0].tolist()}})
        print(f"prompt {number} without the mean of the others  ({time.time() - start:.0f}s)")


# ---- The rule ----

def onset(curve, layers):
    """First layer above the midpoint between layers 2 to 8 and the maximum (None: no rise)."""
    curve = np.asarray(curve)
    start = np.mean([v for v, l in zip(curve, layers) if 2 <= l <= 8])
    later = [(l, v) for l, v in zip(layers, curve) if l >= 2]
    peak = max(v for _, v in later)
    if peak <= start:
        return None
    return next(l for l, v in later if v > (start + peak) / 2)


def rises(rows, lens_name, curve, layers):
    """In how many prompts is the curve higher over layers 15 to 36 than over layers 2 to 8?"""
    middle = [i for i, l in enumerate(layers) if 15 <= l <= 36]
    early = [i for i, l in enumerate(layers) if 2 <= l <= 8]
    curves = [np.array(r[lens_name][curve]) for r in rows]
    return sum(c[middle].mean() > c[early].mean() for c in curves)


def verdict(rows, layers, lens_name="J-lens"):
    """Apply the fixed rule to the prompts' average curves."""
    curves = average(rows, lens_name)
    onsets = {name: onset(curves[name], layers) if rises(rows, lens_name, name, layers) >= len(rows) * 10 / 12
              else None for name in ("kurtosis", "staying")}
    good = sum(o is not None and 11 <= o <= 19 for o in onsets.values())
    stay = [v for v, l in zip(curves["staying"], layers) if l >= 2]
    drop = 1 - stay[-1] / max(stay) if max(stay) > 0 else 0.0
    word = "PASS" if good == 2 and drop >= 1 / 3 else "PARTLY" if good else "FAIL"
    return word, onsets, drop


def average(rows, lens_name):
    return {c: np.mean([r[lens_name][c] for r in rows], axis=0) for c in CURVES}


def summary(trials):
    rows = [r for r in trials.rows if "J-lens" in r]
    if not rows:
        return
    layers = next(r for r in trials.rows if r["id"] == "(settings)")["layers"]
    ours, logit = average(rows, "J-lens"), average(rows, "logit lens")
    print(f"\n{len(rows)} prompts, {sum(r['positions'] for r in rows)} positions. J-lens / logit lens")
    print(f"{'layer':>5}" + "".join(f"{c:>20}" for c in CURVES))
    for i, layer in enumerate(layers):
        cells = [f"{ours['kurtosis'][i]:.2f} / {logit['kurtosis'][i]:.2f}"]
        cells += [f"{ours[c][i]:.1%} / {logit[c][i]:.1%}" for c in CURVES[1:]]
        print(f"{layer:>5}" + "".join(f"{c:>20}" for c in cells))
    word, onsets, drop = verdict(rows, layers)
    print("\nprompts where the curve rises: " + ", ".join(
        f"{c} {rises(rows, 'J-lens', c, layers)} of {len(rows)}" for c in onsets))
    print(f"\nonset: {onsets}   staying drops {drop:.0%} from its peak by layer {layers[-1]}")
    if len(rows) > 2:    # does the onset hang on a single prompt?
        without = [verdict(rows[:i] + rows[i + 1:], layers)[1]
                   for i in range(len(rows))]
        for name in onsets:
            print(f"  {name}: onsets when leaving out one prompt: {sorted({str(o[name]) for o in without})}")
    print(f"logit lens onsets, for comparison: {verdict(rows, layers, 'logit lens')[1]}")
    print(f"RULE: {word}" + ("" if len(rows) >= 12 else "  (not final: fewer than 12 prompts)"))


def later_is_higher(rows, layers, lens_name="J-lens"):
    """Confirmation rule: in how many prompts is staying higher over layers 24 to 36 than over 14 to 23?"""
    late, middle = ([i for i, l in enumerate(layers) if a <= l <= b] for a, b in ((24, 36), (14, 23)))
    curves = [np.array(r[lens_name]["staying"]) for r in rows]
    return sum(c[late].mean() > c[middle].mean() for c in curves)


def confirmation_summary(trials):
    rows = [r for r in trials.rows if "J-lens" in r]
    layers = next(r for r in trials.rows if r["id"] == "(settings)")["layers"]
    n = later_is_higher(rows, layers)
    print(f"\nCONFIRMATION RULE: staying is higher over layers 24 to 36 than over 14 to 23 in {n} of {len(rows)} "
          + "prompts: " + (("CONFIRMED" if n >= 10 else "NOT CONFIRMED") if len(rows) == 12 else "not final"))
    centred = [r for r in trials.rows if "without mean" in r]
    if centred:
        old, new = average(rows, "J-lens"), average(centred, "without mean")
        print(f"\nsecondary: J-lens as it is / without the mean state of the other prompts\n{'layer':>5}"
              + "".join(f"{c:>20}" for c in CURVES))
        for i, layer in enumerate(layers):
            cells = [f"{old['kurtosis'][i]:.2f} / {new['kurtosis'][i]:.2f}"]
            cells += [f"{old[c][i]:.1%} / {new[c][i]:.1%}" for c in CURVES[1:]]
            print(f"{layer:>5}" + "".join(f"{c:>20}" for c in cells))
        print(f"without the mean, staying is higher late in {later_is_higher(centred, layers, 'without mean')} "
              f"of {len(centred)} prompts")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=play.MODELS, default="qwen4")
    parser.add_argument("--limit", type=int, default=12, help="how many prompts (12 = the full test)")
    parser.add_argument("--first-prompt", type=int, default=FIRST_PROMPT,
                        help="912 = the confirmation run (needs its own --tag)")
    parser.add_argument("--n-ctx", type=int, default=128,
                        help="most tokens the model can hold (small saves memory; we read 100)")
    parser.add_argument("--tag", default="", help="extra name for the results file")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    confirm = args.first_prompt != FIRST_PROMPT
    if confirm and not args.tag:
        parser.error("--first-prompt needs its own --tag, so that the old results stay as they are")
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials = Trials(f"workspace_layers_{args.model}" + (f"_{args.tag}" if args.tag else ""))
    if not args.summary:
        preset = play.MODELS[args.model]
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
        lens = play.Lens(preset["pack"])
        layers = [l for l in lens.layers if l < session.n_layer - 1]
        more = {"first prompt": args.first_prompt, "repack": False} if confirm else {}
        trials.check_settings({"model": args.model, "layers": layers, "tokens": N_TOKENS,
                               "skipped positions": SKIP, "far": FAR, "n_ctx": args.n_ctx, **more})
        folder = trials.path.with_suffix("")        # lens output per prompt, for the mean state step
        lines = CORPUS.read_text(encoding="utf-8").splitlines()[args.first_prompt:args.first_prompt + args.limit]
        for number, line in enumerate(lines, args.first_prompt):
            if f"prompt {number}" in trials.done:
                continue
            start = time.time()
            keep = {} if confirm else None
            row = measure_prompt(session, lens, json.loads(line)["text"], layers, keep)
            if confirm:
                folder.mkdir(exist_ok=True)
                np.savez(folder / f"prompt_{number}.npz", **keep)
            trials.add({"id": f"prompt {number}", **row, "seconds": round(time.time() - start, 1)})
            print(f"prompt {number}: {row['positions']} positions  ({time.time() - start:.0f}s)")
        if confirm and len(lines) == 12:
            session.close()             # the rest needs only the lens
            without_mean(lens, trials, folder, range(args.first_prompt, args.first_prompt + 12))
    summary(trials)
    if confirm:
        confirmation_summary(trials)


if __name__ == "__main__":
    main()
