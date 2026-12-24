"""Finding 48: does a swap work better along J-lens directions than along logit lens directions?

    .venv/Scripts/python src/j_against_logit.py --model qwen4

The J-lens gives every word a direction in h by following h through all later layers. The logit lens
skips those layers. If the J directions are the ones the model really uses, swapping along them
should change the answer more.

Logit direction of a word: Qwen 4's last step is not linear, so we average the gradient of the word's
logit lens score, as the J-lens does, over 8 WikiText prompts that no other test here uses (positions
from 16 on). Used only if two halves of the prompts agree (median cosine 0.9 or more).

Questions: the confirm half of swap_layer_scan.py (odd places). Edit: exchange the hidden word and the
swap word, layers 15 to 36, double strength, prompt only, never "Fact". Versions, each with its own
shuffled twin:
    J                                       the swap along J directions
    logit                                   the swap along logit lens directions
    logit, equal length                     its recorded change, made as long as J's in every layer
    J, answers removed                      J's recorded change without the J AND logit directions of
                                            both answers
    logit, answers removed, equal length    the same for logit, then made as long as that J change
Score: change in log p(new answer) - log p(old answer), all spellings added up. Gain = the score
minus that of the shuffled twin.

RULE, fixed before any run (private_notes/session_log.md, finding 48), paired sign-flip tests:
  J MORE CAUSAL       J gains more than logit, as it is AND at equal length, p < 0.01 each
  LOGIT MORE CAUSAL   the same the other way round
  PARTLY              only one of the two comparisons
  NO DIFFERENCE SHOWN neither
  "J's lead is not only a push on the answer"
                      said only if J also gains more with the answers removed, p < 0.01
                      A failure there "cannot be judged" if J's change became more than 25% shorter
                      It says nothing about the new word: J may only take the old word out better
  Opposite winners in the two comparisons read DEPENDS ON LENGTH. Fewer than 15 usable questions
  CANNOT BE JUDGED. A win holds for layers 15 to 36 only.

Every question is saved at once in results/report_tests/; run again to continue, --summary to
only print the totals.
"""

import argparse
import json
import sys
import time
import zlib
from functools import lru_cache

import numpy as np

import play
from experiment_tools import (MOST_REMOVED, answer_starts, change_sizes, logit_directions, only_from,
                              recorded, replay, run_to_answer, shorter_text, shuffled_replay, sign_flip_p, without_words)
from gguf_session import GGUFSession
from prefix_test import load_questions, measured
from report_tests import Trials, one_token
from workspace_layers import CORPUS

BAND, SCALE, NEW_WORDS, FEWEST = (15, 36), 2, 3, 15
FIRST_PROMPT, N_TOKENS, POSITIONS = 950, 100, range(16, 100, 4)
KINDS = ("J", "logit", "logit, equal length", "J, answers removed", "logit, answers removed, equal length")
VERSIONS = [name for kind in KINDS for name in (kind, f"{kind}, shuffled")]


# ---- Logit lens directions ----

class LogitWords:
    """Gives a word's logit lens direction under the same name as the J-lens does: concept()."""

    def __init__(self, lens, states):
        self.lens, self.states = lens, states       # states: {layer: [n, width]}
        self.concept = lru_cache(maxsize=1000)(self._concept)

    def _concept(self, layer, token):
        return logit_directions(self.lens, self.states[layer], [token])[0]


def collect_states(session, layers, n_prompts, file):
    """h at some positions of the WikiText prompts: {layer: [prompts x positions, width]}. Kept on disk."""
    if not file.exists():
        lines = CORPUS.read_text(encoding="utf-8").splitlines()[FIRST_PROMPT:FIRST_PROMPT + n_prompts]
        runs = []
        for line in lines:
            tokens = session.tokenize(json.loads(line)["text"])[:N_TOKENS]
            kept = [p for p in POSITIONS if p < len(tokens)]
            states = session.run(tokens).residuals
            runs.append(np.stack([states[l][kept] for l in layers]))
        file.parent.mkdir(exist_ok=True)
        half = sum(r.shape[1] for r in runs[:len(runs) // 2])
        np.savez(file, states=np.concatenate(runs, axis=1), half=half)
    with np.load(file) as saved:
        return dict(zip(layers, saved["states"])), int(saved["half"])


def agreement(lens, states, half, tokens):
    """Cosine between the directions from the first and the second half of the prompts."""
    cosines = []
    for layer in list(states)[::5]:
        first, second = (logit_directions(lens, part, tokens) for part in (states[layer][:half], states[layer][half:]))
        cosines += list((first * second).sum(1))
    return np.array(cosines)


# ---- One question ----

def equal_length(change, model):
    """The change, scaled in every layer to the total length that `model` has there."""
    return {l: c * (np.linalg.norm(model[l]) / max(np.linalg.norm(c), 1e-12)).astype(np.float32)
            for l, c in change.items()}


def ask(session, lens, logit, question, number, layers):
    row = {"id": question["name"], "place": number}
    src, dst = (one_token(session, " " + question[k]) for k in ("intermediate", "swap_to"))
    if src is None or dst is None:
        return {**row, "skip": "a swap word is not one token"}
    old, new = (answer_starts(session, question[k]) for k in ("answer", "swap_answer"))
    if set(old) & set(new):
        return {**row, "skip": "old and new answer start with the same token"}
    prompt, clean = run_to_answer(session, question["prompt"].rstrip(), NEW_WORDS)
    row.update(prompt=prompt, clean=measured(session, clean, new, old))
    if int(np.argmax(clean.first_logits)) not in old:
        return {**row, "skip": "not right without an edit"}
    row["cosine of J and logit direction"] = round(float(np.median(
        [lens.concept(l, t) @ logit.concept(l, t) for l in layers for t in (src, dst)])), 3)

    seed, changes, versions = zlib.crc32(question["name"].encode()), {}, {}

    def run(name, edits):
        changes[name] = {}
        result = session.run(prompt, NEW_WORDS, edits=recorded(edits, changes[name]), edit_new_tokens=False)
        versions[name] = {**measured(session, result, new, old), "change": change_sizes(changes[name])}

    def edits_for(kind):
        if kind in ("J", "logit"):
            words = lens if kind == "J" else logit
            return only_from(play.swap_edits(words, src, dst, layers, clean.residuals, SCALE), 1)
        if kind == "logit, equal length":
            return replay(equal_length(changes["logit"], changes["J"]))
        if kind == "J, answers removed":
            return replay(without_words(lens, changes["J"], old + new, logit))
        trimmed = without_words(lens, changes["logit"], old + new, logit)
        return replay(equal_length(trimmed, changes["J, answers removed"]))

    for kind in KINDS:
        run(kind, edits_for(kind))
        run(f"{kind}, shuffled", shuffled_replay(changes[kind], session.n_streams, seed))
    return {**row, "versions": versions}


def run_all(session, lens, args, trials):
    layers = [l for l in lens.layers if BAND[0] <= l <= BAND[1]]
    trials.check_settings({"model": args.model, "layers": layers, "scale": SCALE, "prompts": args.prompts,
                           "first prompt": FIRST_PROMPT, "n_ctx": args.n_ctx, "repack": False})
    lens.concept = lru_cache(maxsize=1000)(lens.concept)
    questions = load_questions()
    states, half = collect_states(session, layers, args.prompts, trials.path.with_suffix("") / "states.npz")
    if "(directions)" not in trials.done:
        words = [one_token(session, " " + q["swap_to"]) for q in questions[1::2]]
        cosines = agreement(lens, states, half, [w for w in words if w is not None][:20])
        trials.add({"id": "(directions)", "median cosine of two halves": round(float(np.median(cosines)), 4),
                    "lowest": round(float(cosines.min()), 4)})
    agree = next(r for r in trials.rows if r["id"] == "(directions)")
    print(f"logit directions from two halves of the prompts: median cosine {agree['median cosine of two halves']}, "
          f"lowest {agree['lowest']}")
    if agree["median cosine of two halves"] < 0.9:
        sys.exit("below 0.9, so the directions are not settled: use --prompts 16 and another --tag")

    logit, counted = LogitWords(lens, states), 0
    for number, question in enumerate(questions):
        if number % 2 == 0:
            continue
        if args.limit and counted >= args.limit:
            break
        if question["name"] not in trials.done:
            start = time.time()
            row = ask(session, lens, logit, question, number, layers)
            row["seconds"] = round(time.time() - start, 1)
            trials.add(row)
            note = row.get("skip") or ", ".join(f"{k} {gain([row], k)[0]:+.1f}" for k in KINDS)
            print(f"{number:>3} {question['name']:<34} {note}  ({row['seconds']:.0f}s)")
        counted += "skip" not in next(r for r in trials.rows if r["id"] == question["name"])


# ---- Totals and the rule ----

def score(row, version):
    """Change in log p(new) - log p(old) against the normal run."""
    gap = lambda run: run["log p new"] - run["log p old"]
    return gap(row["versions"][version]) - gap(row["clean"])


def moved(rows, version, side):
    """Mean change of "log p new" or "log p old" against the normal run."""
    return np.mean([r["versions"][version][side] - r["clean"][side] for r in rows])


def gain(rows, kind):
    return np.array([score(r, kind) - score(r, f"{kind}, shuffled") for r in rows])


def apply_rule(rows):
    """(verdict, more than a push on the answer?, the comparisons as (what, mean, p))."""
    comparisons = [("as they are", gain(rows, "J") - gain(rows, "logit")),
                   ("at equal length", gain(rows, "J") - gain(rows, "logit, equal length")),
                   ("answers removed, equal length", gain(rows, "J, answers removed")
                    - gain(rows, "logit, answers removed, equal length"))]
    results = [(what, float(d.mean()), sign_flip_p(d)) for what, d in comparisons]
    winners = [("J" if mean > 0 else "LOGIT") if p < 0.01 else None for _, mean, p in results]
    found = [w for w in winners[:2] if w]
    if not found:
        verdict = "NO DIFFERENCE SHOWN"
    elif len(found) == 1:
        verdict = f"PARTLY: {found[0]} more causal, but only {results[winners.index(found[0])][0]}"
    elif found[0] == found[1]:
        verdict = f"{found[0]} MORE CAUSAL"
    else:
        verdict = f"DEPENDS ON LENGTH: {found[0]} wins as they are, {found[1]} at equal length"
    return verdict, winners[2] == "J", results


def summary(rows):
    used = [r for r in rows if "versions" in r]
    skips = [r["skip"] for r in rows if "skip" in r]
    print(f"\n{len(used)} questions counted; skipped: "
          + (", ".join(f"{skips.count(s)} {s}" for s in dict.fromkeys(skips)) or "none"))
    if not used:
        return
    size = lambda r, version: np.linalg.norm(list(r["versions"][version]["change"].values()))
    print(f"\n{'version':<39}{'score':>8}{'shuffled':>10}{'gain':>8}{'new on top':>12}{'shuffled':>10}{'size':>8}")
    for kind in KINDS:
        twin = f"{kind}, shuffled"
        top = [np.mean([r["versions"][v]["new on top"] for r in used]) for v in (kind, twin)]
        print(f"{kind:<39}{np.mean([score(r, kind) for r in used]):>+8.2f}{np.mean([score(r, twin) for r in used]):>+10.2f}"
              f"{gain(used, kind).mean():>+8.2f}{top[0]:>12.0%}{top[1]:>10.0%}{np.median([size(r, kind) for r in used]):>8.1f}")
    print(f"\n{'change against the normal run':<39}{'log p(new)':>12}{'shuffled':>10}{'log p(old)':>12}{'shuffled':>10}")
    for kind in KINDS:
        cells = [moved(used, version, side) for side in ("log p new", "log p old") for version in (kind, f"{kind}, shuffled")]
        print(f"{kind:<39}{cells[0]:>+12.2f}{cells[1]:>+10.2f}{cells[2]:>+12.2f}{cells[3]:>+10.2f}")
    print(f"\nJ and logit direction of the same word: middle cosine "
          f"{np.median([r['cosine of J and logit direction'] for r in used]):.2f}")
    shorter = np.median([1 - size(r, "J, answers removed") / size(r, "J") for r in used])
    print(f"answers removed: J's change became {shorter_text(shorter)}")
    print(f"length of the logit change as a share of J's, before scaling: "
          f"{np.median([size(r, 'logit') / size(r, 'J') for r in used]):.2f}")
    missing = "" if len(used) + len(skips) == 45 else "  (not final: questions are missing)"
    if len(used) < FEWEST:
        print(f"RULE: CANNOT BE JUDGED, only {len(used)} usable questions" + missing)
        return
    verdict, not_only_push, results = apply_rule(used)
    for what, mean, p in results:
        print(f"  J gain minus logit gain, {what}: {mean:+.2f}, p {p:.4f}")
    if verdict == "J MORE CAUSAL":
        verdict += ("; J's lead is not only a push on the answer" if not_only_push else
                    "; whether J's lead is only a push on the answer cannot be judged" if shorter > MOST_REMOVED else
                    "; J's lead may be only a push on the answer")
    print(f"RULE (layers 15 to 36): {verdict}" + missing)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["qwen4"], default="qwen4")
    parser.add_argument("--limit", type=int, help="stop after this many counted questions (a quick try)")
    parser.add_argument("--prompts", type=int, default=8, help="WikiText prompts for the logit directions")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--tag", default="", help="extra name for the results file")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials = Trials(f"j_against_logit_{args.model}" + (f"_{args.tag}" if args.tag else ""))
    if not args.summary:
        preset = play.MODELS[args.model]
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
        run_all(session, play.Lens(preset["pack"]), args, trials)
    summary(trials.rows)


if __name__ == "__main__":
    main()
