"""Does the space at the end of Anthropic's prompts change our lens scores (report 6.4)?

Many prompts of the evaluation sets end in a space ("... is the "). run_evals.py reads the lens at
the last token, which is then a bare space instead of the last word. Song et al. (2026) found that
such spaces lower scores in another test. Here we read both places in one run: a later token cannot
change an earlier one, so the state before the space is the state of the prompt without it.

    states   run Qwen 4 (4-bit, laptop) and save the last two positions of every prompt
    score    rank the hidden words for the logit lens and our lens; --other FOLDER adds a second lens
    summary  print the scores of both places

Rule, fixed before the run:
the space MATTERS for a set if the J-lens's MRR differs by 0.05 or more between the two places, or
if the better one of J-lens and logit lens is not the same. Otherwise it DOES NOT MATTER.
Sets run in this order, as far as the time allows: order-ops, multihop, multilingual, typo, association.
Typo and association prompts have no space; they are only there for the comparison of two lenses
(association was added after the first run).
Layers 0 to 38 (run_evals.py also had 39, where llama.cpp only gives the last word).
"""

import argparse
import json
import sys
import time

import numpy as np

import play
from experiment_tools import word_slices
from gguf_session import GGUFSession
from report_tests import Trials

EVALS = play.ROOT / "jacobian-lens" / "data" / "evaluations"
SETS = ["order-ops", "multihop", "multilingual", "typo", "association"]
STATES = play.ROOT / "results" / "report_tests" / "prompt_end_qwen4"
PLACES = {"as released": -1, "without the space": -2}    # row in the saved states

# Same word lists as run_evals.py (which needs PyTorch, so it cannot be imported here)
NUMBER_WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
                "sixteen seventeen eighteen nineteen twenty twenty-one twenty-two twenty-three twenty-four").split()
OPERATION_WORDS = {
    "addition": ["+", "plus", "add", "addition", "sum"],
    "subtraction": ["-", "minus", "subtract", "subtraction", "difference"],
    "multiplication": ["*", "×", "times", "multiply", "multiplication", "product"],
    "division": ["/", "÷", "divide", "divided", "division"],
    "mod": ["%", "mod", "modulo", "remainder"],
    "squared": ["²", "^", "squared", "square"],
}


def load_set(name):
    return json.loads((EVALS / f"lens-eval-{name}.json").read_text(encoding="utf-8"))["items"]


def word_tokens(session, word, set_name):
    """Every single token that counts as this hidden word, as in run_evals.py."""
    forms = [word]
    if set_name == "order-ops":
        is_number = word.isdigit() and int(word) < len(NUMBER_WORDS)
        forms = [word, NUMBER_WORDS[int(word)]] if is_number else OPERATION_WORDS.get(word, [word])
    found = set()
    for form in forms:
        for spelling in {form, form.lower(), form[:1].upper() + form[1:]}:
            for text in (spelling, " " + spelling):
                tokens = session.tokenize(text)
                if len(tokens) == 1:
                    found.add(tokens[0])
    return sorted(found)


def save_states(session, trials, stop_at):
    """One run per prompt; keeps the last two positions of all layers."""
    STATES.mkdir(exist_ok=True)
    for name in SETS:
        for number, item in enumerate(load_set(name)):
            key = f"{name}/{number}"
            if key in trials.done:
                continue
            if stop_at and time.strftime("%H:%M") >= stop_at:
                print("time is up", flush=True)
                return
            words = {w: word_tokens(session, w, name) for w in item["intermediates"]}
            words = {w: tokens for w, tokens in words.items() if tokens}
            start = time.time()
            run = session.run(item["prompt"])
            # llama.cpp gives only the last word at the final layer, so that layer is left out
            layers = [l for l in sorted(run.residuals) if len(run.residuals[l]) == len(run.prompt_tokens)]
            np.save(STATES / f"{key.replace('/', '_')}.npy", np.stack([run.residuals[l][-2:] for l in layers]))
            last_is_space = session.piece(run.prompt_tokens[-1]).strip() == ""
            trials.add({"id": key, "set": name, "words": words, "layers": layers, "last token is a space": last_is_space,
                        "next word": session.piece(int(np.argmax(run.first_logits)))})
            print(key, f"{time.time() - start:.0f}s", flush=True)


def final_rows_by_lens(lens, other, runs):
    """What every lens hands to the word matrix: {lens: [prompts, layers, 2 places, d]}.

    Layer by layer, so that each big matrix is read from disk only once.
    """
    layers = runs[0]["layers"]
    states = np.stack([np.load(STATES / f"{r['id'].replace('/', '_')}.npy") for r in runs])
    names = ["logit lens", "ours"] + (["other"] if other is not None else [])
    rows = {name: np.zeros((*states.shape[:3], lens.unembed.shape[1]), np.float32) for name in names}
    for i, layer in enumerate(layers):
        h = states[:, i].reshape(-1, states.shape[-1]).astype(np.float32)
        shape = rows["ours"][:, i].shape
        rows["logit lens"][:, i] = lens.to_final(h).reshape(shape)
        rows["ours"][:, i] = (h @ lens.J(layer).T).reshape(shape)
        if other is not None:
            rows["other"][:, i] = (h @ other[layer].astype(np.float32).T).reshape(shape)
    return rows


def word_ranks(lens, rows, word_lists):
    """Rank of the best spelling of each word, 1 = top word. One pass over the word table for all prompts.

    rows: [prompts, n, d]. word_lists: per prompt a list of words, each a list of token ids.
    Returns one array [n, words] per prompt.
    """
    n = rows.shape[1]
    targets = [np.stack([(x @ lens.unembed[ids].astype(np.float32).T).max(1) for ids in words], axis=1)
               for x, words in zip(rows, word_lists)]
    better = [np.zeros(t.shape, int) for t in targets]
    for _, scores in word_slices(lens, rows.reshape(-1, rows.shape[-1]), size=4096):
        for i, target in enumerate(targets):
            own = scores[i * n:(i + 1) * n]
            for j in range(target.shape[1]):
                better[i][:, j] += (own > target[:, [j]] + 1e-4).sum(1)    # the margin absorbs rounding
    return [b + 1 for b in better]


def score(lens, other, runs, scores, size=48):
    """Best rank over the layers of every hidden word, at both places."""
    todo = [r for r in runs.rows if r["id"] not in scores.done and r["words"]]
    for start in range(0, len(todo), size):
        part = todo[start:start + size]
        best = [{} for _ in part]
        for name, x in final_rows_by_lens(lens, other, part).items():
            ranks = word_ranks(lens, x.reshape(len(part), -1, x.shape[-1]), [list(r["words"].values()) for r in part])
            for i, run in enumerate(part):
                per_place = ranks[i].reshape(x.shape[1], 2, -1).min(0)    # best layer: [2 places, words]
                best[i][name] = {place: dict(zip(run["words"], map(int, per_place[row])))
                                 for place, row in PLACES.items()}
        for run, result in zip(part, best):
            scores.add({"id": run["id"], "set": run["set"], "last token is a space": run["last token is a space"],
                        "best": result})
        print(f"{start + len(part)} of {len(todo)} scored", flush=True)


def mean_score(rows, lens_name, place, value):
    """Mean over items of the mean over each item's words. No space at the end: always the last token."""
    per_item = []
    for r in rows:
        where = place if r["last token is a space"] else "as released"
        per_item.append(np.mean([value(rank) for rank in r["best"][lens_name][where].values()]))
    return float(np.mean(per_item))


def summary(rows):
    for name in SETS:
        chosen = [r for r in rows if r["set"] == name]
        if not chosen:
            continue
        spaces = sum(r["last token is a space"] for r in chosen)
        print(f"\n{name}: {len(chosen)} items, {spaces} end in a space")
        mrr = {}
        for lens_name in chosen[0]["best"]:
            for place in PLACES:
                mrr[lens_name, place] = mean_score(chosen, lens_name, place, lambda r: 1 / r)
                top10 = mean_score(chosen, lens_name, place, lambda r: r <= 10)
                top1 = mean_score(chosen, lens_name, place, lambda r: r <= 1)
                print(f"  {lens_name:<12}{place:<20}MRR {mrr[lens_name, place]:.3f}  "
                      f"top 1 {top1:.0%}  top 10 {top10:.0%}")
        if spaces:
            before, after = ({n: mrr[n, p] for n in ("logit lens", "ours")} for p in PLACES)
            moved = abs(before["ours"] - after["ours"]) >= 0.05
            flipped = (before["ours"] > before["logit lens"]) != (after["ours"] > after["logit lens"])
            print(f"  RULE: {'MATTERS' if moved or flipped else 'DOES NOT MATTER'}"
                  f" (J-lens moved by 0.05: {moved}, winner changed: {flipped})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("states", "score", "summary"))
    parser.add_argument("--stop-at", help="states: start no new prompt after this time, e.g. 10:30")
    parser.add_argument("--other", help="score: folder with a second lens, one <layer>.npy per layer")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    runs, scores = Trials("prompt_end_qwen4_runs"), Trials("prompt_end_qwen4")
    preset = play.MODELS["qwen4"]
    if args.stage == "states":
        save_states(GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False), runs, args.stop_at)
    elif args.stage == "score":
        other = None
        if args.other:
            folder = play.Path(args.other)
            other = {int(f.stem): np.load(f, mmap_mode="r") for f in folder.glob("*.npy")}
        score(play.Lens(preset["pack"]), other, runs, scores)
    if args.stage != "states":
        summary(scores.rows)


if __name__ == "__main__":
    main()
