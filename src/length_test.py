"""Does the prompt length of the fit make our Qwen 4 lens weaker (report 6.16)? Tested on Qwen3.5-0.8B.

A full lens takes too long on the laptop, so we fit only the rows we need: for every test word w the
direction J^T w. Each prompt gives two versions in the same run: cut at 64 tokens (as our Qwen 4 lens) and
at 128 tokens (as the published lenses). Same texts, same number of prompts; only the length differs.

    fit --worker 0 --workers 3    every worker takes its own share of the prompts; run again to continue
    summary                       both versions against the published lens, and the evaluation words

RULE, fixed before the results: length is a supported cause if the 128 token version is closer to the published
lens AND ranks the right typo word better than the 64 token version (paired p < 0.05).
The evaluation is a forced choice: the rank of the right word among all test words, not the whole vocabulary.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import common
from run_evals import load_eval

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "length_test"
MODEL = "qwen3.5-0.8b"
SETS = ("typo",)                 # the set where the two Qwen 4 lenses differ most
SKIP = 16                       # as in the real fit: first 16 positions and the last one are left out
LENGTHS = (64, 128)


def test_words(tokenizer):
    """{word: token id} for all hidden words that are one token with a space in front."""
    words = {}
    for name in SETS:
        for item in load_eval(name):
            for word in item["intermediates"]:
                ids = tokenizer.encode(" " + word, add_special_tokens=False)
                if len(ids) == 1:
                    words[word] = ids[0]
    return dict(sorted(words.items()))


def word_rows(model, ids, length, directions, layers, batch):
    """J^T w for every word and layer from one prompt: [layers, words, d]."""
    from jlens.hooks import ActivationRecorder

    ids = ids[:, :length]
    valid = torch.arange(SKIP, ids.shape[1] - 1)
    last = model.n_layers - 1
    rows = torch.zeros(len(layers), len(directions), directions.shape[1])
    with ActivationRecorder(model.layers, at=[*layers, last], start_graph_at=min(layers)) as rec, torch.enable_grad():
        model.forward(ids)          # one copy of the prompt: copies would fill the memory
        target, sources = rec.activations[last], [rec.activations[l] for l in layers]
        for start in range(0, len(directions), batch):
            part = directions[start:start + batch]
            push = torch.zeros(len(part), *target.shape)
            push[:, 0, valid] = part[:, None]
            grads = torch.autograd.grad(target, sources, grad_outputs=push, is_grads_batched=True,
                                        retain_graph=start + batch < len(directions))
            for i, grad in enumerate(grads):        # grad: [words, 1, positions, d]
                rows[i, start:start + len(part)] = grad[:, 0, valid].float().mean(1)
    return rows


def fit(args):
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    model, tokenizer = common.load_model(MODEL)
    words = test_words(tokenizer)
    directions = model._lm_head.weight.detach()[list(words.values())].float()
    texts = [json.loads(l)["text"] for l in open(ROOT / "data" / "wikitext_prompts.jsonl", encoding="utf-8")]
    layers = list(range(args.first_layer, model.n_layers - 1, 2))
    print(len(words), "words, layers", layers, flush=True)
    for number in range(args.worker, args.prompts, args.workers):
        file = OUT / f"rows_{number:03d}.npz"
        ids = model.encode(texts[number], max_length=max(LENGTHS))
        if file.exists() or ids.shape[1] < max(LENGTHS):  # done, or too short
            continue
        start = time.time()
        rows = {str(n): word_rows(model, ids, n, directions, layers, args.batch).numpy() for n in LENGTHS}
        np.savez(file, layers=layers, words=list(words), **rows)
        print(f"prompt {number}  {time.time() - start:.0f}s", flush=True)
        if args.stop_at and time.strftime("%H:%M") >= args.stop_at:
            break


def word_states(model, tokenizer, words, layers):
    """The state at the last token of every typo prompt: ([prompts, layers, d], right word numbers)."""
    names, states, right = list(words), [], []
    for item in load_eval("typo"):
        if item["intermediates"][0] not in words:
            continue
        found = {}
        hooks = [model.layers[l].register_forward_hook(
            lambda m, i, o, l=l: found.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[0, -1].float()))
            for l in layers]
        with torch.no_grad():
            model.forward(model.encode(item["prompt"]))
        for hook in hooks:
            hook.remove()
        states.append(torch.stack([found[l] for l in layers]).numpy())
        right.append(names.index(item["intermediates"][0]))
    return np.stack(states), np.array(right)


def reciprocal_ranks(rows, states, right):
    """1 / rank of the right word among the test words, per prompt and layer. rows: [layers, words, d]."""
    scores = np.einsum("pld,lwd->plw", states, rows)
    own = np.take_along_axis(scores, right[:, None, None], 2)
    return 1 / (1 + (scores > own).sum(2))


def cosine(a, b):
    """Mean cosine of the word directions, after removing what all words share."""
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return (a * b).sum(2) / np.linalg.norm(a, axis=2) / np.linalg.norm(b, axis=2)


def summary():
    files = [np.load(f) for f in sorted(OUT.glob("rows_*.npz"))]
    layers = [int(l) for l in files[0]["layers"]]
    model, tokenizer = common.load_model(MODEL)
    words = test_words(tokenizer)
    directions = model._lm_head.weight.detach()[list(words.values())].float()
    published = common.load_lens(MODEL)
    versions = {f"{n} tokens": np.mean([f[str(n)] for f in files], axis=0) for n in LENGTHS}
    versions["published"] = np.stack([(directions @ published.jacobians[l].float()).numpy() for l in layers])
    versions["logit lens"] = np.repeat(directions.numpy()[None], len(layers), 0)
    if not (OUT / "states.npz").exists():       # about 2 minutes, only the first time
        states, right = word_states(model, tokenizer, words, layers)
        np.savez(OUT / "states.npz", states=states, right=right)
    saved = np.load(OUT / "states.npz")
    states, right = saved["states"], saved["right"]
    scores = {name: reciprocal_ranks(rows, states, right) for name, rows in versions.items()}
    print(f"{len(files)} prompts, {len(words)} words, {len(right)} typo prompts")
    print("mean 1/rank by layer:   " + "".join(f"{l:>7}" for l in layers) + "    all")
    for name, value in scores.items():
        print(f"  {name:<22}" + "".join(f"{v:7.2f}" for v in value.mean(0)) + f"{value.mean():7.3f}")
    print("word directions, cosine with the published lens:")
    for n in LENGTHS:
        close = cosine(versions[f"{n} tokens"], versions["published"]).mean(1)
        print(f"  {n:<4} tokens           " + "".join(f"{v:7.2f}" for v in close) + f"{close.mean():7.3f}")
    gain = (scores["128 tokens"] - scores["64 tokens"]).mean(1)
    signs = np.random.default_rng(0).choice([-1, 1], (20000, len(gain)))
    p = (abs((signs * gain).mean(1)) >= abs(gain.mean()) - 1e-12).mean()
    print(f"128 against 64 tokens: {gain.mean():+.3f}, p {p:.4f}, better on {(gain > 0).sum()}, worse on {(gain < 0).sum()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("fit", "summary"))
    parser.add_argument("--prompts", type=int, default=60)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--first-layer", type=int, default=9)
    parser.add_argument("--stop-at")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    fit(args) if args.stage == "fit" else summary()


if __name__ == "__main__":
    main()
