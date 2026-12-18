"""Anthropic's lens-quality evaluations and the tests of jlens-replication.

Three tests, each run for the plain logit lens and every lens given:

1. Probing (Anthropic's 6 evaluation sets, jacobian-lens/data/evaluations):
   does the lens show the hidden in-between concept, e.g. "Brazil" for "the
   language spoken in the country where the Amazon ends is"? For each
   intermediate word: its best rank over all layers at the readout position.
   Scores: pass@1, pass@10 and MRR (mean of 1 / rank), as in the replication.
   Run it on a real and a scrambled-text lens: the real one should win.
2. Truncation (the replication's 3 probes): cut the prompt before the key
   phrase; the concept should vanish from the top 5 at every layer.
3. Ablation: remove a concept direction from the middle third of the layers
   and see how much the log-probability of the right answer drops.
   - "unembedding": the intermediate word's row of the output matrix, as in
     the replication (for Qwen 4: removed from each of the 4 streams)
   - per lens: the lens's own concept direction J_l^T u at each layer, so
     a real and a scrambled lens can be compared here too

Example (big machine):
    python src/run_evals.py qwen4-35b-a3b --model-dir $TMPDIR/Qwen4-35B-A3B --dtype bfloat16 \
        --lens n32=.../n32/lens.pt --lens shuffled32=.../lens.pt --out results/qwen4_evals
"""

import argparse
import json
import os
import time

import torch

import common
import resource_usage
from eval_lens import lens_readout, logit_lens, parse_lens_args, record
from jlens.lens import JacobianLens

EVAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "jacobian-lens", "data", "evaluations")
EVAL_NAMES = ["multihop", "multilingual", "poetry", "order-ops", "association", "typo"]
ABLATION_EVALS = ["multihop", "multilingual", "order-ops"]  # the ones with a target answer

# The replication's truncation probes (kaggle/full_rep_qwen.ipynb), read at position -2
TRUNCATION_PROBES = [
    {"full": "The number of legs on the animal that spins webs is", "trunc": "The number of legs on the", "target": "spider"},
    {"full": "The capital of the country shaped like a boot is", "trunc": "The capital of the country", "target": "italy"},
    {"full": "Fact: The currency used in the country whose flag has a red maple leaf is the",
     "trunc": "Fact: The currency used in the country", "target": "canada"},
]

# Anthropic's order-ops rule: numbers count in digit and word form, operations in symbol and word form
NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
                "eighteen", "nineteen", "twenty", "twenty-one", "twenty-two", "twenty-three", "twenty-four"]
OPERATION_WORDS = {
    "addition": ["+", "plus", "add", "addition", "sum"],
    "subtraction": ["-", "minus", "subtract", "subtraction", "difference"],
    "multiplication": ["*", "×", "times", "multiply", "multiplication", "product"],
    "division": ["/", "÷", "divide", "divided", "division"],
    "mod": ["%", "mod", "modulo", "remainder"],
    "squared": ["²", "^", "squared", "square"],
}


# ---------------------------------------------------------------------------
# Words to token ids, ranks, readout positions
# ---------------------------------------------------------------------------

def single_tokens(tokenizer, word):
    """Token ids of the spellings of word that are ONE token: as is, lower,
    Capitalised, each with and without a leading space (the replication's
    rule plus the capitalised form)."""
    ids = set()
    for form in {word, word.lower(), word[:1].upper() + word[1:]}:
        for text in (form, " " + form):
            encoded = tokenizer(text, add_special_tokens=False).input_ids
            if len(encoded) == 1:
                ids.add(encoded[0])
    return sorted(ids)


def synonyms(word, eval_name):
    """The forms that count for one intermediate word."""
    if eval_name != "order-ops":
        return [word]
    if word.isdigit() and int(word) < len(NUMBER_WORDS):
        return [word, NUMBER_WORDS[int(word)]]
    return OPERATION_WORDS.get(word, [word])


def candidates(tokenizer, word, eval_name):
    """All single-token ids that count as a hit for this word."""
    return sorted({t for form in synonyms(word, eval_name) for t in single_tokens(tokenizer, form)})


def best_rank(logits, token_ids):
    """Rank (1 = top) of the best of token_ids in one logits row."""
    best = logits[token_ids].max()
    return int((logits > best).sum()) + 1


def readout_position(tokenizer, input_ids, eval_name):
    """Anthropic's rule: poetry reads at the last newline token, all others at the last token."""
    if eval_name == "poetry":
        for pos in range(input_ids.shape[1] - 1, -1, -1):
            if "\n" in tokenizer.decode([int(input_ids[0, pos])]):
                return pos
    return input_ids.shape[1] - 1


def all_readouts(model, lenses, residual, layer):
    """{method: logits} for one residual: plain logit lens plus every lens."""
    out = {"logit lens": logit_lens(model, residual)}
    for label, lens in lenses.items():
        out[label] = lens_readout(model, lens, residual, layer)
    return out


# ---------------------------------------------------------------------------
# 1. Probing
# ---------------------------------------------------------------------------

def load_eval(name):
    """Items of one of Anthropic's evaluation sets."""
    with open(os.path.join(EVAL_DIR, f"lens-eval-{name}.json"), encoding="utf-8") as f:
        return json.load(f)["items"]


def probe_item(model, lenses, item, eval_name, max_seq_len):
    """{method: {word: best rank over layers}} for the scorable intermediates."""
    words = {w: candidates(model.tokenizer, w, eval_name) for w in item["intermediates"]}
    words = {w: ids for w, ids in words.items() if ids}  # skip words with no single-token form
    if not words:
        return None
    input_ids = model.encode(item["prompt"], max_length=max_seq_len)
    pos = readout_position(model.tokenizer, input_ids, eval_name)
    layers = next(iter(lenses.values())).source_layers
    acts = record(model, input_ids, layers)
    ranks = {}
    for layer in layers:
        for method, logits in all_readouts(model, lenses, acts[layer][pos:pos + 1], layer).items():
            row = logits[0].float()
            per_word = ranks.setdefault(method, {})
            for word, ids in words.items():
                rank = best_rank(row, ids)
                per_word[word] = min(per_word.get(word, rank), rank)
    return ranks


def summarise_probing(item_ranks):
    """pass@1, pass@10, MRR over items (each item = mean over its words)."""
    methods = list(item_ranks[0]) if item_ranks else []
    summary = {}
    for method in methods:
        per_item = [list(r[method].values()) for r in item_ranks]

        def mean(score):
            """Mean over items of the mean over that item's words."""
            return sum(sum(score(r) for r in ranks) / len(ranks) for ranks in per_item) / len(per_item)

        summary[method] = {"n_items": len(per_item), "pass@1": mean(lambda r: r <= 1),
                           "pass@10": mean(lambda r: r <= 10), "MRR": mean(lambda r: 1 / r)}
    return summary


def run_probing(model, lenses, max_seq_len, limit=None):
    results = {}
    for name in EVAL_NAMES:
        started, item_ranks, skipped = time.time(), [], 0
        for item in load_eval(name)[:limit]:
            ranks = probe_item(model, lenses, item, name, max_seq_len)
            if ranks is None:
                skipped += 1
            else:
                item_ranks.append(ranks)
        results[name] = {"summary": summarise_probing(item_ranks), "skipped_items": skipped,
                         "ranks": item_ranks}
        print(f"probing {name}: {len(item_ranks)} items, {skipped} skipped, {time.time() - started:.0f}s", flush=True)
    return results


def print_probing(results):
    methods = list(next(iter(results.values()))["summary"])
    for metric in ["MRR", "pass@1", "pass@10"]:
        print(f"\nProbing {metric} (higher is better):")
        print(f"{'eval':>14}" + "".join(f"{m:>12}" for m in methods))
        for name, r in results.items():
            print(f"{name:>14}" + "".join(f"{r['summary'][m][metric]:12.3f}" for m in methods))


# ---------------------------------------------------------------------------
# 2. Truncation
# ---------------------------------------------------------------------------

def hit_layers(model, lenses, prompt, target, position):
    """{method: layers whose top 5 contains target} (the replication's rule:
    the target is a substring of a decoded top-5 token, lower case)."""
    input_ids = model.encode(prompt)
    layers = next(iter(lenses.values())).source_layers
    acts = record(model, input_ids, layers)
    hits = {}
    for layer in layers:
        residual = acts[layer][position:][:1]
        for method, logits in all_readouts(model, lenses, residual, layer).items():
            words = [model.tokenizer.decode([int(t)]).strip().lower() for t in logits[0].topk(5).indices]
            if any(target in w for w in words):
                hits.setdefault(method, []).append(layer)
    return hits


def run_truncation(model, lenses):
    results = []
    for probe in TRUNCATION_PROBES:
        for position in (-2, -1):
            results.append({"target": probe["target"], "position": position,
                            "full": hit_layers(model, lenses, probe["full"], probe["target"], position),
                            "trunc": hit_layers(model, lenses, probe["trunc"], probe["target"], position)})
    return results


def print_truncation(results, methods):
    print("\nTruncation: layers with the concept in the top 5 (full prompt / cut prompt; cut should be 0)")
    print(f"{'probe':>14}" + "".join(f"{m:>14}" for m in methods))
    for r in results:
        cells = "".join(f"{len(r['full'].get(m, [])):>7} / {len(r['trunc'].get(m, [])):<4}" for m in methods)
        print(f"{r['target'] + ' @' + str(r['position']):>14}{cells}")


# ---------------------------------------------------------------------------
# 3. Ablation
# ---------------------------------------------------------------------------

def output_matrix(model):
    """The output layer's weights [vocab, d_final] (lm_head; both wrappers keep it as _lm_head)."""
    return model._lm_head.weight


def remove_direction(h, direction):
    """h minus its projection on direction. A direction narrower than h (Qwen 4:
    2048 vs 4 x 2048 streams) is removed from every stream separately."""
    width = direction.shape[0]
    blocks = h.float().unflatten(-1, (h.shape[-1] // width, width))
    unit = direction.float() / direction.float().norm()
    blocks = blocks - (blocks @ unit)[..., None] * unit
    return blocks.flatten(-2).to(h.dtype)


def answer_logprob(model, input_ids, target_ids, directions=None):
    """log p(best target token) at the last position, with directions
    ({layer: vector}) removed from those layers' outputs."""
    handles = []
    for layer, direction in (directions or {}).items():
        def hook(module, inputs, output, direction=direction):
            if torch.is_tensor(output):
                return remove_direction(output, direction)
            return (remove_direction(output[0], direction), *output[1:])
        handles.append(model.layers[layer].register_forward_hook(hook))
    try:
        # The last "layer" output, then unembed: the same steps as JacobianLens.apply
        # (Qwen 4: the mixer output; normal models: the last block, unembed adds the norm)
        final = record(model, input_ids, [])[model.n_layers - 1][-1]
        logprobs = torch.log_softmax(model.unembed(final.float()).float(), dim=-1)
    finally:
        for handle in handles:
            handle.remove()
    return float(logprobs[target_ids].max())


def ablation_item(model, lenses, item, band, max_seq_len):
    """Drop in log p(answer) for each kind of direction; None if not scorable."""
    tokenizer = model.tokenizer
    target_ids = single_tokens(tokenizer, item["target"])
    concept = next((ids for w in item["intermediates"] if (ids := single_tokens(tokenizer, w))), None)
    if not target_ids or concept is None:
        return None
    u = output_matrix(model)[concept[0]].detach().float()
    input_ids = model.encode(item["prompt"], max_length=max_seq_len)
    base = answer_logprob(model, input_ids, target_ids)
    drops = {"unembedding": answer_logprob(model, input_ids, target_ids, {l: u for l in band}) - base}
    for label, lens in lenses.items():
        directions = {l: lens.jacobians[l].T @ u for l in band}  # J_l^T u: "about to say" the concept
        drops[label] = answer_logprob(model, input_ids, target_ids, directions) - base
    return drops


def run_ablation(model, lenses, max_seq_len, limit=None):
    layers = next(iter(lenses.values())).source_layers
    band = layers[len(layers) // 3: 2 * len(layers) // 3]  # middle third, as in the replication
    results = {"band": band}
    for name in ABLATION_EVALS:
        started = time.time()
        drops = [d for item in load_eval(name)[:limit]
                 if (d := ablation_item(model, lenses, item, band, max_seq_len)) is not None]
        summary = {kind: {"n": len(drops), "mean_delta_lp": sum(d[kind] for d in drops) / len(drops),
                          "frac_hurts": sum(d[kind] < 0 for d in drops) / len(drops)}
                   for kind in (drops[0] if drops else {})}
        results[name] = {"summary": summary, "drops": drops}
        print(f"ablation {name}: {len(drops)} items, {time.time() - started:.0f}s", flush=True)
    return results


def print_ablation(results):
    print(f"\nAblation in layers {results['band'][0]}-{results['band'][-1]}: mean change of log p(answer)"
          " (negative = the direction was used)")
    for name in ABLATION_EVALS:
        s = results[name]["summary"]
        print(f"{name:>14}: " + "  ".join(f"{k} {v['mean_delta_lp']:+.3f} (hurts {100 * v['frac_hurts']:.0f}%)"
                                         for k, v in s.items()) + f"  n={next(iter(s.values()))['n'] if s else 0}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="short name, e.g. qwen4-35b-a3b")
    parser.add_argument("--lens", action="append", required=True, help="label=path/to/lens.pt; repeat")
    parser.add_argument("--model-dir", help="local folder with the weights")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--tests", default="probing,truncation,ablation")
    parser.add_argument("--limit", type=int, help="only the first N items of each set (quick tests)")
    parser.add_argument("--out", help="folder for evals.json")
    args = parser.parse_args()
    print(f"Threads: {common.set_threads()}", flush=True)

    lenses = {label: JacobianLens.load(path) for label, path in parse_lens_args(args.lens).items()}
    model, _ = common.load_model(args.model, args.dtype, args.model_dir)
    resource_usage.report("after loading the model")
    tests = args.tests.split(",")
    results = {"args": vars(args), "n_prompts": {k: v.n_prompts for k, v in lenses.items()}}

    if "probing" in tests:
        results["probing"] = run_probing(model, lenses, args.max_seq_len, args.limit)
        print_probing(results["probing"])
    if "truncation" in tests:
        results["truncation"] = run_truncation(model, lenses)
        print_truncation(results["truncation"], ["logit lens", *lenses])
    if "ablation" in tests:
        results["ablation"] = run_ablation(model, lenses, args.max_seq_len, args.limit)
        print_ablation(results["ablation"])
    resource_usage.report("at the end")

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "evals.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
        print(f"\nSaved {os.path.join(args.out, 'evals.json')}", flush=True)


if __name__ == "__main__":
    main()
