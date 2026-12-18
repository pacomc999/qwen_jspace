"""Fit a Jacobian lens (find the J-space) for one model.

This is the heavy part: for every prompt, one forward pass plus
d_model / dim_batch backward passes. A checkpoint is saved after every
prompt, so a job that hits its time limit can simply be started again and
it continues where it stopped.

Examples:
    # tiny timing test on the laptop
    python src/fit_lens.py qwen3.5-0.8b --n-prompts 2 --max-seq-len 48 --out results/test
    # real run on a big machine
    python src/fit_lens.py qwen4-35b-a3b --model-dir $MODELS/Qwen4-35B-A3B \
        --dtype bfloat16 --n-prompts 100 --out $LENSES/qwen4
    # control lens: the same prompts with their tokens scrambled
    python src/fit_lens.py qwen3.5-0.8b --n-prompts 32 --shuffle-tokens --out results/shuffled
"""

import argparse
import json
import os
import zlib
import resource_usage
import time

import common
import rect_fit


def read_prompts(path, start, n):
    """Prompts number start .. start+n-1 from a corpus file (see make_corpus.py)."""
    with open(path, encoding="utf-8") as f:
        texts = [json.loads(line)["text"] for line in f]
    return texts[start : start + n]


def parse_layers(text):
    """'10-30' -> [10, ..., 30]; None -> None (all layers)."""
    if text is None:
        return None
    first, last = (int(x) for x in text.split("-"))
    return list(range(first, last + 1))


def shuffle_tokens(model):
    """Control lens: scramble the token order inside every prompt.

    Wraps model.encode, so the fit sees the same tokens as the real lens (cut
    to the same length first) in a random order. The order depends only on
    the prompt text (crc32 as the seed), so a resumed job scrambles each
    prompt exactly as before. The test of a real lens: it should beat this one.
    """
    import torch

    encode = model.encode

    def shuffled_encode(text, *, max_length=512):
        ids = encode(text, max_length=max_length)
        generator = torch.Generator().manual_seed(zlib.crc32(text.encode("utf-8")))
        return ids[:, torch.randperm(ids.shape[1], generator=generator)]

    model.encode = shuffled_encode


def main():
    # --- Command line options ---
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="short name, e.g. qwen3.5-0.8b or qwen4-35b-a3b")
    parser.add_argument("--model-dir", help="local folder with the weights")
    parser.add_argument("--corpus", default="data/wikitext_prompts.jsonl")
    parser.add_argument("--start", type=int, default=0, help="first prompt (for splitting work)")
    parser.add_argument("--n-prompts", type=int, default=100)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--dim-batch", type=int, default=8, help="Jacobian rows per backward pass")
    parser.add_argument("--layers", help="source layers to fit, e.g. 8-38 (default: all)")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--shuffle-tokens", action="store_true",
                        help="control lens: scramble the tokens inside each prompt")
    parser.add_argument("--out", required=True, help="output folder")
    parser.add_argument("--max-hours", type=float,
                        help="stop cleanly before this many hours (for short cluster jobs)")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    script_start = time.time()
    deadline = script_start + 3600 * args.max_hours if args.max_hours else None
    print(f"Threads: {common.set_threads()}", flush=True)

    # --- Load model and prompts ---
    model, _ = common.load_model(args.model, args.dtype, args.model_dir)
    resource_usage.report("after loading the model")
    if args.shuffle_tokens:
        shuffle_tokens(model)
        print("Control lens: tokens scrambled inside each prompt", flush=True)
    prompts = read_prompts(args.corpus, args.start, args.n_prompts)
    print(f"{len(prompts)} prompts, {model.d_model // args.dim_batch} backward passes each", flush=True)

    # --- Fit (resumes from the checkpoint if one exists) ---
    started = time.time()
    lens = rect_fit.fit(
        model,
        prompts,
        args.out,
        source_layers=parse_layers(args.layers),
        dim_batch=args.dim_batch,
        max_seq_len=args.max_seq_len,
        deadline=deadline,
    )
    resource_usage.report("after fitting")

    # --- Save the lens and a short summary ---
    lens.save(os.path.join(args.out, "lens.pt"))
    with open(os.path.join(args.out, "progress.json")) as f:
        progress = json.load(f)
    summary = vars(args) | {
        "complete": progress["complete"],
        "n_prompts_done": lens.n_prompts,
        "hours_this_run": round((time.time() - started) / 3600, 2),
        "peak_memory_gb": resource_usage.peak_gb(),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    state = "complete" if progress["complete"] else f"{progress['next_idx']}/{progress['n_prompts']} prompts so far"
    print(f"Saved {lens} to {args.out} ({state})", flush=True)


if __name__ == "__main__":
    main()
