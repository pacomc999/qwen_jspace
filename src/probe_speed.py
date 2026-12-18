"""Measure how fast lens fitting would run, without fitting a whole lens.

Loads the model once, then for each dim_batch (Jacobian rows per backward pass)
runs the forward pass plus a few backward passes on one prompt, and prints:
    the forward time, the time per backward pass, the peak memory so far,
    and the hours a full fit would take for 1, 100 and 1000 prompts.
Tried from small to big, so if a big dim_batch runs out of memory and the job
is killed, the smaller results are already in the log.

Example (big machine):
    python src/probe_speed.py qwen4-35b-a3b --model-dir $TMPDIR/Qwen4-35B-A3B \
        --dtype bfloat16 --dim-batches 8,16,32 --passes 6
"""

import argparse
import json
import math
import time

import common
import rect_fit
import resource_usage


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("--model-dir")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--corpus", default="data/wikitext_prompts.jsonl")
    parser.add_argument("--max-seq-len", type=int, default=64)
    parser.add_argument("--dim-batches", default="8,16,32")
    parser.add_argument("--passes", type=int, default=6, help="backward passes per setting")
    args = parser.parse_args()

    print(f"Threads: {common.set_threads()}", flush=True)
    started = time.time()
    model, _ = common.load_model(args.model, args.dtype, args.model_dir)
    print(f"model loaded in {(time.time() - started) / 60:.1f} min", flush=True)
    resource_usage.report("after loading the model")

    with open(args.corpus, encoding="utf-8") as f:
        prompt = json.loads(f.readline())["text"]
    target_layer = model.n_layers - 1
    sources = list(range(target_layer))

    for dim_batch in (int(x) for x in args.dim_batches.split(",")):
        # --- Forward alone (0 passes), then forward + timed backward passes ---
        t0 = time.time()
        rect_fit.jacobian_for_prompt(model, prompt, sources, target_layer, dim_batch,
                                     args.max_seq_len, max_passes=0)
        forward_s = time.time() - t0
        rect_fit.jacobian_for_prompt(model, prompt, sources, target_layer, dim_batch,
                                     args.max_seq_len, max_passes=args.passes)
        # rect_fit starts its clock when the first backward pass begins
        per_pass = (time.time() - rect_fit._pass_clock["start"]) / args.passes

        # --- What a full fit would cost at this setting ---
        passes_per_prompt = math.ceil(model.d_model / dim_batch)
        hours = (forward_s + passes_per_prompt * per_pass) / 3600
        print(f"dim_batch {dim_batch:>3}: forward {forward_s:.0f}s, {per_pass:.1f}s per pass, "
              f"{passes_per_prompt} passes per prompt -> {hours:.2f} h per prompt, "
              f"{100 * hours:.0f} h for 100, {1000 * hours:.0f} h for 1000", flush=True)
        resource_usage.report(f"after dim_batch {dim_batch}")


if __name__ == "__main__":
    main()
