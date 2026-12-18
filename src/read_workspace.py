"""Read the J-space: what is the model "getting ready to say" at each layer?

Example (laptop):
    python src/read_workspace.py qwen3.5-0.8b "Fact: A spider has a number of legs equal to"

For each layer it prints the top words of the Jacobian lens at one token
position, next to the plain logit lens for comparison.
"""

import argparse
import sys

import common


def top_words(logits, tokenizer, k):
    """The k most likely tokens of one logits row, as readable strings."""
    ids = logits.topk(k).indices
    return [repr(tokenizer.decode([int(i)])) for i in ids]


def main():
    # --- Command line options ---
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="short name, e.g. qwen3.5-0.8b")
    parser.add_argument("prompt")
    parser.add_argument("--position", type=int, default=-1, help="token to read (-1 = last)")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--lens", help="lens file (default: download the published one)")
    parser.add_argument("--model-dir", help="local folder with the weights")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--every", type=int, default=1, help="print every Nth layer")
    args = parser.parse_args()

    # Windows can default to an encoding that cannot print every token (Chinese, Arabic...)
    sys.stdout.reconfigure(encoding="utf-8")

    # --- Load model and lens ---
    common.set_threads()
    model, tokenizer = common.load_model(args.model, args.dtype, args.model_dir)
    lens = common.load_lens(args.model, args.lens)

    # --- Run the prompt once with the J-lens and once with the logit lens ---
    pos = [args.position]
    jlens_logits, model_logits, ids = lens.apply(model, args.prompt, positions=pos)
    logit_lens, _, _ = lens.apply(model, args.prompt, positions=pos, use_jacobian=False)

    token = tokenizer.decode([int(ids[0, args.position])])
    print(f"\nReading position {args.position} (token {token!r})")
    print(f"Model's actual next word: {top_words(model_logits[0], tokenizer, args.top)}\n")
    print(f"{'layer':>5} | {'J-lens (workspace)':<50} | logit lens")

    # --- One line per layer ---
    for layer in sorted(jlens_logits)[:: args.every]:
        j_words = ", ".join(top_words(jlens_logits[layer][0], tokenizer, args.top))
        l_words = ", ".join(top_words(logit_lens[layer][0], tokenizer, args.top))
        print(f"{layer:>5} | {j_words[:50]:<50} | {l_words[:60]}")


if __name__ == "__main__":
    main()
