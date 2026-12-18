"""Compare our fitted lens with the published Neuronpedia lens.

Two checks:
1. Matrices: per layer, how far apart are the two J_l (relative difference)?
2. Readouts: on test sentences, do both lenses give the same top word?
   This is what matters in practice.

Example:
    python src/compare_lenses.py qwen3.5-0.8b --ours $LENSES/qwen3.5-0.8b_ours/lens.pt
"""

import argparse

import common

TEST_PROMPTS = [
    "Fact: The number of legs that a spider has is",
    "The currency used in the country shaped like a boot is",
    "The Eiffel Tower is located in the city of",
    "Water freezes at a temperature of zero degrees",
    "In German, the word for 'dog' is",
]


def matrix_differences(ours, theirs):
    """Relative Frobenius difference of J_l for each layer both lenses have."""
    shared = sorted(set(ours.source_layers) & set(theirs.source_layers))
    return {
        layer: float((ours.jacobians[layer] - theirs.jacobians[layer]).norm() / theirs.jacobians[layer].norm())
        for layer in shared
    }


def top1_agreement(model, ours, theirs):
    """Share of (prompt, layer, position) cells where both lenses agree on the top word."""
    agree, total = 0, 0
    for prompt in TEST_PROMPTS:
        ours_logits, _, _ = ours.apply(model, prompt)
        theirs_logits, _, _ = theirs.apply(model, prompt)
        for layer in ours_logits:
            same = ours_logits[layer].argmax(-1) == theirs_logits[layer].argmax(-1)
            agree += int(same.sum())
            total += same.numel()
    return agree / total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--ours", required=True, help="our lens.pt")
    parser.add_argument("--theirs", help="published lens file (default: download it)")
    parser.add_argument("--model-dir")
    args = parser.parse_args()

    common.set_threads()
    model, _ = common.load_model(args.model, "float32", args.model_dir)
    ours = common.load_lens(args.model, args.ours)
    theirs = common.load_lens(args.model, args.theirs)
    print(f"ours:   {ours}\ntheirs: {theirs}")

    # --- 1. Matrices ---
    print("\nRelative difference of J_l per layer (0 = identical):")
    for layer, diff in matrix_differences(ours, theirs).items():
        print(f"  layer {layer:>2}: {diff:.3f}")

    # --- 2. Readouts ---
    share = top1_agreement(model, ours, theirs)
    print(f"\nTop word agreement over test prompts: {share:.1%}")
    print("Rule of thumb: above ~80% means our pipeline reproduces the published lens.")


if __name__ == "__main__":
    main()
