"""Build the text corpus the lens is averaged over.

Same source as the published Neuronpedia lenses: WikiText-103 (training
split), paragraphs cut to at most 2000 characters. We keep only long
paragraphs (so each gives the full 128 tokens) and skip headings.

Example:
    python src/make_corpus.py --n 1000 --out data/wikitext_prompts.jsonl
"""

import argparse
import json
import os
import random

import datasets

MIN_CHARS = 600  # about 130 tokens or more, enough for a 128-token prompt
MAX_CHARS = 2000  # same cut as the published lenses


def is_good_paragraph(text):
    """True for long, real paragraphs; False for headings and short bits."""
    text = text.strip()
    return len(text) >= MIN_CHARS and not text.startswith("=")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1000, help="number of prompts")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/wikitext_prompts.jsonl")
    args = parser.parse_args()

    # --- Download WikiText-103 (about 300 MB, cached after the first time) ---
    print("Loading WikiText-103 ...", flush=True)
    rows = datasets.load_dataset(
        "Salesforce/wikitext", "wikitext-103-raw-v1", split="train"
    )

    # --- Keep good paragraphs, shuffle with a fixed seed, take n ---
    paragraphs = [r["text"].strip()[:MAX_CHARS] for r in rows if is_good_paragraph(r["text"])]
    random.Random(args.seed).shuffle(paragraphs)
    chosen = paragraphs[: args.n]

    # --- Save one JSON object per line ---
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for i, text in enumerate(chosen):
            f.write(json.dumps({"id": i, "text": text}) + "\n")
    print(f"Wrote {len(chosen)} prompts (from {len(paragraphs)} candidates) to {args.out}")


if __name__ == "__main__":
    main()
