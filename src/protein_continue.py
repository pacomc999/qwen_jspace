"""What does the model write by itself after a protein's letters? (follow-up of protein_lens.py)

    .venv/Scripts/python src/protein_continue.py --model qwen4

protein_lens.py found "GFP" inside the model at the last letter of green fluorescent protein. That can be
the model recognising the protein, or getting ready to write its name. Here it simply writes on, 30 tokens,
after the same prompt: avGFP, its shuffle 3 (which also showed "GFP") and shuffle 1, then the 8 others.

How it will be read, fixed before the run (no verdict, no count):
    writes GFP, green, fluorescent or fluorescence    the reading is at least partly the next words
    writes anything else                              no sign of that within 30 tokens, which does not prove
                                                      that the model recognises the protein
"""

import argparse
import re
import sys

import play
from gguf_session import GGUFSession
from protein_lens import GFP, PROTEINS, load_proteins, prompt_of, shuffled
from report_tests import Trials

NEW_TOKENS = 30
GFP_WORDS = re.compile(r"gfp|\bgreen\b|fluoresc", re.IGNORECASE)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["qwen4"], default="qwen4")
    parser.add_argument("--summary", action="store_true", help="only print the texts so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials = Trials(f"protein_continue_{args.model}")

    if not args.summary:
        # --- The prompts: the same ones as in protein_lens.py ---
        sequences = load_proteins()
        jobs = {f"{GFP}/real": sequences[GFP], f"{GFP}/shuffle 3": shuffled(sequences[GFP], 2),
                f"{GFP}/shuffle 1": shuffled(sequences[GFP], 0)}
        jobs.update({f"{name}/real": letters for name, letters in sequences.items() if name != GFP})
        session = GGUFSession(play.MODELS[args.model]["gguf"], n_ctx=320, repack=False)
        for name, letters in jobs.items():
            if name not in trials.done:
                trials.add({"id": name, "text": session.run(prompt_of(letters), NEW_TOKENS).text})

    # --- What it wrote, and whether avGFP's words are in it ---
    for row in trials.rows:
        if "text" in row:
            accession, kind = row["id"].split("/")
            mark = "GFP words" if GFP_WORDS.search(row["text"]) else "-"
            print(f"{PROTEINS[accession][0]:<20} {kind:<10} {mark:<10} {row['text']!r}")


if __name__ == "__main__":
    main()
