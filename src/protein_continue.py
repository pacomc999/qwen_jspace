"""What does the model write by itself after a protein's letters? (follow-up of protein_lens.py)

    .venv/Scripts/python src/protein_continue.py --model qwen4

protein_lens.py found "GFP" inside the model at the last letter of green fluorescent protein. That can be
the model recognising the protein, or getting ready to write its name. Here it simply writes on, 30 tokens,
after the same prompt: avGFP, its shuffle 3 (which also showed "GFP") and shuffle 1, then the 8 others.

How it will be read, fixed before the run (no verdict, no count):
    writes GFP, green, fluorescent or fluorescence    the reading is at least partly the next words
    writes anything else                              no sign of that within 30 tokens, which does not prove
                                                      that the model recognises the protein

--longer writes 60 tokens after avGFP's real letters alone, in its own file. Its reading was fixed after the
first run and before it, because insulin and hemoglobin wrote their names inside a record and avGFP's record
began with length and weight, so a name field could still follow:
    a GFP word at tokens 31 to 60    partly the next words after all, with the distance said
    none by token 60                 recognition stays the better reading
"""

import argparse
import re
import sys

import play
from gguf_session import GGUFSession
from protein_lens import GFP, PROTEINS, load_proteins, prompt_of, shuffled
from report_tests import Trials

NEW_TOKENS, LONGER_TOKENS = 30, 60
GFP_WORDS = re.compile(r"gfp|\bgreen\b|fluoresc", re.IGNORECASE)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["qwen4"], default="qwen4")
    parser.add_argument("--longer", action="store_true", help="60 tokens, avGFP's real letters only")
    parser.add_argument("--summary", action="store_true", help="only print the texts so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials = Trials(f"protein_continue_{args.model}" + ("_longer" if args.longer else ""))

    if not args.summary:
        # --- The prompts: the same ones as in protein_lens.py ---
        sequences = load_proteins()
        jobs = {f"{GFP}/real": sequences[GFP]}
        if not args.longer:
            jobs[f"{GFP}/shuffle 3"] = shuffled(sequences[GFP], 2)
            jobs[f"{GFP}/shuffle 1"] = shuffled(sequences[GFP], 0)
            jobs.update({f"{name}/real": letters for name, letters in sequences.items() if name != GFP})
        session = GGUFSession(play.MODELS[args.model]["gguf"], n_ctx=320, repack=False)
        for name, letters in jobs.items():
            if name not in trials.done:
                written = LONGER_TOKENS if args.longer else NEW_TOKENS
                trials.add({"id": name, "text": session.run(prompt_of(letters), written).text})

    # --- What it wrote, and whether avGFP's words are in it ---
    for row in trials.rows:
        if "text" in row:
            accession, kind = row["id"].split("/")
            mark = "GFP words" if GFP_WORDS.search(row["text"]) else "-"
            print(f"{PROTEINS[accession][0]:<20} {kind:<10} {mark:<10} {row['text']!r}")


if __name__ == "__main__":
    main()
