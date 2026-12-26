"""Finding 53: can a template made from texts stand for a name of several tokens, such as "Machu Picchu"?

    .venv/Scripts/python src/name_templates.py questions      (model: which two step questions does Qwen get right?)

The lens gives a direction for one token. A name of several tokens has none, so the paper makes one from texts: the mean
state at the end of texts that break off just before the name. First step here: 12 pairs of names, each name with a two
step question that needs it ("The Inca city that Hiram Bingham made famous in 1911 lies in the country of"). Only pairs
whose two questions Qwen answers right are used, 6 of places and 4 of people. The texts and the swaps follow.
"""

import argparse
import json
import sys

import play
from gguf_session import GGUFSession
from remove_jspace import why_not
from report_tests import ROOT, Trials

NAME = "name_templates_qwen4"


def material():
    return json.loads((ROOT / "data" / "name_pairs.json").read_text(encoding="utf-8"))["pairs"]


def ask_questions(session, trials):
    for number, pair in enumerate(material()):
        for side in pair["names"]:
            if side["name"] in trials.done:
                continue
            wrong, _, run, _, _ = why_not(session, {"prompt": side["question"], "answer": side["answer"]})
            trials.add({"id": side["name"], "pair": number, "kind": pair["kind"], "wrong": wrong, "text": run.text})


def usable_pairs(rows):
    """Numbers of the pairs with both questions right, in the order of the file."""
    right = {r["id"] for r in rows if not r["wrong"]}
    return [i for i, pair in enumerate(material()) if all(s["name"] in right for s in pair["names"])]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("questions",))
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials = Trials(NAME + "_questions")
    ask_questions(GGUFSession(play.MODELS["qwen4"]["gguf"], n_ctx=args.n_ctx, repack=False), trials)
    for r in trials.rows:
        print(f"{r['id']:<16}{'right' if not r['wrong'] else 'WRONG'}  {r['text']!r}")
    print("usable pairs:", usable_pairs(trials.rows))


if __name__ == "__main__":
    main()
