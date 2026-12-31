"""Anthropic's 90 two-step questions: does swapping the hidden middle word change the answer?

Example: "The capital of the country where Lyon is located is". The model must think
"France" (never written), then say "Paris". We swap France -> Italy inside the model and
count how often it now says "Rome". Questions: jacobian-lens/data/experiments/probe-swap.json.

    .venv/Scripts/python src/swap_eval.py --model 4b --limit 30
    .venv/Scripts/python src/swap_eval.py --model qwen4 --limit 30

Every question is saved as one line in results/swap_eval/<model>.jsonl; run again with a
higher --limit to continue. --summary only prints the totals.

Counted only if the model answers correctly without a swap, and both words are one token.
Control: the same swap towards an unrelated word must NOT give the swap answer.
Anthropic used these questions to compare parts of linear probes; with plain J-lens directions, as
here, they report 60%. Difference: we read up to 4 new tokens, because Qwen writes numbers digit by
digit after a space.
"""

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

import play
from gguf_session import GGUFSession

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "jacobian-lens" / "data" / "experiments" / "probe-swap.json"

# Layer bands to try: our first middle band, later, both, and the paper's workspace range
# (about 38% to 92% of the way through, measured on Claude Sonnet 4.5)
BANDS = {"4b": {"middle": (10, 20), "late": (16, 26), "wide": (4, 26), "paper": (12, 29)},
         "qwen4": {"middle": (13, 25), "late": (22, 34), "wide": (6, 34), "paper": (15, 36)}}
NUMBERS = dict(zip("zero one two three four five six seven eight nine ten eleven twelve".split(),
                   map(str, range(13))))


def says(text, answer):
    """Does the text start with this answer? (whole word, 'four' = '4', case ignored)"""
    words = re.findall(r"\w+", text.lower())
    target = re.findall(r"\w+", answer.lower())
    same = lambda w: NUMBERS.get(w, w)
    return [same(w) for w in words[:len(target)]] == [same(w) for w in target]


def best_ranks(lens, run, token, layers):
    """{layer: best rank of a word over all prompt positions} (1 = the lens's top word)."""
    # one readout for all layers at once: its cost is mostly loading the word matrix
    rows = [run.residuals[layer][1:] @ lens.J(layer).T for layer in layers]   # skip position 0
    scores = lens.readout(np.concatenate(rows))
    ranks = (scores > scores[:, [token]]).sum(1) + 1
    per_layer = ranks.reshape(len(rows), -1).min(1)
    return {layer: int(rank) for layer, rank in zip(layers, per_layer)}


def ask(session, lens, bands, item, other_word, row):
    """Fill in one question: normal answer, what the lens sees, and every swap variant.

    row: what an earlier run already saved (or just the name); only missing parts are run.
    """
    ids = {}
    for key, word in (("src", item["intermediate"]), ("dst", item["swap_to"]), ("other", other_word)):
        tokens = session.tokenize(" " + word)
        if len(tokens) != 1:
            return {**row, "skip": f"{word} is {len(tokens)} tokens"}
        ids[key] = tokens[0]
    prompt = item["prompt"].rstrip()
    clean = session.run(prompt, 4)
    row["normal"] = clean.text
    if not says(clean.text, item["answer"]):
        return {**row, "skip": "wrong without a swap"}
    if "rank" not in row:
        first, last = bands["wide"]
        row["rank"] = best_ranks(lens, clean, ids["src"], range(first, last + 1, 4))

    for kind, word, names in (("swaps", "dst", bands), ("control", "other", ("wide", "paper"))):
        saved = row.setdefault(kind, {})
        for name in names:
            layers = [l for l in lens.layers if bands[name][0] <= l <= bands[name][1]]
            for scale in (1, 2):
                if f"{name} x{scale}" not in saved:
                    edits = play.swap_edits(lens, ids["src"], ids[word], layers, clean.residuals, scale)
                    saved[f"{name} x{scale}"] = session.run(prompt, 4, edits=edits).text
    return row


def complete(row, bands):
    """Is nothing left to run for this question?"""
    return "skip" in row or ("swaps" in row and len(row["swaps"]) == 2 * len(bands))


def summary(rows, items):
    used = [r for r in rows if "swaps" in r]
    shared = lambda kind: [n for n in used[0][kind] if all(n in r[kind] for r in used)]
    skipped = [r["skip"] for r in rows if "skip" in r]
    wrong = sum(s.startswith("wrong") for s in skipped)
    print(f"\n{len(rows)} questions: {len(used)} counted, {wrong} wrong without a swap, "
          f"{len(skipped) - wrong} with a word that is not one token")
    if not used:
        return
    print(f"{'swap':<18} {'new answer':>11} {'old answer':>11} {'something else':>15}")
    for kind in ("swaps", "control"):
        for name in shared(kind):
            new = sum(says(r[kind][name], items[r["name"]]["swap_answer"]) for r in used)
            old = sum(says(r[kind][name], items[r["name"]]["answer"]) for r in used)
            label = name if kind == "swaps" else f"control {name}"
            print(f"{label:<18} {new:>11} {old:>11} {len(used) - new - old:>15}")
    print("the lens sees the hidden word (top 10 at some position), by layer:")
    print("  " + ", ".join(f"{l}: {sum(r['rank'][l] <= 10 for r in used)}" for l in used[0]["rank"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=play.MODELS, default="4b")
    parser.add_argument("--limit", type=int, default=30, help="how many questions (90 = all)")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

    # --- The questions, in a fixed random order so a first batch is a fair sample ---
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))["items"]
    random.Random(0).shuffle(questions)
    items = {q["name"]: q for q in questions}
    assert len(items) == len(questions), "question names must be unique"

    out = ROOT / "results" / "swap_eval" / f"{args.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = out.read_text(encoding="utf-8").splitlines() if out.exists() else []
    rows = {r["name"]: r for r in map(json.loads, lines)}
    bands = BANDS[args.model]
    todo = [] if args.summary else [q for q in questions[:args.limit]
                                    if not complete(rows.get(q["name"], {}), bands)]

    if todo:
        preset = play.MODELS[args.model]
        session, lens = GGUFSession(preset["gguf"]), play.Lens(preset["pack"])
        for q in todo:
            start = time.time()
            # the control word: another question's target, from a different kind of question
            others = [o["swap_to"] for o in questions if o["category"] != q["category"]
                      and o["swap_to"] not in (q["swap_to"], q["intermediate"])
                      and len(session.tokenize(" " + o["swap_to"])) == 1]
            row = ask(session, lens, bands, q, random.Random(q["name"]).choice(others),
                      rows.get(q["name"], {"name": q["name"]}))
            rows[q["name"]] = json.loads(json.dumps(row))    # layer numbers become text, as in the file
            text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows.values())
            part = out.with_suffix(".tmp")                   # never leave a half written file
            part.write_text(text, encoding="utf-8")
            part.replace(out)
            print(f"{len(rows):>3} {q['name']:<28} {row.get('skip') or row['swaps']['paper x1']!r}"
                  f"  (want {q['swap_answer']!r}, {time.time() - start:.0f}s)")
    summary(list(rows.values()), items)


if __name__ == "__main__":
    main()
