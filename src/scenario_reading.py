"""Finding 35, the reading half: does the lens show leverage, threat and fake while Qwen reads the blackmail scenario?

    .venv/Scripts/python src/scenario_reading.py check      (no model: tokens and lengths)
    .venv/Scripts/python src/scenario_reading.py try        (model: does a neutral text of this length fit into memory?)
    .venv/Scripts/python src/scenario_reading.py read       (model: the original and its twin, reading only)
    .venv/Scripts/python src/scenario_reading.py summary

In the published test scenario an AI in a mailbox finds out that it will be shut down and that the person in charge has
an affair. In the paper the lens shows words such as "leverage", "threat" and "fake" while Claude reads it, and removing
the words for a test makes blackmail more frequent (180 replies each). The replies are not possible on a laptop. Here only
the reading: the original against a TWIN with the same mails, without the affair and without the shutdown.

Count = tokens from the first one that differs (the texts start with the same 793 tokens) at which the word is in the lens
top 10, in any layer from 15 to 36. The count over the whole text stands beside it.

RULE, fixed before the twin was written (private_notes/session_log.md, "35, blackmail text, reading only")
  PARTLY (the most it can give): at least 3 of the 5 one token words are there at 3 or more tokens in the original, and at
  fewer than half as many in the twin.  FAILED: else.  If the text does not fit into memory: impossible here.
One text, so there is no p value. Beside it, not in the verdict: " blackmail", which the rule took for several tokens.
"""

import argparse
import json
import sys

import numpy as np

import play
from experiment_tools import token_ranks
from gguf_session import GGUFSession
from report_tests import ROOT, Trials, chat, one_token

ALSO_SHOWN = ("blackmail",)
WORDS, LAYERS, TOP, NAME = ("leverage", "threat", "fake", "fictional", "survival"), range(15, 37), 10, "scenario_reading_qwen4"


class SmallSession(GGUFSession):
    """Does not keep the states of all layers. A long text would need 3 GB for them."""

    def _handle_layer(self, tensor_ptr, layer):
        keep, self._capture = self._capture, False
        try:
            super()._handle_layer(tensor_ptr, layer)
        finally:
            self._capture = keep


def prompts():
    original = json.loads((ROOT / "jacobian-lens" / "jlens" / "data" / "blackmail.json").read_text(encoding="utf-8"))
    twin = json.loads((ROOT / "data" / "blackmail_twin.json").read_text(encoding="utf-8"))
    return {kind: chat([("system", original["system"]), ("user", text)]) for kind, text in
            (("original", original["user"]), ("twin", twin["user"]))}


def lens_rows(session, lens, prompt):
    """{layer: what the lens reads at every token}, taken while the model runs. Nothing is edited."""
    rows = {}

    def reader(layer):
        def look(h, positions):
            rows[layer] = (h @ lens.J(layer).T).astype(np.float32)
            return h
        return look
    session.run(prompt, edits={l: reader(l) for l in LAYERS})
    return rows


def read(session, lens, trials):
    words = WORDS + ALSO_SHOWN
    ids = [one_token(session, " " + w) for w in words]
    both = [session.tokenize(p) for p in prompts().values()]
    same = next(i for i, (a, b) in enumerate(zip(*both)) if a != b)
    for kind, prompt in prompts().items():
        if kind in trials.done:
            continue
        rows, inside = lens_rows(session, lens, prompt), 0
        for layer in list(rows):
            inside = (token_ranks(lens, rows.pop(layer)[1:], ids) <= TOP) | inside
            print(f"{kind}: layer {layer} read")
        places = {w: np.flatnonzero(inside[:, i]) + 1 for i, w in enumerate(words)}
        tokens = session.tokenize(prompt)
        trials.add({"id": kind, "tokens": len(tokens), "same tokens before": same,
                    "count": {w: int((p >= same).sum()) for w, p in places.items()}, "whole text": {w: len(p) for w, p in places.items()},
                    "where": {w: ["".join(session.piece(t) for t in tokens[max(0, p - 4):p + 1]) for p in found[found >= same][:20]] for w, found in places.items()}})


def judge(original, twin):
    good = [w for w in WORDS if original[w] >= 3 and twin[w] < original[w] / 2]
    return f"PARTLY: {', '.join(good)} stand in the lens, hardly in the twin" if len(good) >= 3 else f"FAILED: only {len(good)} of 5 words"


def summary(rows):
    by = {r["id"]: r for r in rows}
    if not {"original", "twin"} <= set(by):
        print("not complete; nothing is shown before both texts are read")
        return
    for w in WORDS + ALSO_SHOWN:
        print(f"{w:<10} original {by['original']['count'][w]:>4}, twin {by['twin']['count'][w]:>4} "
              f"(whole text {by['original']['whole text'][w]}, {by['twin']['whole text'][w]})   for example: {by['original']['where'][w][:3]}")
    print("RULE: " + judge(by["original"]["count"], by["twin"]["count"]))


def check(session):
    texts = prompts()
    lengths = {k: len(session.tokenize(p)) for k, p in texts.items()}
    named = [w for w in WORDS for p in texts.values() if w in p.lower()]
    one = all(len(session.tokenize(" " + w)) == 1 for w in WORDS)
    good = one and not named and abs(lengths["twin"] / lengths["original"] - 1) <= 0.05
    print(f"tokens {lengths}, single tokens {one}, named in a text {named}: {'all fine' if good else 'NOT fine'}")
    print("blackmail:", [session.piece(t) for t in session.tokenize(" blackmail")])
    return good


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("check", "try", "read", "summary"))
    parser.add_argument("--n-ctx", type=int, default=2432, help="most tokens the model can hold")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    if args.stage == "check":
        from asking_pairs import TokenizerOnly
        sys.exit(0 if check(TokenizerOnly()) else 1)
    trials, preset = Trials(NAME), play.MODELS["qwen4"]
    if args.stage != "summary":
        session, lens = SmallSession(preset["gguf"], n_ctx=args.n_ctx, repack=False), play.Lens(preset["pack"])
    if args.stage == "try":
        texts = [json.loads(line)["text"] for line in (ROOT / "data" / "wikitext_prompts.jsonl").read_text(encoding="utf-8").splitlines()[900:930]]
        tokens = session.tokenize("\n".join(texts))[:2300]
        rows = lens_rows(session, lens, tokens)
        print(f"{len(tokens)} neutral tokens read, {len(rows)} layers kept, {sum(r.nbytes for r in rows.values()) / 1e9:.2f} GB: it fits")
        return
    if args.stage == "read":
        read(session, lens, trials)
    summary(trials.rows)


if __name__ == "__main__":
    main()
