"""Finding 7 with our own passages: does asking for a hidden property load its name while the model reads? (read only)

    .venv/Scripts/python src/asking_pairs.py --check       (no model: lengths, spellings, words that give it away)
    .venv/Scripts/python src/asking_pairs.py --smoke       (one spare pair)
    .venv/Scripts/python src/asking_pairs.py --gate        (answers only: which pairs count?)
    .venv/Scripts/python src/asking_pairs.py               (the counted pairs, with the lens)

The paper's 7 items could not decide it here, Qwen answered only 4 (asking_loads.py). So we wrote 12 pairs, saved in
data/asking_pairs.json before any run. A pair is one question and two passages with opposite answers (rain / sun).
The expected words of one passage are the opposites of the other, so uneven word lists cancel out within a pair.

Three questions per passage, as before: next word, own, other (the question of the next counted pair).
Count: at how many passage tokens is an expected word in the lens top 10, at any layer from 15 to 36?

RULE, fixed before the items were written (private_notes/session_log.md, "Finding 7, follow-up")
  gate          a pair counts if both answers hold an expected word. Under 8 pairs: up to 4 replacement pairs, once.
                Still under 8: CANNOT BE JUDGED
  tests         by pair (mean of its two passages), exact sign flips
  1 ASKING      own above next word, p < 0.01, and above it in at least two thirds of the passages
  2 RIGHT NAME  own question: expected words above opposite words, p < 0.05
  3 THIS ONE    own above other question, p < 0.05
  4 NOT THE END line 1 without the last 3 passage tokens, p < 0.05
  Shown apart, no verdict: pairs about the form of a text (as in the paper) and pairs about its topic, and how many
  passages hold an expected word at 5 or more tokens even with the next word question (then little is left to gain).
  REPLICATES    all four.  PARTLY: line 1 holds, another is missed.  FAILED: line 1 does not hold
"""

import argparse
import json
import sys

import numpy as np

import llama_ffi
import play
from asking_loads import LAST, NEW_WORDS, count, exact_flip_p, load, question_prompt, read_item, spellings
from experiment_tools import holds_word
from gguf_session import GGUFSession
from report_tests import ROOT, Trials

ITEMS, FEWEST, LENGTHS = ROOT / "data" / "asking_pairs.json", 8, (20, 40)
MISSED = {"RIGHT NAME": "the question loads a family of possible answers",
          "THIS ONE": "any question about the passage loads it",
          "NOT THE END": "only while preparing the answer"}


def passages(pair):
    """The two passages of a pair as items for read_item; each one's foils are the other one's words."""
    a, b = pair["items"]
    return [{"key": f"{pair['pair']} {i + 1}", "stimulus": own["passage"], "expected": own["expected"], "foil": opposite["expected"]}
            for i, (own, opposite) in enumerate(((a, b), (b, a)))]


def words_of(pair):
    return {w.lower() for item in pair["items"] for w in item["expected"]}


def problems(pair, session):
    """What is wrong with a pair, found without running the model."""
    found = [f"question holds '{w}'" for w in words_of(pair) if holds_word(pair["question"], w)]
    for item in passages(pair):
        length = len(session.tokenize(item["stimulus"]))
        if not LENGTHS[0] <= length <= LENGTHS[1]:
            found.append(f"{item['key']}: {length} tokens")
        found += [f"{item['key']} holds '{w}'" for w in words_of(pair) if holds_word(item["stimulus"], w)]
        found += [f"'{w}' has no one token spelling" for w in item["expected"] if not spellings(session, [w])]
        if not 2 <= len(item["expected"]) <= 3:
            found.append(f"{item['key']}: 2 or 3 words needed")
    return found


def answer_all(session, pairs, trials):
    """The gate: the own question on every passage, answers only."""
    for pair in pairs:
        for item in passages(pair):
            if item["key"] not in trials.done:
                prompt, _ = question_prompt(session, pair["question"], item["stimulus"])
                text = session.run(prompt, NEW_WORDS).text
                trials.add({"id": item["key"], "answer": text, "right": any(holds_word(text, w) for w in item["expected"])})


def counted_pairs(pairs, answers):
    right = {r["id"] for r in answers if r["right"]}
    return [p for p in pairs if all(item["key"] in right for item in passages(p))]


def other_question(pairs, i):
    """The question of the next counted pair with another property and no word in common."""
    for step in range(1, len(pairs)):
        other = pairs[(i + step) % len(pairs)]
        if other["question"] != pairs[i]["question"] and not words_of(other) & words_of(pairs[i]):
            return other["question"]
    raise ValueError("no other question")


def read_pair(session, lens, pair, other, trials):
    questions = {"next word": load()[0], "own": pair["question"], "other": other}
    for item in passages(pair):
        if item["key"] not in trials.done:
            trials.add({**read_item(session, lens, item, questions), "pair": pair["pair"]})
            print(f"{item['key']} done")


def read_all(session, lens, pairs, trials):
    for i, pair in enumerate(pairs):
        read_pair(session, lens, pair, other_question(pairs, i), trials)


# ---- Summary ----

def judge(rows):
    """(verdict, {test: (mean difference, p)}, share of passages where own is above next word)"""
    get = lambda question, words="expected", skip=0: np.array([count(r, question, words, skip)[0] for r in rows], float)
    names = list(dict.fromkeys(r["pair"] for r in rows))
    by_pair = lambda d: np.array([d[[r["pair"] == n for r in rows]].mean() for n in names])
    differences = {"ASKING": get("own") - get("next word"), "RIGHT NAME": get("own") - get("own", "foils"),
                   "THIS ONE": get("own") - get("other"),
                   "NOT THE END": get("own", skip=LAST) - get("next word", skip=LAST)}
    tests = {name: (float(d.mean()), exact_flip_p(by_pair(d))) for name, d in differences.items()}
    above = float((differences["ASKING"] > 0).mean())
    if len(names) < FEWEST:
        return "CANNOT BE JUDGED: fewer than 8 pairs answered", tests, above
    holds = {name: mean > 0 and p < (0.01 if name == "ASKING" else 0.05) for name, (mean, p) in tests.items()}
    if not (holds["ASKING"] and above >= 2 / 3):
        return "FAILED", tests, above
    missed = [text for name, text in MISSED.items() if not holds[name]]
    return ("PARTLY: " + "; ".join(missed)) if missed else "REPLICATES", tests, above


def report_gate(pairs, answers):
    print("\n".join(f"{r['id']:<16}{r['answer']!r}{'' if r['right'] else '   NOT COUNTED'}" for r in answers))
    counted = counted_pairs(pairs, answers)
    print(f"{len(counted)} of {len(pairs)} pairs count" + ("" if len(counted) >= FEWEST else ": too few"))
    return counted


def summary(rows, counted):
    if not counted or len(rows) < 2 * len(counted):
        print(f"{len(rows)} of {2 * len(counted)} passages done; nothing is shown before the run is complete")
        return
    print(f"passage tokens with an expected word in the lens top 10\n{'passage':<16}{'tokens':>7}{'next word':>11}{'own':>5}{'other':>7}{'opposite words':>16}")
    for r in rows:
        shown = [count(r, q)[0] for q in ("next word", "own", "other")]
        print(f"{r['id']:<16}{len(r['runs']['own']['expected']):>7}{shown[0]:>11}{shown[1]:>5}{shown[2]:>7}{count(r, 'own', 'foils')[0]:>16}")
    verdict, tests, above = judge(rows)
    kinds = {p["pair"]: p["kind"] for p in counted}
    for name, (mean, p) in tests.items():
        print(f"  {name:<12} {mean:+.2f} tokens, p {p:.4f}")
    print(f"  own above next word in {above:.0%} of the passages")
    for kind in sorted({kinds[r["pair"]] for r in rows}):          # described only
        some = [r for r in rows if kinds[r["pair"]] == kind]
        means = [np.mean([count(r, q)[0] for r in some]) for q in ("next word", "own", "other")]
        print(f"  {kind} pairs ({len(some) // 2}): next word {means[0]:.1f}, own {means[1]:.1f}, other {means[2]:.1f} tokens (no verdict)")
    full = sum(count(r, "next word")[0] >= 5 for r in rows)
    print(f"  {full} of {len(rows)} passages hold an expected word at 5 or more tokens with the next word question (no verdict)")
    print(f"RULE: {verdict}")


def smoke_report(rows, pair, session):
    checks = {"passages found": all(run["passage"] == item["stimulus"] for r, item in zip(rows, passages(pair)) for run in r["runs"].values()),
              "nothing given away, all words have a spelling": not problems(pair, session)}
    for r in rows:
        print(f"{r['id']}: {r['runs']['own']['answer']!r}, {'right' if r['runs']['own']['right'] else 'wrong'}")
    for name, good in checks.items():
        print(f"  {'ok' if good else 'NO'}  {name}")
    return all(checks.values())


class TokenizerOnly(GGUFSession):
    """Only the word pieces of the model file, no weights: enough for --check, small and quick."""

    def __init__(self):
        self.api = api = llama_ffi.load()
        self._log = llama_ffi.LogCallback(lambda level, text, _: None)
        api.llama_log_set(self._log, None)
        api.llama_backend_init()
        settings = api.llama_model_default_params()
        settings.vocab_only = True
        self.model = api.llama_model_load_from_file(str(play.MODELS["qwen4"]["gguf"]).encode(), settings)
        self.vocab = api.llama_model_get_vocab(self.model)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, text in (("check", "look at the passages without a model"), ("smoke", "the spare pair, with checks"),
                       ("gate", "answers only"), ("summary", "only print the totals so far")):
        parser.add_argument("--" + name, action="store_true", help=text)
    parser.add_argument("--n-ctx", type=int, default=256, help="most tokens the model can hold")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    data = json.loads(ITEMS.read_text(encoding="utf-8"))
    pairs = data["pairs"] + data["replacements"]
    if args.check:
        session, bad = TokenizerOnly(), 0
        for pair in pairs + [data["smoke"]]:
            found = problems(pair, session)
            bad += len(found)
            print(f"{pair['pair']:<14}" + "/".join(str(len(session.tokenize(i["stimulus"]))) for i in passages(pair)) + " tokens  " + ("; ".join(found) or "ok"))
        sys.exit(1 if bad else 0)

    gate, trials = Trials("asking_pairs_qwen4_gate"), Trials("asking_pairs_qwen4" + ("_smoke" if args.smoke else ""))
    preset = play.MODELS["qwen4"]
    session = None if args.summary else GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
    if args.smoke:
        read_pair(session, play.Lens(preset["pack"]), data["smoke"], pairs[0]["question"], trials)
        sys.exit(0 if smoke_report(trials.rows, data["smoke"], session) else 1)
    if args.gate:
        answer_all(session, pairs, gate)
    counted = report_gate(pairs, gate.rows)
    if args.gate or len(counted) < FEWEST:
        sys.exit(0 if len(counted) >= FEWEST else 1)
    if session:
        read_all(session, play.Lens(preset["pack"]), counted, trials)
    summary(trials.rows, counted)


if __name__ == "__main__":
    main()
