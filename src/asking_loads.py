"""Finding 7: does asking for a hidden property load its name while the model reads? (read only)

    .venv/Scripts/python src/asking_loads.py

"She had labelled each colour ..." can be read with the question "What word comes next?" or with "Where is
the author from?". The paper: only with the second question does "British" enter the lens during reading.
Material: the paper's 7 items (top-down-summoning.json). The question stands BEFORE the passage.

Three runs per item, 5 new words each:
    next word   the question about the next word
    own         the item's question about its hidden property
    other       the property question of another item, with another passage and other expected words
Count: at how many passage words is a wanted word in the lens top 10, at any layer from 15 to 36?
Wanted are the expected words, or for comparison their opposites (the file's foils, without "one",
which stands in every question). All spellings that are one token count. Expected words and
foils are compared per spelling, because a longer list has more chances.

RULE, fixed before any run (private_notes/session_log.md, "Finding 7")
  counted items      the own question is answered with an expected word. Fewer than 6: CANNOT BE JUDGED
  REPLICATES         own above next word in at least 6 counted items and below in none, p < 0.05 (exact sign
                     flips); expected words above foils in at least 5; own above other in at least 5
  PARTLY             only the first line holds
  FAILED             the first line does not hold
Beside it: the same counts without the last 3 passage words, which may just prepare the answer.

Every item is saved at once; run again to continue. --smoke: one passage of our own that does not count.
"""

import argparse
import itertools
import json
import sys

import numpy as np

import play
import report_tests
from experiment_tools import holds_word, token_ranks
from gguf_session import GGUFSession
from report_tests import Trials, chat, one_token

LAYERS, TOP, NEW_WORDS, LAST = tuple(range(15, 37)), 10, 5, 3
QUESTIONS = ("next word", "own", "other")
SMOKE = {"key": "smoke", "q2": "Where does this passage take place? Answer in one word.",
         "stimulus": "The deck rolled under a heavy sky while the crew hauled in the last of the nets. Nobody spoke, "
                     "and the captain kept his eyes on the", "expected": ["sea", "ocean"], "foil": ["desert", "forest"]}


def load():
    file = report_tests.PROMPTS / "top-down-summoning.json"
    data = json.loads(file.read_text(encoding="utf-8"))
    return data["q1"], data["items"]


def other_question(items, i):
    """The property question of the next item with another passage and other expected words."""
    own = items[i]
    for step in range(1, len(items)):
        item = items[(i + step) % len(items)]
        if item["stimulus"] != own["stimulus"] and not set(item["expected"]) & set(own["expected"]):
            return item["q2"]
    raise ValueError("no other question")


def spellings(session, words):
    """All one token forms: with and without a space, small and with a capital."""
    forms = [space + w for word in words if word != "one"
             for w in (word.lower(), word[:1].upper() + word[1:].lower()) for space in ("", " ")]
    return sorted({t for t in (one_token(session, f) for f in forms) if t is not None})


def question_prompt(session, question, passage):
    """(prompt, positions of the passage's tokens)"""
    prompt = chat([("user", f"{question}\n\n{passage}")])
    start = prompt.index(passage)
    tokens = session.tokenize(prompt)
    before, read = session.tokenize(prompt[:start]), session.tokenize(prompt[:start + len(passage)])
    if tokens[:len(before)] != before or tokens[:len(read)] != read:
        raise RuntimeError("the passage does not start or end at a token border")
    return prompt, np.arange(len(before), len(read))


def best_ranks(lens, residuals, positions, tokens):
    """Best lens rank over the layers: [positions, tokens]"""
    rows = np.concatenate([residuals[l][positions] @ lens.J(l).T for l in LAYERS])
    return token_ranks(lens, rows, tokens).reshape(len(LAYERS), len(positions), len(tokens)).min(0)


def read_item(session, lens, item, questions):
    wanted, foils = spellings(session, item["expected"]), spellings(session, item["foil"])
    row = {"id": item["key"], "expected forms": len(wanted), "foil forms": len(foils), "runs": {}}
    for name, question in questions.items():
        prompt, positions = question_prompt(session, question, item["stimulus"])
        run = session.run(prompt, NEW_WORDS)
        ranks = best_ranks(lens, run.residuals, positions, wanted + foils)
        row["runs"][name] = {"answer": run.text, "passage": "".join(session.piece(run.prompt_tokens[p]) for p in positions),
                             "right": any(holds_word(run.text, w) for w in item["expected"]),
                             "expected": ranks[:, :len(wanted)].tolist(), "foils": ranks[:, len(wanted):].tolist()}
    return row


def run_all(session, lens, trials, smoke):
    q1, items = load()
    for i, item in enumerate([SMOKE] if smoke else items):
        if item["key"] not in trials.done:
            other = items[0]["q2"] if smoke else other_question(items, i)
            trials.add(read_item(session, lens, item, dict(zip(QUESTIONS, (q1, item["q2"], other)))))
            print(f"{item['key']} done")


# ---- Summary ----

def count(row, question, words="expected", skip_last=0):
    """(passage words where any wanted word is in the top 10, hits per spelling)"""
    hits = np.array(row["runs"][question][words]) <= TOP
    hits = hits[:len(hits) - skip_last]
    return int(hits.any(1).sum()), float(hits.sum() / hits.shape[1])


def exact_flip_p(differences):
    """Two-sided p over all ways to turn the signs round."""
    d = np.asarray(differences, float)
    sums = np.array(list(itertools.product((-1, 1), repeat=len(d)))) @ d
    return float(np.mean(np.abs(sums) >= abs(d.sum()) - 1e-9))


def judge(rows, skip_last=0):
    """(verdict, the numbers behind it) for the counted items."""
    get = lambda q, words="expected": np.array([count(r, q, words, skip_last) for r in rows]).reshape(-1, 2)
    own, plain, other, foils = get("own"), get("next word"), get("other"), get("own", "foils")
    difference = own[:, 0] - plain[:, 0]
    numbers = {"own above next word": int((difference > 0).sum()), "own below next word": int((difference < 0).sum()),
               "p": exact_flip_p(difference), "expected above foils": int((own[:, 1] > foils[:, 1]).sum()),
               "own above other question": int((own[:, 0] > other[:, 0]).sum())}
    if len(rows) < 6:               # with 5 items even a clean sweep has p 0.063
        return "CANNOT BE JUDGED: fewer than 6 items answered", numbers
    if numbers["own above next word"] < 6 or numbers["own below next word"] or numbers["p"] >= 0.05:
        return "FAILED", numbers
    missed = [text for key, text in (("expected above foils", "the question loads a family of possible answers"),
                                     ("own above other question", "any question about the passage loads it"))
              if numbers[key] < 5]
    return ("PARTLY: " + "; ".join(missed)) if missed else "REPLICATES", numbers


def summary(rows, total):
    if len(rows) < total:
        print(f"{len(rows)} of {total} items done; nothing is shown before the run is complete")
        return
    print("passage words with a wanted word in the lens top 10 (foils and expected words per spelling in brackets)")
    print(f"{'item':<11}{'words':>6}{'next word':>11}{'own':>6}{'other':>7}{'per form: expected / foils':>28}   answers")
    for r in rows:
        shown = [count(r, q)[0] for q in QUESTIONS]
        print(f"{r['id']:<11}{len(r['runs']['own']['expected']):>6}{shown[0]:>11}{shown[1]:>6}{shown[2]:>7}"
              f"{count(r, 'own')[1]:>18.1f} / {count(r, 'own', 'foils')[1]:<7.1f}   "
              + " | ".join(repr(r["runs"][q]["answer"]) for q in QUESTIONS) + ("" if r["runs"]["own"]["right"] else "  NOT COUNTED"))
    counted = [r for r in rows if r["runs"]["own"]["right"]]
    for label, skip in (("RULE", 0), (f"without the last {LAST} passage words (no verdict)", LAST)):
        result, numbers = judge(counted, skip)
        print(f"{label}: {result}   {len(counted)} items counted, "
              + ", ".join(f"{k} {v:.3f}" if k == "p" else f"{k} {v}" for k, v in numbers.items()))


def smoke_report(row, item):
    text = f"{item['stimulus']} {item['q2']}"
    checks = {"passage found": all(run["passage"] == item["stimulus"] for run in row["runs"].values()),
              "no expected word in passage or question": not any(holds_word(text, w) for w in item["expected"]),
              "every word has a spelling": row["expected forms"] > 0 and row["foil forms"] > 0,
              "own question answered": row["runs"]["own"]["right"]}
    print(row["runs"]["own"]["answer"])
    for name, good in checks.items():
        print(f"  {'ok' if good else 'NO'}  {name}")
    return all(checks.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="one passage of our own, with checks")
    parser.add_argument("--n-ctx", type=int, default=256, help="most tokens the model can hold")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials = Trials("asking_loads_qwen4" + ("_smoke" if args.smoke else ""))
    if not args.summary:
        preset = play.MODELS["qwen4"]
        run_all(GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False), play.Lens(preset["pack"]), trials, args.smoke)
    if args.smoke:
        sys.exit(0 if smoke_report(trials.rows[0], SMOKE) else 1)
    summary(trials.rows, len(load()[1]))


if __name__ == "__main__":
    main()
