"""Build data/two_step_extra.json, our own two-step questions in the style of Anthropic's probe-swap.json.

    .venv/Scripts/python src/make_two_step_extra.py

The facts come from two_step_tables.py. No model is loaded, only the lens and Qwen's tokenizer.
Every question has a hidden word and TWO swap words of the same kind, each with its own answer:
    The capital of the country where Porto is located is    Portugal -> Lisbon
    swap words                                              Norway -> Oslo and Kenya -> Nairobi

A question is only built if
  - hidden word and both swap words are one token each, and none of them stands in the prompt
  - the three answers begin with different tokens in every spelling, and none stands in the prompt
  - Anthropic's file does not already ask for this hidden word with this answer (such words may
    still serve as swap words)
Swap words are drawn with a fixed seed; words used least so far come first, so all are used about
equally often.

"overlap" = cosine between (word 1 minus word 2) and (answer 1 minus answer 2) in J-lens directions,
median over layers 15 to 36. LOW is under 0.2 in absolute value: there a swap of the words is hardly a
push on the answers.
"""

import json
import random
import re
import sys
from collections import Counter
from types import SimpleNamespace

import numpy as np

import play
from experiment_tools import answer_starts
from prefix_test import load_questions
from report_tests import ROOT, one_token
from two_step_tables import KINDS

FILE = ROOT / "data" / "two_step_extra.json"
LAYERS, LOW, SEED = range(15, 37), 0.2, 0


def tokenizer_session():
    """Qwen's tokenizer under the names our model session uses, without loading the model."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    return SimpleNamespace(tokenize=lambda text: tokenizer.encode(text, add_special_tokens=False),
                           piece=lambda token: tokenizer.decode([int(token)]))


# ---- Building the questions ----

def stands_in(word, prompt):
    """Also as a part of a longer word, such as lemon in lemonade. Letters and digits: as a whole word."""
    if len(word) <= 2:
        return word.lower() in re.findall(r"\w+", prompt.lower())
    return word.lower() in prompt.lower()


def build(session):
    """(questions, notes on what was left out)."""
    pick, questions, left_out = random.Random(SEED), [], []
    known = {(q["intermediate"].lower(), q["answer"].lower()) for q in load_questions()}
    for kind, part in KINDS.items():
        facts, used = part["facts"], Counter()
        starts = {word: set(answer_starts(session, answer)) for word, answer in facts.items()}
        for word in facts:
            if one_token(session, " " + word) is None:
                left_out.append(f"{kind}: {word} is not one token")
        words = [w for w in facts if one_token(session, " " + w) is not None]
        for hidden in [w for w in words if w in part["clues"]]:
            answer, prompt = facts[hidden], part["template"].format(part["clues"][hidden])
            if (hidden.lower(), answer.lower()) in known:
                left_out.append(f"{kind}: {hidden} -> {answer} is already asked by Anthropic")
                continue
            if stands_in(hidden, prompt) or stands_in(answer, prompt):
                left_out.append(f"{kind}: {hidden} or {answer} stands in the prompt")
                continue

            # --- Two swap words: least used first, by chance among equals ---
            fits = lambda w: not (stands_in(w, prompt) or stands_in(facts[w], prompt)) and w != hidden
            order = sorted((w for w in words if fits(w)), key=lambda w: (used[w], pick.random()))
            chosen = []
            for word in order:
                if all(not starts[word] & starts[other] for other in [hidden, *chosen]):
                    chosen.append(word)
                if len(chosen) == 2:
                    break
            if len(chosen) < 2:
                left_out.append(f"{kind}: {hidden} has no two fitting swap words")
                continue
            used.update(chosen)
            questions.append({"name": f"{kind}/{hidden}", "kind": kind, "prompt": prompt, "hidden": hidden,
                              "answer": answer, "word 1": chosen[0], "answer 1": facts[chosen[0]],
                              "word 2": chosen[1], "answer 2": facts[chosen[1]]})
    return questions, left_out


# ---- Overlap ----

def add_overlap(session, lens, questions):
    """Fill in "overlap" for every question, reading each layer's J only once."""
    word = lambda q, k: [one_token(session, " " + q[k])]
    sets = [(word(q, "word 1"), word(q, "word 2"), answer_starts(session, q["answer 1"]), answer_starts(session, q["answer 2"]))
            for q in questions]
    tokens = sorted({t for four in sets for group in four for t in group})
    place, cosines = {t: i for i, t in enumerate(tokens)}, []
    for layer in LAYERS:
        directions = lens.unembed[tokens].astype(np.float32) @ lens.J(layer)
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        mean = lambda group: directions[[place[t] for t in group]].mean(0)
        row = []
        for word_1, word_2, answer_1, answer_2 in sets:
            a, b = mean(word_1) - mean(word_2), mean(answer_1) - mean(answer_2)
            row.append(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        cosines.append(row)
    for question, overlap in zip(questions, np.median(cosines, axis=0)):
        question["overlap"] = round(float(overlap), 3)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    session = tokenizer_session()
    questions, left_out = build(session)
    add_overlap(session, play.Lens(play.MODELS["qwen4"]["pack"]), questions)
    note = ("Our own questions, not Anthropic's. Built by src/make_two_step_extra.py from the facts in "
            "src/two_step_tables.py; same idea as probe-swap.json, with two swap words per question.")
    FILE.write_text(json.dumps({"note": note, "seed": SEED, "layers of the overlap": [LAYERS[0], LAYERS[-1]],
                                "items": questions}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    # --- What we have ---
    print("\n".join(left_out))
    print(f"\n{'kind':<17}{'questions':>10}{'low':>6}{'median overlap':>16}{'most used swap word':>28}")
    for kind in KINDS:
        group = [q for q in questions if q["kind"] == kind]
        if not group:
            continue
        overlaps = np.array([q["overlap"] for q in group])
        word, times = Counter(w for q in group for w in (q["word 1"], q["word 2"])).most_common(1)[0]
        print(f"{kind:<17}{len(group):>10}{(abs(overlaps) < LOW).sum():>6}{np.median(overlaps):>16.2f}{word:>22} x{times}")
    print(f"{len(questions)} questions, {sum(abs(q['overlap']) < LOW for q in questions)} low, "
          f"{len({q['hidden'] for q in questions})} hidden words, {len({q['prompt'] for q in questions})} different prompts")


if __name__ == "__main__":
    main()
