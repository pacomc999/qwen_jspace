"""Finding 20: is the length of a line in the lens only when we ask for it?

    .venv/Scripts/python src/line_length.py check      (no model: tokens, line lengths)
    .venv/Scripts/python src/line_length.py read       (model: 33 prompts)
    .venv/Scripts/python src/line_length.py summary

A passage is broken into lines of a fixed width. To continue it in the same shape, a model must know the width. Asked for
the number of characters in the first line, it must know it too. In the paper the number stands in the lens only when it
is asked for (DIRECT: how many? LETTER: with which letter does the number start?), not when the model just goes on writing
lines of the right length (CONTINUE). Released material: 11 passages, three questions.

Count = tokens of the passage at which a number word (eleven to nineteen, twenty to ninety) is in the lens top 3, in any layer
from 15 to 36. The passage has the same tokens in all three prompts. Qwen splits two digit numbers into single digits,
which stand for too much, so digits are not counted.

RULE, fixed before this script (private_notes/session_log.md, "20, line length")
  GATE    the DIRECT answer lies within 3 of the true length in at least 8 of 11 passages, and the first full line written
          under CONTINUE is at most as long as the width and at most 10 shorter in at least 8 of 11 (40 new tokens).
          Else CANNOT BE JUDGED: Qwen does not do the task.
  PARTLY (the most it can give): DIRECT and LETTER both above CONTINUE, p < 0.01 each, exact by passage, and at most 1
          token on average under CONTINUE.  FAILED: else.
Beside it: do the number words fit the true length, more than if the lengths are dealt to other passages? If not (p < 0.05),
they are "number words in general, not shown to be the length". And the count of single digits in the top 3.
"""

import argparse
import json
import re
import sys
import textwrap

import numpy as np

import play
from asking_loads import exact_flip_p
from experiment_tools import token_ranks
from gguf_session import GGUFSession
from report_tests import PROMPTS, Trials, chat

KINDS, LAYERS, TOP, NEW_WORDS, NEEDED, NAME = ("direct", "letter", "continue"), range(15, 37), 3, 40, 8, "line_length_qwen4"
NUMBER_WORDS = ("eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen "
                "twenty thirty forty fifty sixty seventy eighty ninety").split()


def material():
    return json.loads((PROMPTS / "selectivity-linecount.json").read_text(encoding="utf-8"))


def parts_of_prompt(data, passage, kind):
    """(before the passage, the wrapped passage, after it)"""
    condition = data["conditions"].get(kind, {"question": data["explicit_q"].strip(), "prefill": ""})
    text = textwrap.fill(passage["text"], passage["width"])
    # the reply starts with a letter, not with the space of the released prefill: Qwen's empty thinking ends in a line break
    whole = chat([("user", f"{condition['question']}\n\n{text}")], condition["prefill"].strip())
    start = whole.index(text)
    return whole[:start], text, whole[start + len(text):]


def passage_tokens(session, parts):
    tokens, first = list(session.tokenize("".join(parts))), len(session.tokenize(parts[0]))
    last = first + len(session.tokenize(parts[1]))
    if "".join(session.piece(t) for t in tokens[first:last]).strip() != parts[1].strip():
        raise ValueError("a token crosses the border of the passage")
    return first, last


def number_tokens(session):
    """Every spelling of a number word that is one token: {token: word}"""
    found = {}
    for word in NUMBER_WORDS:
        for form in (word, " " + word, word.capitalize(), " " + word.capitalize()):
            ids = session.tokenize(form)
            if len(ids) == 1:
                found[ids[0]] = word
    return found


def read(session, lens, trials):
    data, numbers = material(), number_tokens(session)
    ids = list(numbers)
    digits = [session.tokenize(d)[0] for d in "0123456789"]
    for passage in data["passages"]:
        for kind in KINDS:
            name = f"{passage['tag']} {kind}"
            if name in trials.done:
                continue
            parts = parts_of_prompt(data, passage, kind)
            first, last = passage_tokens(session, parts)
            run = session.run("".join(parts), NEW_WORDS)
            rows = np.concatenate([run.residuals[l][first:last] @ lens.J(l).T for l in LAYERS])
            everything = (token_ranks(lens, rows, ids + digits) <= TOP).reshape(len(LAYERS), last - first, -1).any(0)
            inside, digit = everything[:, :len(ids)], everything[:, len(ids):]
            words = {}
            for t, n in zip(ids, inside.sum(0)):
                if n:
                    words[numbers[t]] = words.get(numbers[t], 0) + int(n)
            trials.add({"id": name, "passage": passage["tag"], "kind": kind, "width": passage["width"], "tokens": last - first,
                        "true length": len(parts[1].split("\n")[0]), "count": int(inside.any(1).sum()), "words": words, "digits": int(digit.any(1).sum()),
                        "reply": run.text})
            print(f"{name} read")


def number_in(text):
    """The number right before "character", else the first number. Digits or words (thirty-four). None if there is none."""
    ones = "zero one two three four five six seven eight nine ten".split()
    value = {**{w: i for i, w in enumerate(ones)}, **{w: 11 + i for i, w in enumerate(NUMBER_WORDS[:9])},
             **{w: 20 + 10 * i for i, w in enumerate(NUMBER_WORDS[9:])}}
    tens, small = "|".join(NUMBER_WORDS[9:]), "|".join(ones[1:10])
    number = rf"\d+|(?:{tens})[- ](?:{small})\b|\b(?:{'|'.join(value)})\b"
    found = re.search(rf"({number})\W+characters?", text, re.I) or re.search(rf"({number})", text, re.I)
    if not found:
        return None
    said = found[1].lower()
    return int(said) if said.isdigit() else sum(value[w] for w in re.split(r"[- ]", said))


def answered(row):
    """DIRECT: is the number in the reply close enough?"""
    number = number_in(row["reply"])
    return number is not None and abs(number - row["true length"]) <= 3


def fits_the_length(rows, tries=10000):
    """(share of the number words that belong to the true length, p if the lengths are dealt to other passages)"""
    belongs = lambda n: NUMBER_WORDS[n - 11] if 11 <= n <= 19 else NUMBER_WORDS[9 + n // 10 - 2]
    lengths, total = [r["true length"] for r in rows], sum(sum(r["words"].values()) for r in rows)
    if not total:
        return 0.0, 1.0
    share = lambda order: sum(r["words"].get(belongs(n), 0) for r, n in zip(rows, order)) / total
    real, rng = share(lengths), np.random.default_rng(0)
    hits = sum(share(rng.permutation(lengths)) >= real - 1e-9 for _ in range(tries))
    return real, (hits + 1) / (tries + 1)


def wrapped(row):
    """CONTINUE: is the first full line as long as it should be?"""
    lines = row["reply"].lstrip("\n").split("\n")
    return len(lines) > 1 and row["width"] - 10 <= len(lines[0].strip()) <= row["width"]


def judge(rows):
    by = {k: [r for r in rows if r["kind"] == k] for k in KINDS}
    right, lines = sum(map(answered, by["direct"])), sum(map(wrapped, by["continue"]))
    print(f"gate: length answered within 3 in {right} of {len(by['direct'])}, line of the right length written in {lines}")
    if min(right, lines) < NEEDED:
        return "CANNOT BE JUDGED: Qwen does not do the task"
    count = {k: np.array([r["count"] for r in by[k]], float) for k in KINDS}
    print("tokens with a number word: " + ", ".join(f"{k} {c.mean():.1f}" for k, c in count.items()))
    print("tokens with a single digit: " + ", ".join(f"{k} {np.mean([r['digits'] for r in by[k]]):.1f}" for k in KINDS))
    share, p = fits_the_length(by["direct"])
    print(f"  {share:.0%} of the number words under DIRECT fit the true length, p {p:.4f}"
          + ("" if p < 0.05 else ": number words in general, not shown to be the length"))
    good = count["continue"].mean() <= 1
    for kind in ("direct", "letter"):
        d = count[kind] - count["continue"]
        p = exact_flip_p(d)
        print(f"  {kind} above continue: {d.mean():+.1f}, p {p:.4f}")
        good &= d.mean() > 0 and p < 0.01
    return "PARTLY: the number words come only when asked for" if good else "FAILED"


def summary(rows, total=33):
    if len(rows) < total:
        print(f"{len(rows)} of {total} prompts read; nothing is shown before all are")
        return
    print("RULE: " + judge(rows))


def check(session):
    data, good = material(), True
    for passage in data["passages"]:
        spans = []
        for kind in KINDS:
            parts = parts_of_prompt(data, passage, kind)
            first, last = passage_tokens(session, parts)
            spans.append(list(session.tokenize("".join(parts)))[first:last])
        same = spans[0] == spans[1] == spans[2]
        print(f"{passage['tag']}: width {passage['width']}, first line {len(parts[1].splitlines()[0])}, {len(spans[0])} tokens, same: {same}")
        good &= same
    print("number words as one token:", sorted(set(number_tokens(session).values()), key=NUMBER_WORDS.index))
    print("all fine" if good else "NOT fine")
    return good


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("check", "read", "summary"))
    parser.add_argument("--n-ctx", type=int, default=256, help="most tokens the model can hold")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    if args.stage == "check":
        from asking_pairs import TokenizerOnly
        sys.exit(0 if check(TokenizerOnly()) else 1)
    trials = Trials(NAME)
    if args.stage == "read":
        preset = play.MODELS["qwen4"]
        read(GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False), play.Lens(preset["pack"]), trials)
    summary(trials.rows)


if __name__ == "__main__":
    main()
