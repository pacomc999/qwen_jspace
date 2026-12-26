"""Finding 16: do the steps of a sum enter the lens in the order in which they are calculated? (read only)

    .venv/Scripts/python src/arithmetic_order.py --choose     (first: which wording is answered at all?)
    .venv/Scripts/python src/arithmetic_order.py --smoke
    .venv/Scripts/python src/arithmetic_order.py

"((8 - 5) + 4) + 2 = " needs 3 first, then 7, then 9. The paper reads such steps in order and also swaps them.
We only read, so the best possible result here is "partly".

Problems of our own, because Qwen writes numbers digit by digit and the paper's problems have steps of two
digits: step 1, step 2 and the answer all from 1 to 9, all different, none of them an operand; four different
operands from 2 to 9. Two forms, 32 of each, drawn with a fixed seed:
    plain    ((a o b) o c) o d     the text gives the steps in order
    turned   d o (c o (a o b))     step 1 stands last in the text, but still comes first when calculating
One normal run each, read at the last prompt token (the space). A problem counts if the answer is right.

Wording: after the bare sum Qwen may write the sum again instead of the answer (seen in the first quick check).
So 8 other problems, 4 of each form, are tried first, answers only, no lens reading. We take the first of
    a   the bare sum, as in the paper
    b   chat form: "Calculate ... Answer with only the number." and the reply opened by "Answer: "
    c   the bare sum after the solved line "((0 + 0) - 0) + 0 = 0" (zeros, so no digit from 1 to 9 is planted)
with at least 6 of 8 right and 3 of 4 in each form. If none passes: CANNOT BE JUDGED, no further wordings.
In b the lens is also read at the last token of the sum and at the full stop after it, described only.

    E(value, layer) = mean log2 lens rank of that digit in counted problems where it is neither a value nor an
                      operand, minus its log2 rank here. So "some digits always rank high" drops out.
    T(value) = first layer from 10 to 38 where E reaches half of its own largest value there. No T if E is never
               above 0; such problems leave the order test and are counted.

RULE, fixed before any run (private_notes/session_log.md, "Finding 16")
  PRESENT   mean E over layers 20 to 38 above 0, p < 0.01, for step 1 and for step 2
  ORDER     T(step 1) below T(step 2) in at least two thirds of the problems without a tie, p < 0.01 (sign flips
            of the differences), and the mean difference has the same sign in both forms
  PARTLY    PRESENT and ORDER. FAILED otherwise. CANNOT BE JUDGED under 24 counted problems or 10 in one form,
            also if so few have a T for both steps
  Left out: problems with a step whose digit has fewer than 5 other problems to give its usual rank.
  If only the plain form shows the order: FAILED, the order follows the text, not the calculation.

The paper's 55 problems are run too (--released) and only described. Every problem is saved at once; run
again to continue. --smoke: two problems outside the 64.
"""

import argparse
import itertools
import json
import sys

import numpy as np

import play
import report_tests
from experiment_tools import NUMBERS, sign_flip_p, token_ranks
from gguf_session import GGUFSession
from report_tests import Trials, chat, one_token

LAYERS, SEARCH, PRESENT_LAYERS = tuple(range(40)), (10, 38), (20, 38)
FORMS, PER_FORM, SEED, DIGITS = ("plain", "turned"), 32, 16, tuple(range(1, 10))
FEWEST, FEWEST_PER_FORM, FEWEST_OTHERS = 24, 10, 5
SIGNS = {"+": lambda x, y: x + y, "-": lambda x, y: x - y, "*": lambda x, y: x * y}
WORD_OF = {int(digit): word for word, digit in NUMBERS.items()}


# ---- The problems ----

def all_problems(form):
    """Every problem of this form that fits the conditions."""
    found = []
    for a, b, c, d in itertools.permutations(range(2, 10), 4):
        for s1, s2, s3 in itertools.product(SIGNS, repeat=3):
            one = SIGNS[s1](a, b)
            if form == "plain":
                two = SIGNS[s2](one, c)
                three, text = SIGNS[s3](two, d), f"(({a} {s1} {b}) {s2} {c}) {s3} {d} = "
            else:
                two = SIGNS[s2](c, one)
                three, text = SIGNS[s3](d, two), f"{d} {s3} ({c} {s2} ({a} {s1} {b})) = "
            values = (one, two, three)
            if len({*values, a, b, c, d}) == 7 and all(1 <= v <= 9 for v in values):
                found.append({"id": text, "form": form, "prompt": text, "values": values, "operands": (a, b, c, d)})
    return found


def draw():
    """32 of each form: each triple of values once per form, digits as step 1 about as often as step 2."""
    rng, chosen = np.random.default_rng(SEED), []
    for form in FORMS:
        pool = all_problems(form)
        pool = [pool[i] for i in rng.permutation(len(pool))]
        balance, triples, picked = np.zeros(10), set(), []
        while len(picked) < PER_FORM:
            left = [p for p in pool if p["values"] not in triples]
            def unevenness(p):
                after = balance.copy()
                after[p["values"][0]] += 1
                after[p["values"][1]] -= 1
                return (after ** 2).sum()
            best = min(left, key=unevenness)           # the first of equals, so the shuffled order decides
            balance[best["values"][0]] += 1
            balance[best["values"][1]] -= 1
            triples.add(best["values"])
            picked.append(best)
        chosen += picked
    return chosen


def smoke_problems():
    used = {p["id"] for p in draw()}
    return [next(p for p in all_problems(form) if p["id"] not in used) for form in FORMS]


def choice_problems():
    """4 of each form to choose the wording with, outside the 64 and the quick check."""
    used, rng, out = {p["id"] for p in draw() + smoke_problems()}, np.random.default_rng(SEED + 1), []
    for form in FORMS:
        left = [p for p in all_problems(form) if p["id"] not in used]
        out += [left[i] for i in rng.permutation(len(left))[:4]]
    return out


WORDINGS = {"a": lambda text: text,
            "b": lambda text: chat([("user", f"Calculate {text.removesuffix(' = ')}. Answer with only the number.")], "Answer: "),
            "c": lambda text: "((0 + 0) - 0) + 0 = 0\n" + text}


def choose_wording(session, trials):
    """Try the wordings in order, answers only, and stop at the first that passes."""
    for name, wording in WORDINGS.items():
        for problem in choice_problems():
            key = f"{name} {problem['id']}"
            if key not in trials.done:
                run = session.run(wording(problem["prompt"]), 6)
                first = session.piece(int(np.argmax(run.first_logits))).strip()
                trials.add({"id": key, "wording": name, "form": problem["form"], "values": problem["values"],
                            "text": run.text, "right": first == str(problem["values"][2])})
        if passes(trials.rows, name):
            break


def passes(rows, name):
    right = [sum(r["right"] for r in rows if r["wording"] == name and r["form"] == form) for form in FORMS]
    return sum(right) >= 6 and min(right) >= 3


def chosen_wording(rows):
    return next((name for name in WORDINGS if passes(rows, name)), None)


def report_choice(rows):
    for r in rows:
        print(f"{r['id']:<28} answer {r['values'][2]}, writes {r['text']!r}{'' if r['right'] else '   wrong'}")
    found = chosen_wording(rows)
    print(f"wording {found} is used" if found else "CANNOT BE JUDGED: no wording is answered well enough")
    return found


def released():
    file = report_tests.ROOT / "jacobian-lens" / "data" / "evaluations" / "lens-eval-order-ops.json"
    items = json.loads(file.read_text(encoding="utf-8"))["items"]
    return [{"id": i["name"], "prompt": i["prompt"], "target": i["target"],
             "step": next((x for x in i["intermediates"] if x.lstrip("-").isdigit()), None)} for i in items]


# ---- Running ----

def digit_forms(session):
    """{digit: all its one token spellings: 7, seven, Seven, with and without a space}"""
    forms = {}
    for n in DIGITS:
        spelled = [str(n)] + [space + w for w in (WORD_OF[n], WORD_OF[n].capitalize()) for space in ("", " ")]
        forms[n] = [t for t in (one_token(session, f) for f in spelled) if t is not None]
    return forms


def digit_ranks(lens, run, position, forms):
    """Best lens rank of every digit at one prompt token: [digits, layers]"""
    rows = np.stack([lens.J(l) @ run.residuals[l][position] for l in LAYERS])
    tokens = [t for n in DIGITS for t in forms[n]]
    ranks, start, best = token_ranks(lens, rows, tokens), 0, []
    for n in DIGITS:
        best.append(ranks[:, start:start + len(forms[n])].min(1).tolist())
        start += len(forms[n])
    return best


def token_at(pieces, place):
    """Which token holds the character at this place of the text?"""
    ends = np.cumsum([len(p) for p in pieces])
    return int(np.searchsorted(ends, place, side="right"))


def read_problem(session, lens, problem, forms, wording="a"):
    prompt = WORDINGS[wording](problem["prompt"])
    run = session.run(prompt, 2 if "values" in problem else 4)
    best, elsewhere = digit_ranks(lens, run, -1, forms), {}
    if wording == "b":
        end = prompt.index(". Answer with only")
        pieces = [session.piece(t) for t in run.prompt_tokens]
        assert "".join(pieces) == prompt, "the tokens do not add up to the prompt"
        elsewhere = {name: digit_ranks(lens, run, token_at(pieces, place), forms)
                     for name, place in (("end of the sum", end - 1), ("full stop", end))}
    first = session.piece(int(np.argmax(run.first_logits))).strip()
    right = first == str(problem["values"][2]) if "values" in problem else run.text.strip().split(" ")[0].rstrip(".,") == problem["target"]
    return {**problem, "text": run.text, "right": right, "ranks": best, "ranks elsewhere": elsewhere, "wording": wording,
            "tokens": [session.piece(t) for t in run.prompt_tokens]}


def run_all(session, lens, problems, trials, wording="a"):
    forms = digit_forms(session)
    for number, problem in enumerate(problems, 1):
        if problem["id"] not in trials.done:
            trials.add(read_problem(session, lens, problem, forms, wording))
            print(f"{number} of {len(problems)} done")


# ---- Summary ----

def others(rows):
    """{digit: number of problems in which it is neither a value nor an operand}"""
    return {n: sum(n not in {*r["values"], *r["operands"]} for r in rows) for n in DIGITS}


def comparable(rows):
    """Which problems have enough others to say how high both step digits usually rank?"""
    enough = {n for n, count in others(rows).items() if count >= FEWEST_OTHERS}
    return np.array([set(r["values"][:2]) <= enough for r in rows], bool)


def evidence(rows):
    """E for the three values of every counted problem: [problems, values, layers], nan without other problems"""
    logs = np.log2(np.array([r["ranks"] for r in rows], float))              # [problems, digits, layers]
    taken = [{*r["values"], *r["operands"]} for r in rows]
    usual = {n: logs[[n not in t for t in taken], n - 1].mean(0) for n in DIGITS if any(n not in t for t in taken)}
    nothing = np.full(len(LAYERS), np.nan)
    return np.array([[usual.get(v, nothing) - log[v - 1] for v in r["values"]] for r, log in zip(rows, logs)])


def arrival(E):
    """T: first layer where E reaches half of its largest value (nan if it is never above 0)."""
    part = E[..., SEARCH[0]:SEARCH[1] + 1]
    top = part.max(-1, keepdims=True)
    return np.where(top[..., 0] > 0, SEARCH[0] + (part >= top / 2).argmax(-1), np.nan)


def order(T, first, second):
    """(share with first before second among problems without a tie, mean difference, p, used)"""
    d = (T[:, second] - T[:, first])[~np.isnan(T[:, [first, second]]).any(1)]
    apart = d[d != 0]
    return float((apart > 0).mean()) if len(apart) else 0.5, float(d.mean()) if len(d) else 0.0, sign_flip_p(d), len(d)


def in_order(result):
    share, difference, p, _ = result
    return share >= 2 / 3 and difference > 0 and p < 0.01


def verdict(rows, E, T):
    form = np.array([r["form"] for r in rows])
    timed = ~np.isnan(T[:, :2]).any(1)
    few = lambda chosen: chosen.sum() < FEWEST or min((chosen & (form == f)).sum() for f in FORMS) < FEWEST_PER_FORM
    if few(np.ones(len(rows), bool)):
        return "CANNOT BE JUDGED: too few right answers"
    level = E[:, :2, PRESENT_LAYERS[0]:PRESENT_LAYERS[1] + 1].mean(-1)
    absent = [f"step {i + 1}" for i in range(2) if not (level[:, i].mean() > 0 and sign_flip_p(level[:, i]) < 0.01)]
    if absent:
        return "FAILED: not present: " + ", ".join(absent)
    if few(timed):
        return "CANNOT BE JUDGED: both steps have an arrival layer in too few problems"
    by_form = [order(T[form == f], 0, 1) for f in FORMS]
    if in_order(order(T, 0, 1)) and min(by_form[0][1], by_form[1][1]) > 0:
        return "PARTLY: the steps enter the lens in the order of the calculation (read only)"
    if in_order(by_form[0]) and not in_order(by_form[1]):
        return "FAILED: the order follows the text, not the calculation"
    return "FAILED: no order shown"


def summary(rows, total):
    if len(rows) < total:
        print(f"{len(rows)} of {total} problems done; nothing is shown before the run is complete")
        return
    counted = [r for r in rows if r["right"]]
    print("right answers: " + ", ".join(f"{f} {sum(r['form'] == f for r in counted)} of {sum(r['form'] == f for r in rows)}" for f in FORMS))
    print("problems that give each digit its usual rank: " + ", ".join(f"{n}: {c}" for n, c in others(counted).items()))
    keep = comparable(counted)
    print(f"left out, a step digit with fewer than {FEWEST_OTHERS} of these: {int((~keep).sum())}")
    if keep.sum() < 2:
        print("RULE: CANNOT BE JUDGED: too few right answers")
        return
    E = evidence(counted)[keep]
    counted = [r for r, k in zip(counted, keep) if k]
    T, form = arrival(E), np.array([r["form"] for r in counted])
    print("\nmean E (log2 ranks better than usual)\nlayer      " + "".join(f"{l:>6}" for l in range(10, 40, 3)))
    for i, name in enumerate(("step 1", "step 2", "answer")):
        print(f"{name:<11}" + "".join(f"{np.nanmean(E[:, i, l]):>+6.1f}" for l in range(10, 40, 3))
              + f"   middle T {np.nanmedian(T[:, i]):.0f}")
    no_one = np.array([1 not in r["values"][:2] for r in counted])
    for label, chosen in (("all", np.ones(len(form), bool)), *((f, form == f) for f in FORMS), ("no 1s", no_one)):
        if chosen.any():
            for name, pair in (("step 1 before step 2", (0, 1)), ("step 2 before answer (expected)", (1, 2))):
                share, difference, p, used = order(T[chosen], *pair)
                print(f"{label:<7} {name:<32} {share:>4.0%} without ties, {difference:+.1f} layers, p {p:.4f}, {used} problems")
    for name in counted[0].get("ranks elsewhere", {}):          # described only
        moved = [{**r, "ranks": r["ranks elsewhere"][name]} for r in rows if r["right"]]
        E_there = evidence(moved)[keep]
        shares = [order(arrival(E_there), *pair)[:3] for pair in ((0, 1), (1, 2))]
        level = E_there[:, :, PRESENT_LAYERS[0]:PRESENT_LAYERS[1] + 1].mean((0, 2))
        print(f"read at the {name} (no verdict): mean E steps and answer " + ", ".join(f"{x:+.1f}" for x in level)
              + "; step 1 before step 2 {:.0%}, {:+.1f} layers, p {:.4f}".format(*shares[0]))
    print("RULE: " + verdict(counted, E, T))


def released_summary(rows, total):
    """Described only: where does the step's digit (one digit steps) reach the lens top 10, and the answer's?"""
    if len(rows) < total:
        print(f"{len(rows)} of {total} released problems done")
        return
    used = [r for r in rows if r["right"] and all(x and x.isdigit() and 1 <= int(x) <= 9 for x in (r["step"], r["target"]))
            and r["step"] != r["target"] and r["step"] not in r["prompt"]]
    first = lambda r, x: next((l for l, rank in enumerate(r["ranks"][int(x) - 1]) if rank <= 10), None)
    pairs = [(first(r, r["step"]), first(r, r["target"])) for r in used]
    both = [p for p in pairs if None not in p]
    print(f"\nreleased problems: {len(rows)}, usable (one digit step and answer, step not in the text): {len(used)}; "
          f"both in the lens top 10 in {len(both)}, step first in {sum(a < b for a, b in both)}, later in {sum(a > b for a, b in both)}")


def smoke_report(rows):
    good = True
    for r in rows:
        print(f"{r['id']!r}: tokens {r['tokens']}, says {r['text']!r}")
        checks = {"last token is the space": r["tokens"][-1] == " ", "right": r["right"],
                  "ranks finite": bool(np.isfinite(np.log2(np.array(r["ranks"], float))).all()),
                  "one token per digit": all(t.strip() == "" or len(t.strip()) == 1 or not any(c.isdigit() for c in t) for t in r["tokens"])}
        print("  " + ", ".join(f"{name} {'ok' if ok else 'NO'}" for name, ok in checks.items()))
        good &= all(ok for name, ok in checks.items() if name != "right")
    return good


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--choose", action="store_true", help="choose the wording, answers only")
    parser.add_argument("--smoke", action="store_true", help="two problems that do not count, with checks")
    parser.add_argument("--released", action="store_true", help="the paper's 55 problems, described only")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    kind = "_smoke" if args.smoke else "_released" if args.released else ""
    problems = smoke_problems() if args.smoke else released() if args.released else draw()
    choice, preset = Trials("arithmetic_order_qwen4_choice"), play.MODELS["qwen4"]
    session = None if args.summary else GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
    if args.choose:
        if session:
            choose_wording(session, choice)
        sys.exit(0 if report_choice(choice.rows) else 1)
    wording = chosen_wording(choice.rows)
    if wording is None:
        sys.exit("no wording chosen: run --choose first")
    trials = Trials(f"arithmetic_order_qwen4_{wording}{kind}")
    if session:
        run_all(session, play.Lens(preset["pack"]), problems, trials, wording)
    if args.smoke:
        sys.exit(0 if smoke_report(trials.rows) else 1)
    (released_summary if args.released else summary)(trials.rows, len(problems))


if __name__ == "__main__":
    main()
