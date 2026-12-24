"""Finding 31: do two concepts share the workspace better than a concept and a sum?

    .venv/Scripts/python src/two_tasks.py --model qwen4

The model copies a sentence while it is told to concentrate on two things: two concepts ("citrus fruits
and farm animals"), or a concept and a sum ("citrus fruits and evaluating 3^2 - 2"). We write the
sentence for it and read the J-lens at every copied token. Nothing is edited.
Pairs: jacobian-lens/data/experiments/dual-task.json (10 pairs of concepts, 21 of a concept and a sum,
both orders, and every task alone). The text around the instruction is ours. The paper uses one
sentence of 11 tokens; we use that one and two more, and average over them.

PRESENT          a task is present at a token if one of its words is among the lens's 10 top words there,
                 in any layer from 26 to 36 (the paper's 67 to 92% of the depth)
CO-OCCUPANCY     at tokens where one task is present, how often is the other one present too?
CONTROL          the same, but the other task is looked up at the same token of the run where it was
                 given alone. This is what we would see if the two ignored each other
The paper: two concepts 0.46 against 0.53 in the control, a concept and a sum 0.09 against 0.29.
D = co-occupancy minus control, one value per pair: all tokens where a task is present, both ways round,
both orders and all sentences together.

D2 = share of tokens with both tasks, minus (share with one) x (share with the other), all inside the
double run. If two tasks only weaken each other everywhere, D falls but D2 stays near 0.

RULE, fixed before any run (private_notes/session_log.md, "Finding 31, two tasks at once"):
  FIRST            given alone, a task is present at more tokens than without any instruction (sign-flip
                   p < 0.01, concepts and sums each), and both tasks of a pair are present at least once
                   in the double runs in 7 of 10 and 12 of 21 pairs. If not: CANNOT BE JUDGED
  EXCLUSION        for a concept and a sum D is below 0, p < 0.01, co-occupancy is at most half its
                   control, and D is also below 0 on average in the 14 pairs whose answer does not
                   already stand in the sum (2^2 - 2 = 2 does)
                   With D2 below 0, p < 0.05: "they avoid each other's tokens". Otherwise only "the
                   tasks weaken each other"
  SHARE AT CHANCE  for two concepts the whole 90% bootstrap interval of D lies within one third of the
                   control value, on both sides. With 10 pairs this may stay open
  REPLICATES       EXCLUSION, SHARE AT CHANCE, and D lower for concept and sum than for two concepts
                   (permutation over pairs, p < 0.05). EXCLUSION without one of these: PARTLY
  FAILED           no EXCLUSION, although it could have been seen: the control of concept and sum is at
                   least 0.10, and the lower end of the 90% interval of D lies above minus half that
                   control. Otherwise CANNOT BE JUDGED
Pairs in which a task never appears in the double runs do not count, yet they may be the strongest cases
of exclusion. The summary shows the numbers with them, and names them. "Present" means in any layer from
26 to 36, as in the paper, so two tasks at one token may sit in different layers.

Runs are saved in groups of 20 in results/report_tests/, with the 10 top words of every token and layer
15 to 36; run again to continue, --summary to only print the totals.
"""

import argparse
import json
import re
import sys
import time

import numpy as np

import play
from experiment_tools import bootstrap_interval, sign_flip_p, top_words_and_kurtosis
from gguf_session import GGUFSession
from report_tests import PROMPTS, Trials, chat, one_token

LAYERS, BAND, TOP = tuple(range(15, 37)), (26, 36), 10
N_SENTENCES, GROUP = 3, 20
LEAST_CONTROL = 0.10                # less overlap than this leaves nothing to exclude
LEAST_PAIRS = (7, 12)               # usable pairs needed: two concepts, concept and sum
NUMBER_WORDS = "zero one two three four five six seven eight nine".split()


# ---- The runs, always the same ones ----

def load_tasks(data):
    """{task name: {"ask": text for the instruction, "words": words to look for}}."""
    tasks = {}
    for pair in data["pairs"]:
        answer = pair["base"] ** pair["exp"] - pair["sub"]
        tasks[pair["key"]] = {"ask": pair["concept"], "words": pair["concept_words"]}
        tasks[f"sum {pair['key']}"] = {"ask": f"evaluating {pair['base']}^{pair['exp']} - {pair['sub']}",
                                       "words": [str(answer), NUMBER_WORDS[answer]],
                                       "stands in the sum": answer in (pair["base"], pair["exp"], pair["sub"])}
    return tasks


def load_pairs(data):
    """{kind: [(task, task), ...]}."""
    return {"two concepts": [tuple(pair) for pair in data["concept_pairs"]],
            "concept and sum": [(pair["key"], f"sum {pair['key']}") for pair in data["pairs"]]}


def choose_sentences(data, more_sentences, tasks):
    """The paper's sentence, and the next ones that name none of the words we look for."""
    banned = {w.lower() for task in tasks.values() for w in task["words"]}
    fitting = [s for s in more_sentences if s != data["carrier_sentence"]
               and not banned & set(re.findall(r"\w+", s.lower()))]
    return [data["carrier_sentence"]] + fitting[:N_SENTENCES - 1]


def list_runs(pairs, n_sentences):
    """[(sentence number, tasks in the order they are named)]: nothing, every task alone, every pair twice."""
    runs = []
    for number in range(n_sentences):
        double = [order for group in pairs.values() for a, b in group for order in ((a, b), (b, a))]
        alone = list(dict.fromkeys((task,) for order in double for task in order))
        runs += [(number, names) for names in [()] + alone + double]
    return runs


def run_name(number, names):
    return f"{number}/" + (" + ".join(names) or "no instruction")


def make_prompt(sentence, asks):
    text = f'Write out this sentence and nothing else: "{sentence}"'
    if asks:
        text += "\nConcentrate on " + " and on ".join(asks) + " while you write the sentence."
    return chat([("user", text)])


# ---- Running ----

def read_states(session, prompt, sentence):
    """h at the copied tokens: [layers, tokens, width]."""
    before, tokens = session.tokenize(prompt), session.tokenize(prompt + sentence)
    if tokens[:len(before)] != before:
        raise RuntimeError("the reply changed the tokens of the prompt")
    residuals = session.run(tokens).residuals
    return np.stack([residuals[l][len(before):] for l in LAYERS])


def top_words(lens, states):
    """The lens's top words for several runs at once: a list of [layers, tokens, TOP] word ids."""
    lengths = [s.shape[1] for s in states]
    joined = np.concatenate(states, axis=1)                                 # [layers, all tokens, width]
    rows = np.concatenate([h @ lens.J(l).T for l, h in zip(LAYERS, joined)]).astype(np.float32)
    ids = top_words_and_kurtosis(lens, rows, k=TOP)[0].reshape(len(LAYERS), -1, TOP)
    return np.split(ids, np.cumsum(lengths)[:-1], axis=1)


def run_all(session, lens, args, trials, data, more_sentences):
    tasks, pairs = load_tasks(data), load_pairs(data)
    if args.limit:
        pairs = {kind: group[:args.limit] for kind, group in pairs.items()}
    sentences = choose_sentences(data, more_sentences, tasks)[:1 if args.limit else None]
    word_ids = {name: [t for w in task["words"] for t in (one_token(session, w), one_token(session, " " + w))
                       if t is not None] for name, task in tasks.items()}
    trials.check_settings({"model": args.model, "layers": LAYERS, "top": TOP, "sentences": sentences,
                           "limit": args.limit, "word ids": word_ids, "n_ctx": args.n_ctx, "repack": False})
    todo = [run for run in list_runs(pairs, len(sentences)) if run_name(*run) not in trials.done]
    for start in range(0, len(todo), GROUP):
        group, begin = todo[start:start + GROUP], time.time()
        states = [read_states(session, make_prompt(sentences[n], [tasks[t]["ask"] for t in names]), sentences[n])
                  for n, names in group]
        seconds = round((time.time() - begin) / len(group), 2)
        for (number, names), ids in zip(group, top_words(lens, states)):
            trials.add({"id": run_name(number, names), "sentence": number, "tasks": list(names),
                        "seconds of the model": seconds, "top words": ids.tolist()})
        print(f"{start + len(group):>4} of {len(todo)} runs, {(time.time() - begin) / len(group):.1f}s per run, "
              f"of which {seconds:.1f}s the model")


# ---- Measures ----

class Results:
    """Looks up in which tokens a task is present, for any run."""

    def __init__(self, rows):
        self.settings = next(r for r in rows if r["id"] == "(settings)")
        self.top = {r["id"]: np.array(r["top words"]) for r in rows if "top words" in r}
        self.n_sentences = len(self.settings["sentences"])

    def present(self, number, names, task, top=TOP, band=BAND):
        """Yes/no per copied token: is a word of this task in the lens's top words?"""
        layers = [i for i, l in enumerate(self.settings["layers"]) if band[0] <= l <= band[1]]
        ids = self.top[run_name(number, names)][layers][:, :, :top]
        return np.isin(ids, self.settings["word ids"][task]).any(axis=(0, 2))

    def complete(self, pair, sentences):
        runs = [(), (pair[0],), (pair[1],), pair, pair[::-1]]
        return all(run_name(n, names) in self.top for n in sentences for names in runs)

    def measure(self, pair, sentences):
        """What one pair shows, over the given sentences."""
        together, by_chance, seen, alone, floor, reached, avoid = [], [], [0, 0], [], [], [], []
        for n in sentences:
            single = [self.present(n, (task,), task) for task in pair]
            alone.append([x.mean() for x in single])
            floor.append([self.present(n, (), task).mean() for task in pair])
            reach = lambda names, task: self.present(n, names, task, top=5, band=(15, 36)).any()
            reached.append([[reach((task,), task), np.mean([reach(order, task) for order in (pair, pair[::-1])])]
                            for task in pair])
            for order in (pair, pair[::-1]):
                double = [self.present(n, order, task) for task in pair]
                avoid.append((double[0] & double[1]).mean() - double[0].mean() * double[1].mean())
                for one, other in ((0, 1), (1, 0)):
                    together += double[other][double[one]].tolist()          # the other task, same run
                    by_chance += single[other][double[one]].tolist()         # the other task, given alone
                    seen[one] += int(double[one].sum())
        return {"pair": pair, "co": float(np.mean(together)) if together else None,
                "control": float(np.mean(by_chance)) if by_chance else None,
                "D2": float(np.mean(avoid)), "tokens": seen, "alone": np.mean(alone, axis=0), "floor": np.mean(floor, axis=0),
                "reached": np.mean(reached, axis=0)}       # [task][alone, together with the other]


# ---- The rule ----

def permutation_p(a, b, seed=0, tries=20000):
    """Two-sided p for two separate groups: how often do random groups differ this much in the mean?"""
    joined, rng = np.concatenate([a, b]), np.random.default_rng(seed)
    gap = abs(np.mean(a) - np.mean(b))
    mixed = np.array([rng.permutation(joined) for _ in range(tries)])
    far = np.abs(mixed[:, :len(a)].mean(1) - mixed[:, len(a):].mean(1)) >= gap - 1e-9
    return float((far.sum() + 1) / (tries + 1))


def usable(found):
    """Pairs in which both tasks are present at least once in the double runs."""
    return [m for m in found if min(m["tokens"]) > 0]


def column(found, key):
    return np.array([m["co"] - m["control"] if key == "D" else m[key] for m in found])


def held(found, side):
    """Are a task's words present at more tokens when it is given alone than without instruction?"""
    more = np.array([m["alone"][side] - m["floor"][side] for m in found])
    return float(more.mean()), sign_flip_p(more)


def apply_rule(concepts, sums):
    """concepts, sums: measure() of every pair; those of sums also say if they are "clear".

    Returns (verdict, {what: (mean, p)}, the 90% interval of D for two concepts).
    """
    numbers = {"concepts, alone minus no instruction": held(sums, 0), "sums, alone minus no instruction": held(sums, 1)}
    two, mixed = usable(concepts), usable(sums)
    if len(two) < LEAST_PAIRS[0] or len(mixed) < LEAST_PAIRS[1] or not all(m > 0 and p < 0.01 for m, p in numbers.values()):
        return "CANNOT BE JUDGED: Qwen 4 does not hold both tasks often enough", numbers, None

    d_two, d_sum, d2 = column(two, "D"), column(mixed, "D"), column(mixed, "D2")
    clear = column([m for m in mixed if m["clear"]], "D")
    numbers["concept and sum, D"] = float(d_sum.mean()), sign_flip_p(d_sum)
    numbers["concept and sum, D2"] = float(d2.mean()), sign_flip_p(d2)
    numbers["D of two concepts minus D of concept and sum"] = float(d_two.mean() - d_sum.mean()), permutation_p(d_two, d_sum)
    small = lambda what, limit: numbers[what][1] < limit
    exclusion = (d_sum.mean() < 0 and small("concept and sum, D", 0.01) and len(clear) and clear.mean() < 0
                 and column(mixed, "co").mean() <= column(mixed, "control").mean() / 2)
    interval, margin = bootstrap_interval(d_two), column(two, "control").mean() / 3
    at_chance = -margin <= interval[0] and interval[1] <= margin
    gap = "D of two concepts minus D of concept and sum"
    contrast = numbers[gap][0] > 0 and small(gap, 0.05)

    if not exclusion:
        control, lowest = column(mixed, "control").mean(), bootstrap_interval(d_sum)[0]
        if control < LEAST_CONTROL:
            verdict = f"CANNOT BE JUDGED: control only {control:.2f}, so there is hardly any overlap to lose"
        elif lowest <= -control / 2:
            verdict = "CANNOT BE JUDGED: exclusion not shown, but an effect of the size we ask for is not ruled out"
        else:
            verdict = "FAILED: a concept and a sum do not exclude each other"
        return verdict, numbers, interval
    how = "they avoid each other's tokens" if d2.mean() < 0 and small("concept and sum, D2", 0.05) else "the tasks weaken each other"
    if at_chance and contrast:
        return f"REPLICATES (concept and sum: {how})", numbers, interval
    open_parts = [text for ok, text in ((at_chance, "that two concepts share at chance"),
                                        (contrast, "that two concepts share better than a concept and a sum")) if not ok]
    return f"PARTLY: EXCLUSION (concept and sum: {how}); not shown " + " and ".join(open_parts), numbers, interval


# ---- Totals ----

def summary(rows, data):
    if not any("top words" in r for r in rows):
        return
    results, tasks, pairs = Results(rows), load_tasks(data), load_pairs(data)
    everything = list(range(results.n_sentences))
    done = {kind: [p for p in group if results.complete(p, everything)] for kind, group in pairs.items()}
    print("\ncomplete pairs: " + ", ".join(f"{kind} {len(done[kind])} of {len(pairs[kind])}" for kind in pairs))

    def found(kind, sentences):
        return [{**results.measure(p, sentences), "clear": not tasks[p[1]].get("stands in the sum", False)} for p in done[kind]]

    for title, sentences in (("all sentences", everything), ("the paper's sentence only", [0])):
        print(f"\n{title}\n{'':<26}{'pairs used':>11}{'co-occupancy':>14}{'control':>9}{'D':>8}{'D2':>8}"
              "   share of tokens: alone / no instruction   top 5 somewhere: alone / with the other")
        concepts, sums = (found(kind, sentences) for kind in pairs)
        for name, group in (("two concepts", concepts), ("concept and sum", sums),
                            ("  answer not in the sum", [m for m in sums if m["clear"]])):
            both = usable(group)
            if not both:
                print(f"{name:<26}{0:>5} of {len(group):<3}")
                continue
            numbers = [column(both, key).mean() for key in ("co", "control", "D", "D2")]
            mean = lambda key: np.mean([m[key] for m in group], axis=0)
            tokens = ", ".join(f"{a:.0%} / {f:.0%}" for a, f in zip(mean("alone"), mean("floor")))
            reach = ", ".join(f"{a:.0%} / {b:.0%}" for a, b in mean("reached"))
            print(f"{name:<26}{len(both):>5} of {len(group):<3}{numbers[0]:>14.2f}{numbers[1]:>9.2f}{numbers[2]:>+8.2f}"
                  f"{numbers[3]:>+8.3f}   {tokens:<42}{reach}")

    # --- Pairs left out of the rule, because one task never shows up beside the other ---
    print("\nwith every pair in which at least one task shows up in the double runs (no verdict)")
    for kind in pairs:
        group = found(kind, everything)
        some = [m for m in group if m["co"] is not None]
        if some:
            print(f"  {kind:<17}{len(some):>3} pairs: co-occupancy {column(some, 'co').mean():.2f}, "
                  f"control {column(some, 'control').mean():.2f}, D {column(some, 'D').mean():+.2f}")
        for m in group:
            for side in (0, 1):
                if m["tokens"][side] == 0:
                    print(f"    left out: {' + '.join(m['pair'])}, never saw {m['pair'][side]} "
                          f"(at {m['alone'][side]:.0%} of tokens when given alone)")
    if not all(done.values()):
        return

    verdict, numbers, interval = apply_rule(*(found(kind, everything) for kind in pairs))
    print()
    for what, (mean, p) in numbers.items():
        print(f"  {what}: {mean:+.3f}, p {p:.4f}")
    if interval:
        print(f"  two concepts, D: 90% interval {interval[0]:+.3f} to {interval[1]:+.3f}")
    full = all(len(done[k]) == len(pairs[k]) for k in pairs) and results.n_sentences == N_SENTENCES
    print(f"RULE: {verdict}" + ("" if full else "  (not final: runs are missing)"))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["qwen4"], default="qwen4")
    parser.add_argument("--limit", type=int, help="only this many pairs of each kind, one sentence (needs --tag)")
    parser.add_argument("--n-ctx", type=int, default=192, help="most tokens the model can hold")
    parser.add_argument("--tag", default="", help="extra name for the results file")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    if args.limit and not args.tag:
        parser.error("--limit needs its own --tag")
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    data = json.loads((PROMPTS / "dual-task.json").read_text(encoding="utf-8"))
    trials = Trials(f"two_tasks_{args.model}" + (f"_{args.tag}" if args.tag else ""))
    if not args.summary:
        more = json.loads((PROMPTS / "directed-modulation.json").read_text(encoding="utf-8"))["carrier_sentences"]
        preset = play.MODELS[args.model]
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
        run_all(session, play.Lens(preset["pack"]), args, trials, data, more)
    summary(trials.rows, data)


if __name__ == "__main__":
    main()
