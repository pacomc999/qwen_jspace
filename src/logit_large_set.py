"""Finding 48 again, on our large question set: do J directions swap better than logit lens directions?

    .venv/Scripts/python src/logit_large_set.py --model qwen4

j_against_logit.py asked this with 21 questions and could only have found a very large lead. Here we use
122 of the 258 counted questions of two_step_swaps.py: at most 6 per kind, drawn with a fixed seed. Every
question has two swaps, each with its own answer, and
    D = [log p(answer 1) - log p(answer 2) after swap 1  -  the same after swap 2] / 2
tells how far the swaps drive the two answers apart. Layers 15 to 36, double strength, prompt only, never
the first token.

New runs per question, 5:
    normal                                nothing edited
    logit 1, logit 2                      the two swaps along logit lens directions
    logit 1 / 2, equal length             their recorded change, scaled in every layer to the length of J's
The two J swaps are NOT run again: their log p and length per layer stand in the results of
two_step_swaps.py. That is only fair if today's model gives the same numbers, so the settings must be
the same and the normal run must match the saved one within 0.01, or the script stops. The quick try
also runs both J swaps again and compares them with the saved ones.
The logit directions are those of j_against_logit.py, from its saved states.

RULE, fixed before any run (private_notes/session_log.md, "Finding 48 on the large set"). The number is D(J)
minus D(logit). Tests flip signs for all questions of a hidden word together, 90% intervals draw hidden words.
  J MORE CAUSAL IN SWAPS   above 0 as they are AND at equal length, p < 0.01 each
  LOGIT MORE CAUSAL        the same the other way round
  PARTLY                   only one of the two comparisons
  DEPENDS ON LENGTH        opposite winners
  NO DIFFERENCE SHOWN      neither. "About equal" only if the whole 90% interval at equal length lies
                           between -0.8 and +0.8
Added for a winner at equal length (not under DEPENDS ON LENGTH):
  "not only a push on the answer"  if the lead also holds, p < 0.01, in the LOW questions: overlap of the words
                           with the answers under 0.2 in size for the J directions AND for the logit
                           directions, worked out before any run. With fewer than 40 LOW questions a
                           failure cannot be judged
  "carried by a few kinds"         if it leads on average in fewer than 3 of 4 kinds with 5 or more questions
Beside it, without a verdict: how often a swap gives the whole new answer.

Nobody looks at the results before the end: the run prints no numbers, and neither does --summary until
all questions are done. --limit N is a quick try on N questions that do NOT count; give it a --tag.
Every question is saved at once in results/report_tests/; run again to continue.
"""

import argparse
import random
import sys
import time

import numpy as np

import play
from english_words import grouped_p
from experiment_tools import answer_starts, change_sizes, only_from, recorded, replay
from gguf_session import GGUFSession
from j_against_logit import collect_states
from report_tests import Trials, one_token
from trim_control import ExactDirections, LogitTable
from two_step_normal import LOW, load_items
from two_step_swaps import BAND, NEW_WORDS, SCALE, SIDES, SWAPS, d_measure, grouped_interval, measured

MOST_PER_KIND, SEED = 6, 0
CLOSE, SMALL = 0.01, 0.8                # same run as before; "about equal"
FEWEST_LOW, FEWEST_IN_KIND = 40, 5
LOGIT, EQUAL = ("logit 1", "logit 2"), ("logit 1, equal length", "logit 2, equal length")
SAME_SETTINGS = ("model", "band", "scale", "new words", "n_ctx", "repack")


# ---- The questions ----

def choose(j_rows, is_try):
    """Rows of two_step_swaps.py: at most 6 per kind, drawn with a fixed seed. For a quick try: the others."""
    pick, kept, by_kind = random.Random(SEED), set(), {}
    for row in j_rows:
        by_kind.setdefault(row["kind"], []).append(row["id"])
    for names in by_kind.values():
        kept |= set(pick.sample(names, min(MOST_PER_KIND, len(names))))
    return [r for r in j_rows if (r["id"] in kept) != is_try]


def many_logit_directions(lens, states, tokens):
    """The same as experiment_tools.logit_directions, but much faster for a thousand words.

    That function walks backwards through the mixer once per word and state. The way back is linear in the
    word, so here we go state by state, for all words at once, and add up before the largest product.
    """
    norm, down, up = (lens.mixer[k].astype(np.float32) for k in ("norm", "down", "up"))
    n_streams, width = norm.shape
    sigmoid = lambda x: 1 / (1 + np.exp(-np.clip(x, -80, 80)))
    # --- Forwards, as in logit_directions ---
    x = states.astype(np.float32).reshape(len(states), n_streams, width)
    size = np.sqrt((x * x).mean(-1, keepdims=True) + lens.eps)
    xn = norm * x / size
    low = xn.reshape(len(x), -1) @ down.T / n_streams
    gate = sigmoid((low * sigmoid(low)) @ up.T).reshape(xn.shape)
    slope = sigmoid(low) * (1 + low * (1 - sigmoid(low)))

    # --- Backwards ---
    words = lens.unembed[tokens].astype(np.float32) / n_streams                 # [words, width]
    up, down = up.reshape(n_streams, width, -1), down.reshape(-1, n_streams, width)
    through_net = np.zeros((n_streams, len(words), down.shape[0]), np.float32)
    parts = np.zeros((n_streams, len(words), len(x)), np.float32)
    for i in range(len(x)):
        to_gate = xn[i] * gate[i] * (1 - gate[i])
        small = words @ (to_gate[:, :, None] * up).sum(0) * slope[i] / n_streams      # [words, k]
        for s in range(n_streams):
            through_net[s] += small / size[i, s]
            scaled_x = norm[s] * x[i, s]
            # the part along x falls away, because the norm divides it out
            part = words @ (gate[i, s] * scaled_x) + small @ (down[:, s] @ scaled_x)
            parts[s, :, i] = part / (width * size[i, s] ** 3)
    straight = (gate / size).sum(0)                                             # [streams, width]
    directions = np.concatenate([norm[s] * (words * straight[s] + through_net[s] @ down[:, s]) - parts[s] @ x[:, s]
                                 for s in range(n_streams)], axis=1)
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)


def logit_overlap(session, lens, states, rows):
    """{name: cosine of (word 1 minus word 2) with (answer 1 minus answer 2)}, in logit lens directions.

    Median over the layers, like the "overlap" in the data file, which uses J directions.
    """
    groups = {r["id"]: [[one_token(session, " " + w)] for w in r["swap words"]]
              + [answer_starts(session, a) for a in r["answers"][1:]] for r in rows}
    tokens = sorted({t for four in groups.values() for group in four for t in group})
    place, cosines = {t: i for i, t in enumerate(tokens)}, []
    for layer in states:
        directions = many_logit_directions(lens, states[layer], tokens)
        row = []
        for four in groups.values():
            word_1, word_2, answer_1, answer_2 = (directions[[place[t] for t in group]].mean(0) for group in four)
            a, b = word_1 - word_2, answer_1 - answer_2
            row.append(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        cosines.append(row)
    return {name: round(float(c), 3) for name, c in zip(groups, np.median(cosines, axis=0))}


def is_low(row, overlap):
    """Is a swap of the words hardly a push on the answers, for both lenses?"""
    return abs(row["overlap"]) < LOW and abs(overlap[row["id"]]) < LOW


# ---- One question ----

def largest_gap(one, other):
    """Largest difference in log p between two runs that should be the same."""
    return max(abs(one["log p"][side] - other["log p"][side]) for side in SIDES)


def scaled(change, lengths):
    """The change, made as long in every layer as `lengths` says ({layer as text: length})."""
    return {l: c * np.float32(lengths[str(l)] / max(float(np.linalg.norm(c)), 1e-12)) for l, c in change.items()}


def ask(session, lens, states, saved, is_try):
    """saved: this question's row from two_step_swaps.py."""
    texts = dict(zip(SIDES, saved["answers"]))
    starts = {side: answer_starts(session, text) for side, text in texts.items()}
    tokens = [one_token(session, " " + w) for w in (saved["hidden"], *saved["swap words"])]
    layers = [l for l in lens.layers if BAND[0] <= l <= BAND[1]]
    prompt = saved["prompt"]
    clean = session.run(prompt, NEW_WORDS)
    row = {"id": saved["id"], "clean": measured(session, clean, starts, texts), "versions": {}}
    row["gap to the saved normal run"] = round(largest_gap(row["clean"], saved["clean"]), 4)
    if row["gap to the saved normal run"] >= CLOSE:
        return row

    def run(name, edits, changes):
        result = session.run(prompt, NEW_WORDS, edits=recorded(edits, changes), edit_new_tokens=False)
        row["versions"][name] = {**measured(session, result, starts, texts), "change": change_sizes(changes)}

    def swap(words, target):
        return only_from(play.swap_edits(words, tokens[0], target, layers, clean.residuals, SCALE), 1)

    logit = LogitTable(lens, states, tokens)
    for name, equal, j_name, target in zip(LOGIT, EQUAL, SWAPS, tokens[1:]):
        changes = {}
        run(name, swap(logit, target), changes)
        run(equal, replay(scaled(changes, saved["versions"][j_name]["change"])), {})
    if is_try:                       # is J really the same today?
        words = ExactDirections(lens, layers, tokens)
        for j_name, target in zip(SWAPS, tokens[1:]):
            run(f"J again, {j_name}", swap(words, target), {})
        row["gap to the saved J swaps"] = round(max(
            largest_gap(row["versions"][f"J again, {s}"], saved["versions"][s]) for s in SWAPS), 4)
    return row


# ---- Running ----

def stop_if_different(row):
    """A question whose runs do not match the saved ones ends the test: J's rows may then not be used."""
    for what in ("normal run", "J swaps"):
        gap = row.get(f"gap to the saved {what}", 0)
        if gap >= CLOSE:
            sys.exit(f"STOP: in {row['id']} the {what} differ from the saved ones by {gap}. J must be run again.")


def run_all(session, lens, args, trials, j_rows, states):
    settings = {"model": args.model, "band": BAND, "scale": SCALE, "new words": NEW_WORDS, "n_ctx": args.n_ctx, "repack": False}
    before = next(r for r in j_rows if r["id"] == "(settings)")
    different = [k for k in SAME_SETTINGS if before[k] != (list(settings[k]) if k == "band" else settings[k])]
    if different:
        sys.exit(f"the J swaps were run with other settings ({', '.join(different)}), so they cannot be used here")
    rows = choose([r for r in j_rows if "versions" in r], bool(args.limit))[:args.limit]
    trials.check_settings({**settings, "questions": [r["id"] for r in rows]})
    if "(overlap)" not in trials.done:
        trials.add({"id": "(overlap)", "logit overlap": logit_overlap(session, lens, states, rows)})
    overlap = next(r["logit overlap"] for r in trials.rows if r["id"] == "(overlap)")
    print(f"{len(rows)} questions, {sum(is_low(r, overlap) for r in rows)} with low overlap for both lenses")

    for number, saved in enumerate(rows, 1):
        if saved["id"] not in trials.done:
            start = time.time()
            row = ask(session, lens, states, saved, bool(args.limit))
            stop_if_different(row)       # not saved, so that a rerun tries it again
            trials.add({**row, "seconds": round(time.time() - start, 1)})
            print(f"done {number} of {len(rows)}  ({time.time() - start:.0f}s)")


# ---- The rule ----

def apply_rule(j, logit, equal, hidden, kinds, low):
    """(verdict, {what: (mean, p, low end, high end, n)}). j, logit, equal: D per question."""
    hidden, kinds, low = np.asarray(hidden), np.asarray(kinds), np.asarray(low, bool)
    lead = j - equal

    def test(values, words):
        if not len(values):
            return 0.0, 1.0, 0.0, 0.0, 0
        return float(values.mean()), grouped_p(values, words), *grouped_interval(values, words), len(values)
    numbers = {"as they are": test(j - logit, hidden), "at equal length": test(lead, hidden),
               "at equal length, LOW questions": test(lead[low], hidden[low])}
    winner = {what: ("J" if mean > 0 else "LOGIT") if p < 0.01 else None for what, (mean, p, *_) in numbers.items()}
    plain, same_length, in_low = winner.values()

    if plain and plain == same_length:
        verdict = f"{plain} MORE CAUSAL" + (" IN SWAPS" if plain == "J" else "")
    elif plain and same_length:
        # two winners: the notes below would speak about only one of them
        return f"DEPENDS ON LENGTH: {plain} wins as they are, {same_length} at equal length", numbers
    elif plain or same_length:
        verdict = f"PARTLY: {plain or same_length} more causal, but only {'as they are' if plain else 'at equal length'}"
    else:
        low_end, high_end = numbers["at equal length"][2:4]
        about_equal = -SMALL < low_end and high_end < SMALL
        return "NO DIFFERENCE SHOWN" + (": about equal" if about_equal else ""), numbers

    notes = []
    if same_length:
        # --- Only a push on the answer? And in most kinds? ---
        notes.append("not only a push on the answer" if in_low == same_length else
                     "whether it is only a push on the answer cannot be judged" if low.sum() < FEWEST_LOW else
                     "it may be only a push on the answer")
        sign = 1 if same_length == "J" else -1
        means = [sign * lead[kinds == k].mean() for k in set(kinds) if (kinds == k).sum() >= FEWEST_IN_KIND]
        if sum(m > 0 for m in means) < 0.75 * len(means) or not means:
            notes.append("carried by a few kinds")
    return "; ".join([verdict, *notes]), numbers


# ---- Totals ----

def summary(rows, j_rows, is_try):
    used = [r for r in rows if "versions" in r]
    wanted = next((r["questions"] for r in rows if r["id"] == "(settings)"), None)
    if not wanted or len(used) < len(wanted):
        print(f"{len(used)} of {len(wanted or [])} questions done. Results are shown when all are done.")
        return
    saved = {r["id"]: r for r in j_rows}
    saved = [saved[r["id"]] for r in used]                      # J's rows, in the same order
    print(f"\n{len(used)} questions. Largest difference from the saved runs: normal "
          f"{max(r['gap to the saved normal run'] for r in used):.4f}"
          + (f", J swaps {max(r['gap to the saved J swaps'] for r in used):.4f}" if is_try else ""))
    size = lambda r, v: np.linalg.norm(list(r["versions"][v]["change"].values()))
    share = lambda names: np.median([size(r, v) / size(s, j) for r, s in zip(used, saved) for v, j in zip(names, SWAPS)])
    print(f"length of the change as a share of J's: logit {share(LOGIT):.2f}, equal length {share(EQUAL):.2f}")
    if share(LOGIT) < 0.5:
        print("the logit change was scaled more than twofold")
    if is_try:
        print("A quick try on questions that do not count: no effects and no rule.")
        return

    # --- D per kind ---
    overlap = next(r["logit overlap"] for r in rows if r["id"] == "(overlap)")
    low, kinds = np.array([is_low(s, overlap) for s in saved]), np.array([s["kind"] for s in saved])
    d = {"J": d_measure(saved, SWAPS), "logit": d_measure(used, LOGIT), "logit, equal length": d_measure(used, EQUAL)}
    print(f"\n{'mean D':<22}{'questions':>10}" + "".join(f"{name:>21}" for name in d))
    groups = [(k, kinds == k) for k in dict.fromkeys(kinds)] + [("LOW for both lenses", low), ("the others", ~low),
                                                               ("all", np.ones(len(used), bool))]
    for name, group in groups:
        if group.any():
            print(f"{name:<22}{group.sum():>10}" + "".join(f"{x[group].mean():>+21.2f}" for x in d.values()))

    # --- Whole new answers ---
    given = lambda group, names: np.mean([r["versions"][v]["gives"] == side for r in group for v, side in zip(names, SIDES[1:])])
    print("\nthe model gives the whole new answer: " + ", ".join(
        f"{name} {given(group, names):.0%}" for name, group, names in
        (("J", saved, SWAPS), ("logit", used, LOGIT), ("logit at equal length", used, EQUAL))))

    # --- The rule ---
    verdict, numbers = apply_rule(*d.values(), [s["hidden"].lower() for s in saved], kinds, low)
    print("\nD(J) minus D(logit)")
    for what, (mean, p, low_end, high_end, n) in numbers.items():
        print(f"  {what:<31} {mean:+.2f}, p {p:.4f}, 90% interval {low_end:+.2f} to {high_end:+.2f}, {n} questions")
    print(f"RULE (swaps, layers 15 to 36): {verdict}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["qwen4"], default="qwen4")
    parser.add_argument("--limit", type=int, help="a quick try on N questions that do not count (needs --tag)")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--tag", default="", help="extra name for the results file")
    parser.add_argument("--summary", action="store_true", help="only print the totals, if all is done")
    args = parser.parse_args()
    if args.limit and not args.tag:
        parser.error("--limit needs a --tag, so that the quick try has its own file")
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    swaps = Trials(f"two_step_swaps_{args.model}")
    if not any("versions" in r for r in swaps.rows) or sum("versions" in r for r in swaps.rows) < len(swaps.rows[0]["questions"]):
        sys.exit("run src/two_step_swaps.py first, to the end: it has the J swaps")
    trials = Trials(f"logit_large_set_{args.model}" + (f"_{args.tag}" if args.tag else ""))
    if not args.summary:
        file = Trials(f"j_against_logit_{args.model}").path.with_suffix("") / "states.npz"
        if not file.exists():
            sys.exit("run src/j_against_logit.py first: it saves the states for the logit directions")
        preset = play.MODELS[args.model]
        lens = play.Lens(preset["pack"])
        # the file exists, so nothing is run here
        states, _ = collect_states(None, [l for l in lens.layers if BAND[0] <= l <= BAND[1]], None, file)
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
        run_all(session, lens, args, trials, swaps.rows, states)
    summary(trials.rows, swaps.rows, bool(args.tag))


if __name__ == "__main__":
    main()
