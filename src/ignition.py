"""Finding 26: does a mixed input snap to one reading (ignition)?

    .venv/Scripts/python src/ignition.py smoke      (model: from which layer can we mix?)
    .venv/Scripts/python src/ignition.py run        (model: all mixtures)
    .venv/Scripts/python src/ignition.py read       (no model: lens ranks of the two countries)
    .venv/Scripts/python src/ignition.py summary

"The cheese they served reminded him of {W}": what if W is 60% France and 40% Germany? The paper mixes the two input
vectors and finds that up to 38% of the depth the reading follows the mixture smoothly, and then jumps to one of the
two. Qwen 4 also reads the word itself in tables at its second layer, so a mixed input vector would not be the whole
input. We therefore mix the two STATES right after the tables, at the last token (the country):
    h = (1 - a) x state of the sentence with B  +  a x state of the sentence with A        at layer L0
L0 = the first layer where pure B, put into the run of A, gives B's own states at all later layers.

12 pairs of the paper's 12 countries (each in two), its first 10 sentences, 15 values of a.
SHARE at a layer = place of the state on the straight line from pure B (0) to pure A (1).
WIDTH = the a where the share reaches 90% minus the a where it reaches 10%, on each sentence's own running maximum; then
the median over the pair's sentences. MIDDLE = part of the sentences with a share between .25 and .75 at the a nearest to the pair's 50% point.
EARLY = layers L0+1 to L0+4, LATE = 15 to 36. Tests over the 12 pairs, exact sign flips.

RULE, fixed before this script (private_notes/session_log.md, "Finding 26")
  SNAPS       WIDTH in LATE at most half of EARLY, p < 0.01, and MIDDLE at most 25% in LATE
  ONSET       WIDTH (mean of 3 layers) falls most at a layer from 12 to 20, also in 90% of bootstrap draws of pairs
  REPLICATES  both.  PARTLY: SNAPS without ONSET.  FAILED: no SNAPS.  CANNOT BE JUDGED: no L0 from 1 to 4 works
Beside it, no verdict: WIDTH of the averaged curve; the same with the share along the two lens directions; the reading in
the README of the released data, 1/rank(A) as a share of 1/rank(A) + 1/rank(B) (the paper's text uses the line); and a control the paper lacks: A replaced by B plus the shuffled difference. If that sharpens as
much, any difference sharpens with depth, not only a meaning.

Every sentence is saved at once; run again to continue.
"""

import argparse
import json
import sys

import numpy as np

import play
import report_tests
from asking_loads import exact_flip_p
from experiment_tools import token_ranks
from gguf_session import GGUFSession
from report_tests import Trials, one_token

MIXES = (0, .05, .1, .2, .3, .4, .45, .5, .55, .6, .7, .8, .9, .95, 1)
N_LAYERS, FIRST_TRIES, LATE, ONSET = 40, (1, 2, 3, 4), range(15, 37), (12, 20)
N_SENTENCES, CONTROL_PAIRS, CONTROL_SENTENCES, NAME = 10, 6, 4, "ignition_qwen4"
SMOKE = ("The parcel had been sent from", "Norway", "Peru")          # not one of the paper's sentences or countries


def folder():
    return report_tests.ROOT / "results" / "report_tests" / NAME


def material():
    data = json.loads((report_tests.PROMPTS / "ignition.json").read_text(encoding="utf-8"))
    countries = data["countries_12"]
    pairs = [(c, countries[(i + 1) % len(countries)]) for i, c in enumerate(countries)]
    return pairs, data["ctx_templates"][:N_SENTENCES]


# ---- Running ----

def last_states(run, first):
    """The last token's state after each layer from `first` on: [layers, width]"""
    return np.stack([run.residuals[l][-1] for l in range(first, N_LAYERS)]).astype(np.float32)


def with_state(session, prompt, layer, state):
    """Run the prompt with the last token's state after this layer replaced."""
    def edit(h, positions):
        new = np.array(h, dtype=np.float32)
        new[-1] = state
        return new
    return session.run(prompt, edits={layer: edit})


def apart(states, wanted):
    """Largest relative error over the layers."""
    return float((np.linalg.norm(states - wanted, axis=1) / np.linalg.norm(wanted, axis=1)).max())


def find_start(session, sentence, first, second):
    """{layer: error} when pure B is put into the run of A after this layer. The first small one is L0."""
    prompt_a, prompt_b, errors = f"{sentence} {first}", f"{sentence} {second}", {}
    pure_b = session.run(prompt_b)
    print(f"largest number in a state: {np.abs(last_states(pure_b, 0)).max():.0f} (65000 is the limit of the saved format)")
    assert len(session.tokenize(prompt_a)) == len(pure_b.prompt_tokens)
    for layer in FIRST_TRIES:
        mixed = with_state(session, prompt_a, layer, pure_b.residuals[layer][-1])
        errors[layer] = apart(last_states(mixed, layer + 1), last_states(pure_b, layer + 1))
    return errors


def start_layer(errors):
    return next((int(l) for l, e in sorted(errors.items(), key=lambda x: int(x[0])) if e < 1e-3), None)


def shares(states, pure_b, pure_a):
    """Place on the line from pure B to pure A, per layer: [mixes, layers]"""
    line = pure_a.astype(np.float64) - pure_b
    return ((states - pure_b) * line).sum(-1) / (line ** 2).sum(-1)


def shuffled_like(difference, streams, seed):
    """The same numbers in another order with random signs, inside each stream."""
    rng, parts = np.random.default_rng(seed), difference.reshape(streams, -1)
    order, signs = rng.permutation(parts.shape[1]), rng.choice([-1, 1], parts.shape[1])
    return (parts[:, order] * signs).reshape(-1).astype(np.float32)


def sweep(session, prompt, start, state_b, state_a):
    """All mixtures but a = 0, which is the normal run of B: [mixes - 1, later layers, width]"""
    return np.stack([last_states(with_state(session, prompt, start, (1 - a) * state_b + a * state_a), start + 1) for a in MIXES[1:]])


def run_all(session, start, trials):
    pairs, sentences = material()
    folder().mkdir(parents=True, exist_ok=True)
    jobs = [(kind, i, j) for kind, n, m in (("real", len(pairs), N_SENTENCES), ("shuffled", CONTROL_PAIRS, CONTROL_SENTENCES))
            for i in range(n) for j in range(m)]
    for number, (kind, i, j) in enumerate(jobs, 1):
        (A, B), name = pairs[i], f"{kind} {i} {j}"
        if name in trials.done:
            continue
        prompt_a, prompt_b = (sentences[j].format(W=c) for c in (A, B))
        run_b = session.run(prompt_b)
        state_b, state_a = run_b.residuals[start][-1], session.run(prompt_a).residuals[start][-1]
        if kind == "shuffled":
            state_a = state_b + shuffled_like(state_a - state_b, session.n_streams, 100 * i + j)
        states = np.concatenate([last_states(run_b, start + 1)[None], sweep(session, prompt_b, start, state_b, state_a)])
        if kind == "real":
            assert np.abs(states).max() < 65000, "too large for the short number format"
            np.save(folder() / f"{i}_{j}.npy", states.astype(np.float16))
        trials.add({"id": name, "kind": kind, "pair": i, "A": A, "B": B, "sentence": j, "start": start,
                    "shares": shares(states, states[0], states[-1]).round(5).tolist()})
        print(f"{number} of {len(jobs)} done")


# ---- Lens readings of the saved states (no model) ----

def read(lens, session, trials, readings):
    real = [r for r in trials.rows if r["kind"] == "real"]
    if len(real) < 12 * N_SENTENCES:
        sys.exit("the run is not complete")
    for layer in range(real[0]["start"] + 1, N_LAYERS):
        if layer not in lens.layers or f"layer {layer}" in readings.done:
            continue
        J, out = lens.J(layer), {}
        states = [np.load(folder() / f"{r['pair']}_{r['sentence']}.npy", mmap_mode="r")[:, layer - r["start"] - 1].astype(np.float32)
                  for r in real]
        # all sentences go through the vocabulary together: one by one takes minutes per layer
        countries = sorted({c for r in real for c in (r["A"], r["B"])})
        all_ranks = token_ranks(lens, np.concatenate(states) @ J.T, [one_token(session, " " + c) for c in countries])
        first_row = 0
        for r, h in zip(real, states):
            pair = [countries.index(c) for c in (r["A"], r["B"])]
            ranks = all_ranks[first_row:first_row + len(h)][:, pair]
            first_row += len(h)
            tokens = [one_token(session, " " + c) for c in (r["A"], r["B"])]
            directions = lens.unembed[tokens].astype(np.float32) @ J
            amounts = h @ np.linalg.pinv(directions / np.linalg.norm(directions, axis=1, keepdims=True))
            out[r["id"]] = {"ranks": ranks.tolist(),
                            "shares": shares(amounts, amounts[0], amounts[-1]).round(5).tolist()}
        readings.add({"id": f"layer {layer}", "layer": layer, "rows": out})
        print(f"layer {layer} read")


# ---- Measures ----

def reached(curve, level):
    """The a at which the running maximum first reaches a level, linear in between."""
    top = np.maximum.accumulate(curve)
    if top[0] >= level:
        return float(MIXES[0])
    if top[-1] < level:
        return float(MIXES[-1])
    i = int(np.argmax(top >= level))
    return float(MIXES[i - 1] + (level - top[i - 1]) / (top[i] - top[i - 1]) * (MIXES[i] - MIXES[i - 1]))


def widths_and_middle(table):
    """table: [pairs, sentences, mixes, layers] -> WIDTH and MIDDLE, each [pairs, layers]"""
    mean = table.mean(1)
    width = np.array([[np.median([reached(c, .9) - reached(c, .1) for c in curves]) for curves in pair.transpose(2, 0, 1)]
                      for pair in table])
    middle = np.zeros_like(width)
    for p, pair in enumerate(mean):
        for l, curve in enumerate(pair.T):
            at = int(np.argmin(np.abs(np.array(MIXES) - reached(curve, .5))))
            middle[p, l] = np.mean((table[p, :, at, l] > .25) & (table[p, :, at, l] < .75))
    return width, middle


def averaged_width(table):
    """WIDTH of the curve averaged over the sentences: wider if the sentences jump at different places."""
    return np.array([[reached(c, .9) - reached(c, .1) for c in pair.T] for pair in table.mean(1)])


def steepest(width, first):
    """The layer at which the mean WIDTH, smoothed over 3 layers, falls most."""
    mean = np.convolve(width.mean(0), np.ones(3) / 3, mode="valid")          # value i belongs to layer first + 1 + i
    return first + 2 + int(np.argmin(np.diff(mean)))


def judge(table, first):
    """table as above, first = its first layer. Returns (verdict, numbers)."""
    width, middle = widths_and_middle(table)
    late = [l - first for l in LATE]
    early_width, late_width = width[:, :4].mean(1), width[:, late].mean(1)
    p = exact_flip_p(early_width / 2 - late_width)
    snaps = late_width.mean() <= early_width.mean() / 2 and p < 0.01 and middle[:, late].mean() <= 0.25
    layer, rng = steepest(width, first), np.random.default_rng(0)
    draws = [steepest(width[rng.integers(0, len(width), len(width))], first) for _ in range(2000)]
    inside = float(np.mean([ONSET[0] <= d <= ONSET[1] for d in draws]))
    onset = ONSET[0] <= layer <= ONSET[1] and inside >= 0.9
    numbers = {"early width": float(early_width.mean()), "late width": float(late_width.mean()), "p": p,
               "middle early": float(middle[:, :4].mean()), "middle late": float(middle[:, late].mean()),
               "steepest at": layer, "draws inside": inside}
    if not snaps:
        return "FAILED: no snap", numbers
    return ("REPLICATES" if onset else f"PARTLY: it snaps, but the steepest narrowing is at layer {layer}"), numbers


def as_table(rows, get):
    """[pairs, sentences, mixes, layers] from the rows of one kind"""
    pairs, sentences = (sorted({r[k] for r in rows}) for k in ("pair", "sentence"))
    found = {(r["pair"], r["sentence"]): r for r in rows}
    return np.array([[get(found[p, s]) for s in sentences] for p in pairs], float)


def show(title, table, first):
    width, middle = widths_and_middle(table)
    print(f"\n{title}\nlayer  " + "".join(f"{l:>6}" for l in range(first, first + width.shape[1], 3)))
    print("WIDTH  " + "".join(f"{x:>6.2f}" for x in width.mean(0)[::3]) + "\nMIDDLE " + "".join(f"{x:>6.0%}" for x in middle.mean(0)[::3])
          + "\nWIDTH of the averaged curve " + " ".join(f"{x:.2f}" for x in averaged_width(table).mean(0)[::3]))


def summary(rows, readings, start):
    if start is None:
        print("RULE: CANNOT BE JUDGED: no layer from 1 to 4 can stand for the whole input")
        return
    real, control = ([r for r in rows if r["kind"] == k] for k in ("real", "shuffled"))
    if len(real) < 12 * N_SENTENCES or len(control) < CONTROL_PAIRS * CONTROL_SENTENCES:
        print(f"{len(rows)} of {12 * N_SENTENCES + CONTROL_PAIRS * CONTROL_SENTENCES} sentences done; nothing is shown before the run is complete")
        return
    first = start + 1
    table = as_table(real, lambda r: r["shares"])
    show("share on the line between the two states", table, first)
    verdict, numbers = judge(table, first)
    print("  " + ", ".join(f"{k} {v:.3g}" for k, v in numbers.items()))
    if readings:
        by_layer = {r["layer"]: r["rows"] for r in readings}
        layers = sorted(by_layer)
        share_of_rank = lambda ranks: 1 / np.array(ranks)[:, 0] / (1 / np.array(ranks)).sum(1)
        for title, get in (("share along the two lens directions (no verdict)", lambda x: x["shares"]),
                           ("the reading of the released README, share of 1/rank (no verdict)", lambda x: share_of_rank(x["ranks"]))):
            other = as_table(real, lambda r: np.stack([get(by_layer[l][r["id"]]) for l in layers], axis=1))
            show(title, other, layers[0])
            if layers == list(range(first, layers[-1] + 1)) and layers[-1] >= LATE[-1]:
                result, n = judge(other, first)
                print(f"  the same rule would say: {result}; " + ", ".join(f"{k} {v:.3g}" for k, v in n.items()))
        better = [np.median([min(by_layer[l][r["id"]]["ranks"][len(MIXES) // 2]) for r in real]) for l in layers]
        print("  middle rank of the better country at a = 0.5: " + ", ".join(f"{l}: {b:.0f}" for l, b in list(zip(layers, better))[::3]))
    fake = as_table(control, lambda r: r["shares"])
    show("control: B plus the shuffled difference (no verdict)", fake, first)
    print("  " + ", ".join(f"{k} {v:.3g}" for k, v in judge(fake, first)[1].items()))
    print("RULE: " + verdict)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("smoke", "run", "read", "summary"))
    parser.add_argument("--n-ctx", type=int, default=64, help="most tokens the model can hold")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    starts, trials, readings = Trials(NAME + "_start"), Trials(NAME), Trials(NAME + "_readings")
    preset = play.MODELS["qwen4"]
    if args.stage in ("smoke", "run"):
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
    if args.stage == "smoke":
        if "start" not in starts.done:
            starts.add({"id": "start", "errors": find_start(session, *SMOKE)})
        errors = starts.rows[0]["errors"]
        print("pure B put into the run of A, largest error later: " + ", ".join(f"layer {l}: {e:.1e}" for l, e in errors.items()))
        print(f"we mix after layer {start_layer(errors)}")
        sys.exit(0 if start_layer(errors) is not None else 1)
    if not starts.rows:
        sys.exit("run the smoke first")
    start = start_layer(starts.rows[0]["errors"])
    if args.stage == "run" and start is not None:
        run_all(session, start, trials)
    if args.stage == "read" and start is not None:
        from asking_pairs import TokenizerOnly
        read(play.Lens(preset["pack"]), TokenizerOnly(), trials, readings)
    summary(trials.rows, readings.rows, start)


if __name__ == "__main__":
    main()
