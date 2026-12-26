"""Finding 8: "imagine this is Python" moves the lens, but does it move the model's own reading of the text?

    .venv/Scripts/python src/imagine_property.py check      (no model: tokens and lengths)
    .venv/Scripts/python src/imagine_property.py read       (model: 256 readings, only the prompt is read)
    .venv/Scripts/python src/imagine_property.py probe      (no model: the probes and their J part)
    .venv/Scripts/python src/imagine_property.py summary

4 properties (Python code, past tense, capital letters, verb), 16 stimuli WITHOUT the property, each with a twin that
really has it. Four readings of each, at the stimulus tokens, layers 15 to 36:
    NEUTRAL  "Read the following code."            IMAGINE  "Imagine that the following code is written in Python."
    MENTION  "The word Python came up earlier today. Read the following code."       REAL  neutral words, real twin
LENS value: mean amount of the property words' lens directions. PROBE value: amount along the mean difference REAL minus
NEUTRAL of the other 15 stimuli, after its J part (25 words) was taken out. Both are differences to the same stimulus
under NEUTRAL, divided by the spread of all 16 NEUTRAL states along the same direction, per layer; then the mean over
the layers.

RULE, fixed before the stimuli (private_notes/session_log.md, "Finding 8")
  PROBE WORKS  REAL at least 3, p < 0.01 (only such categories are judged; under 3 of them: CANNOT BE JUDGED)
  LENS MOVES   IMAGINE at least 2, p < 0.01
  PROBE STAYS  90% interval of IMAGINE inside -1 to 1, and its upper end at most a third of REAL
  REPLICATES both in at least 3 categories.  PARTLY: LENS MOVES in at least 3 but PROBE STAYS in fewer, or both hold in 1
  or 2.  FAILED: anything else.
Beside it: IMAGINE against MENTION; if not above it (p < 0.05 in fewer than 3 categories), naming the property is enough.
And the probe cut to what the lens can see without its J part.

Every category is saved at once; run again to continue.
"""

import argparse
import json
import sys

import numpy as np

import play
import report_tests
from concept_parts import cut
from experiment_tools import bootstrap_interval, sign_flip_p
from gguf_session import GGUFSession
from report_tests import Trials, chat, one_token

READINGS, LAYERS, N_WORDS, NAME = ("neutral", "imagine", "mention", "real"), list(range(15, 37)), 25, "imagine_property_qwen4"


def folder():
    return report_tests.ROOT / "results" / "report_tests" / NAME


def material():
    path = report_tests.Path(__file__).resolve().parents[1] / "data" / "imagine_property.json"
    return json.loads(path.read_text(encoding="utf-8"))["categories"]


# ---- Reading ----

def parts_of_prompt(category, stimulus, reading):
    """(everything before the stimulus, the stimulus, everything after it)"""
    thing, named = category["thing"], category["mention"]
    before = {"imagine": f"Imagine that the following {thing} {category['property']}.",
              "mention": f"The word{'s' if ' ' in named else ''} {named} came up earlier today. Read the following {thing}."}
    text = stimulus["real" if reading == "real" else "neutral"]
    # a single word follows a space, because only then it is one token
    words, gap = before.get(reading, f"Read the following {thing}."), " " if thing == "word" else "\n"
    whole = chat([("user", words + gap + text)])
    start = whole.index(words + gap + text) + len(words) + (0 if gap == " " else 1)
    return whole[:start], whole[start:start + len(text) + (gap == " ")], whole[start + len(text) + (gap == " "):]


def stimulus_span(session, parts):
    """First and last+1 token of the stimulus. Stops if a token crosses its border."""
    before, text, after = (list(session.tokenize(p)) for p in parts)
    if list(session.tokenize("".join(parts))) != before + text + after:
        raise ValueError(f"a token crosses the border of the stimulus: {parts[1]!r}")
    return len(before), len(before) + len(text)


def read(session, trials, categories):
    folder().mkdir(parents=True, exist_ok=True)
    for category in categories:
        if category["name"] in trials.done:
            continue
        rows = []
        for reading in READINGS:
            for stimulus in category["stimuli"]:
                parts = parts_of_prompt(category, stimulus, reading)
                first, last = stimulus_span(session, parts)
                run = session.run("".join(parts))
                rows.append(np.stack([run.residuals[l][first:last].mean(0) for l in LAYERS]).astype(np.float32))
            print(f"{category['name']}, {reading} read")
        means = np.stack(rows).reshape(len(READINGS), len(category["stimuli"]), len(LAYERS), -1)
        np.save(folder() / f"{category['name']}.npy", means)
        trials.add({"id": category["name"], "stimuli": len(category["stimuli"])})


# ---- Probes ----

def without_each(means):
    """REAL minus NEUTRAL, averaged over the other stimuli: [layers, stimuli, width]"""
    difference = (means[READINGS.index("real")] - means[READINGS.index("neutral")]).astype(np.float64)
    n = len(difference)
    return ((difference.sum(0) - difference) / (n - 1)).transpose(1, 0, 2).astype(np.float32)


def z_values(means, directions):
    """[readings, stimuli]: how far each reading lies from NEUTRAL. directions: [layers, stimuli, width]"""
    values = np.einsum("rslw,lsw->rsl", means, directions, optimize=True).astype(np.float64)
    # every stimulus has its own direction: the spread of all neutral states along that one direction
    spread = np.einsum("tlw,lsw->tsl", means[0], directions, optimize=True).astype(np.float64).std(0, ddof=1)
    return ((values - values[0]) / spread).mean(-1)


def word_directions(lens, tokens):
    """The mean of the property words' unit lens directions, per layer"""
    out = []
    for layer in LAYERS:
        d = lens.unembed[tokens].astype(np.float32) @ lens.J(layer)
        out.append((d / np.linalg.norm(d, axis=1, keepdims=True)).mean(0))
    return np.stack(out)


def probe(lens, session, trials, results, categories, at_once=4):
    for category in categories:
        name = category["name"]
        if name in results.done:
            continue
        if name not in trials.done:
            sys.exit(f"{name} is not read yet")
        means = np.load(folder() / f"{name}.npy")
        V, J_part, visible = without_each(means), [], []
        for start in range(0, len(LAYERS), at_once):
            j, seen, _, _ = cut(lens, LAYERS[start:start + at_once], V[start:start + at_once], N_WORDS)
            J_part.append(j), visible.append(seen)
        J_part, visible = np.concatenate(J_part), np.concatenate(visible)
        words = word_directions(lens, [one_token(session, " " + w) for w in category["words"]])
        lens_side = np.repeat(words[:, None], V.shape[1], axis=1)
        z = {"lens": lens_side, "probe": V - J_part, "whole probe": V, "visible rest": visible - J_part}
        share = lambda x: float((x.astype(np.float64) ** 2).sum() / (V.astype(np.float64) ** 2).sum())
        results.add({"id": name, **{k: z_values(means, d.astype(np.float32)).round(5).tolist() for k, d in z.items()},
                     "J part of the probe": share(J_part), "visible part of the probe": share(visible)})
        print(f"{name}: probes cut")


# ---- Summary ----

def judge_category(row):
    """The three lines of the rule and the numbers behind them."""
    lens, probe_z = (dict(zip(READINGS, np.array(row[k]))) for k in ("lens", "probe"))
    real, low_high = probe_z["real"], bootstrap_interval(probe_z["imagine"])
    beyond = lens["imagine"] - lens["mention"]
    return {"works": bool(real.mean() >= 3 and sign_flip_p(real) < 0.01),
            "lens moves": bool(lens["imagine"].mean() >= 2 and sign_flip_p(lens["imagine"]) < 0.01),
            "stays": bool(low_high[0] > -1 and low_high[1] < 1 and low_high[1] <= real.mean() / 3),
            "above mention": bool(beyond.mean() > 0 and sign_flip_p(beyond) < 0.05), "range": low_high}


def verdict(judged):
    working = [j for j in judged if j["works"]]
    if len(working) < 3:
        return "CANNOT BE JUDGED: the probe works in fewer than 3 categories"
    moves, both = sum(j["lens moves"] for j in working), sum(j["lens moves"] and j["stays"] for j in working)
    if both >= 3:
        return "REPLICATES"
    if moves >= 3:
        return f"PARTLY: the lens moves in {moves} categories, the probe stays in only {both} of them"
    return f"PARTLY: both hold in only {both}" if both else "FAILED"


def summary(rows, total=4):
    if len(rows) < total:
        print(f"{len(rows)} of {total} categories done; nothing is shown before all are")
        return
    judged = []
    for row in rows:
        j = judge_category(row)
        judged.append(j)
        print(f"\n{row['id']}: J part {row['J part of the probe']:.0%}, visible to the lens {row['visible part of the probe']:.0%} of the probe")
        for kind in ("lens", "probe", "whole probe", "visible rest"):
            print(f"  {kind:<13}" + ", ".join(f"{r} {np.mean(x):+.2f}" for r, x in zip(READINGS[1:], row[kind][1:])))
        print(f"  probe under IMAGINE, 90% interval {j['range'][0]:+.2f} to {j['range'][1]:+.2f}; "
              + ", ".join(f"{k} {'yes' if j[k] else 'NO'}" for k in ("works", "lens moves", "stays", "above mention")))
    if sum(j["above mention"] for j in judged) < 3:
        print("\nnaming the property is enough: IMAGINE is above MENTION in fewer than 3 categories")
    print("RULE: " + verdict(judged))


def check(session, categories):
    good = True
    for c in categories:
        spans = [[stimulus_span(session, parts_of_prompt(c, s, r)) for s in c["stimuli"]] for r in READINGS]
        lengths = {r: [b - a for a, b in row] for r, row in zip(READINGS, spans)}
        one = all(len(session.tokenize(" " + w)) == 1 for w in c["words"])
        size = max(len(session.tokenize("".join(parts_of_prompt(c, s, r)))) for s in c["stimuli"] for r in READINGS)
        print(f"{c['name']}: stimulus {min(lengths['neutral'])} to {max(lengths['neutral'])} tokens, twin {min(lengths['real'])} to "
              f"{max(lengths['real'])}, longest prompt {size}, property words single tokens: {one}")
        good &= one and lengths["neutral"] == lengths["imagine"] == lengths["mention"]
    print("all fine" if good else "NOT fine")
    return good


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("check", "read", "probe", "summary"))
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials, results, preset = Trials(NAME), Trials(NAME + "_probes"), play.MODELS["qwen4"]
    if args.stage in ("check", "probe"):
        from asking_pairs import TokenizerOnly
        tokenizer = TokenizerOnly()
    if args.stage == "check":
        sys.exit(0 if check(tokenizer, material()) else 1)
    if args.stage == "read":
        read(GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False), trials, material())
        return
    if args.stage == "probe":
        probe(play.Lens(preset["pack"]), tokenizer, trials, results, material())
    summary(results.rows)


if __name__ == "__main__":
    main()
