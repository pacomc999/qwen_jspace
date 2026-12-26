"""Finding 15: does the J part of a middle step carry its effect in two step questions?

    .venv/Scripts/python src/middle_step_parts.py states        (model: 3 probe prompts per country)
    .venv/Scripts/python src/middle_step_parts.py split         (no model: cut every country probe)
    .venv/Scripts/python src/middle_step_parts.py push --smoke  (model: one question that does not count)
    .venv/Scripts/python src/middle_step_parts.py push          (model: 29 questions)
    .venv/Scripts/python src/middle_step_parts.py summary

"To phone someone in the country where Toulouse is located, you first dial +": the country is the middle step
and never named. A probe of a country is its mean state in 3 other prompts (a city, a sight, a river; they ask for
the capital, the language, the continent) minus the mean of all countries. It is cut as in finding 4
(concept_parts.py), with 25 lens words as in the paper: J part, visible rest, full rest.
Unlike in finding 4 the answer is not the word we push: a dialling code or a first letter.

Questions: the 22 counted calling code questions of two_step_swaps.py and its 7 first letter questions about other
countries, with their two swap words. Push: record the J swap (hidden to word 1, hidden to word 2) at x2, layers
15 to 36, prompt only but not the first token, and replay its signed sizes along each version's own direction:
    J vector, J part, visible rest, full rest, twin (J part, numbers shuffled),
    J part without the three country words (their lens directions taken out, not scaled up again)
D = lead of answer 1 over answer 2 after swap 1, minus the same after swap 2, halved. ON TOP = the new answer's
first token is the top next word, mean of both swaps. p from sign flips over the questions (one country each).

RULE, fixed before any probe (private_notes/session_log.md, "Finding 15")
  CANNOT BE JUDGED  under 20 questions right without an edit; J vector ON TOP under 40% or its D not above the
                    twin's (p < 0.01); or the probes do not hold their country (middle lens rank, best layer, above 100)
  REPLICATES        D of the J part above the visible rest, p < 0.01; J part ON TOP at least two thirds of the
                    J vector's; both rests ON TOP at most half of the J part's
  PARTLY            D of the J part above the visible rest and above the twin, p < 0.01 each, another line missed
  FAILED            anything else
  A clamp is only needed if a rest is ON TOP in at least 10%; it never changes the verdict.
Seen before the rule: the J swap's own results on these questions. Most of the push sits in layers 31 to 36.

Everything is saved at once; run again to continue. No effect is printed before the run is complete.
"""

import argparse
import json
import sys
import time
import zlib

import numpy as np

import play
import report_tests
from concept_parts import LAYERS, as_changes, cut, split_facts, unit
from experiment_tools import (answer_starts, holds_word, log_probability, only_from, recorded, replay, shuffled_replay,
                              sign_flip_p, token_ranks, without_words)
from gguf_session import GGUFSession
from report_tests import ROOT, Trials, one_token
from trim_control import ExactDirections

N_WORDS, SCALE, NAME = 25, 2, "middle_step_parts_qwen4"
KINDS, SMOKE = ("calling code", "first letter"), "currency/Poland"
RESTS = ("visible rest", "full rest")
BARE = "J part, no country words"
VERSIONS = ("J vector", "J part", "visible rest", "full rest", "twin", BARE)
SIDES = ("old", "1", "2")


def folder():
    return report_tests.ROOT / "results" / "report_tests" / NAME


def probe_data():
    return json.loads((ROOT / "data" / "country_probes.json").read_text(encoding="utf-8"))


def questions(rows):
    """The 29 saved questions: all calling codes, then first letters about countries not among those."""
    codes = [r for r in rows if r.get("kind") == KINDS[0]]
    seen = {r["hidden"] for r in codes}
    return codes + [r for r in rows if r.get("kind") == KINDS[1] and r["hidden"] not in seen]


# ---- Stage 1: the probes ----

def probe_prompts(data, country):
    """[(prompt, its beginning up to the end of the clue)]"""
    out = []
    for kind, template in data["templates"].items():
        clue = data["countries"][country][kind]
        out.append((template.format(clue=clue), template[:template.index("{clue}")] + clue))
    return out


def giveaways(data, asked):
    """Probe prompts that name a country or reuse a clue of the questions."""
    clues = [r["prompt"].split(" where ")[1].split(" is located")[0].lower() for r in asked]
    return [prompt for country in data["countries"] for (prompt, _), clue in
            zip(probe_prompts(data, country), data["countries"][country].values())
            if any(holds_word(prompt, c) for c in data["countries"]) or any(holds_word(c, clue) or holds_word(clue, c) for c in clues)]


def collect(session, data):
    folder().mkdir(parents=True, exist_ok=True)
    for country in data["countries"]:
        file = folder() / f"state_{country}.npy"
        if file.exists():
            continue
        states = []
        for prompt, begin in probe_prompts(data, country):
            tokens, start = session.tokenize(prompt), len(session.tokenize(begin))
            assert tokens[:start] == session.tokenize(begin) and start < len(tokens), "the clue must end at a token border"
            residuals = session.run(prompt).residuals
            states.append(np.stack([residuals[l][start:].mean(0) for l in LAYERS]))
        np.save(file, np.mean(states, axis=0).astype(np.float32))
        print(f"probe: {country}")


# ---- Stage 2: cut them (no model) ----

def split(lens, session, data, trials, at_once=4):
    if "(split)" in trials.done:
        return
    names = list(data["countries"])
    states = np.stack([np.load(folder() / f"state_{c}.npy") for c in names], axis=1)       # [layers, countries, width]
    pool = [i for i, c in enumerate(names) if c not in data["only for the smoke"]]
    V, tokens = states - states[:, pool].mean(1, keepdims=True), [one_token(session, " " + c) for c in names]
    J_part, visible, ids, weights, ranks = [], [], [], [], []
    for start in range(0, len(LAYERS), at_once):                # a few layers at a time, to save memory
        layers = LAYERS[start:start + at_once]
        for old, new in zip((J_part, visible, ids, weights), cut(lens, layers, V[start:start + at_once], N_WORDS)):
            old.append(new)
        rows = np.concatenate([v @ lens.J(l).T for l, v in zip(layers, V[start:start + at_once])])
        found = token_ranks(lens, rows, tokens).reshape(len(layers), len(names), len(names))
        ranks.append(found[:, np.arange(len(names)), np.arange(len(names))])
        print(f"cut layers {layers[0]} to {layers[-1]}", flush=True)
    J_part, visible, ids, weights, ranks = map(np.concatenate, (J_part, visible, ids, weights, ranks))
    np.savez(folder() / "parts.npz", names=names, vector=V, j_part=J_part.astype(np.float32), visible=visible.astype(np.float32))
    trials.add({"id": "(split)", **split_facts(lens, V, J_part, visible, ids, weights, ranks, names, tokens), "word ids": ids.tolist()})


# ---- Stage 3: the pushes ----

def load_parts():
    data = np.load(folder() / "parts.npz")
    V, J_part, visible = data["vector"], data["j_part"], data["visible"]
    parts = {"J part": J_part, "visible rest": visible - J_part, "full rest": V - J_part}
    return {name: {str(c): x[:, i] for i, c in enumerate(data["names"])} for name, x in parts.items()}


def measured(session, run, starts):
    top = int(np.argmax(run.first_logits))
    return {"log p": {s: round(log_probability(run.first_logits, starts[s]), 4) for s in SIDES},
            "on top": next((s for s in SIDES if top in starts[s]), None), "says": session.piece(top)}


def push_question(session, lens, parts, saved):
    prompt, hidden, targets = saved["prompt"], saved["hidden"], saved["swap words"]
    tokens = [one_token(session, " " + w) for w in (hidden, *targets)]
    starts = {s: answer_starts(session, a) for s, a in zip(SIDES, saved["answers"])}
    words = ExactDirections(lens, LAYERS, tokens)            # reads every lens matrix once, not at every use
    clean = session.run(prompt)
    row = {"id": saved["id"], "kind": saved["kind"], "hidden": hidden, "swap words": targets, "answers": saved["answers"],
           "answer tokens": sorted({t for s in starts.values() for t in s}), "clean": measured(session, clean, starts),
           "swaps": [], "sizes": [], "cosine": [], "lengths apart": 0.0}
    for number, target in enumerate(targets):
        swap = {}
        edits = only_from(play.swap_edits(words, tokens[0], tokens[1 + number], LAYERS, clean.residuals, SCALE), 1)
        runs = {"original swap": measured(session, session.run(prompt, edits=recorded(edits, swap)), starts)}
        along = np.stack([unit(words.concept(l, tokens[1 + number]) - words.concept(l, tokens[0])) for l in LAYERS])
        sizes = {l: swap[l] @ along[i] for i, l in enumerate(LAYERS)}
        lines = {"J vector": along, **{n: unit(unit(p[target]) - unit(p[hidden])) for n, p in parts.items()}}
        changes = {name: as_changes(sizes, line) for name, line in lines.items()}
        twin = shuffled_replay(changes["J part"], session.n_streams, zlib.crc32(f"{saved['id']} {number}".encode()))
        zero = np.zeros_like(changes["J part"][LAYERS[0]])
        changes["twin"] = {l: edit(zero, np.arange(len(zero))) for l, edit in twin.items()}
        length = lambda c: np.concatenate([np.linalg.norm(c[l], axis=1) for l in LAYERS])
        wanted = np.concatenate([np.abs(sizes[l]) for l in LAYERS])
        row["lengths apart"] = max(row["lengths apart"], *(float(np.abs(length(c) - wanted).max() / wanted.max()) for c in changes.values()))
        changes[BARE] = without_words(words, changes["J part"], tokens)
        row["left without country words"] = round(float(np.linalg.norm(length(changes[BARE])) / np.linalg.norm(wanted)), 4)
        for name in VERSIONS:
            runs[name] = measured(session, session.run(prompt, edits=replay(changes[name])), starts)
        row["swaps"].append(runs)
        row["sizes"].append({l: s.tolist() for l, s in sizes.items()})
        row["cosine"].append({n: (line * along).sum(-1).round(4).tolist() for n, line in lines.items()})
    return row


def push(session, lens, asked, trials):
    parts = load_parts()
    for saved in asked:
        if saved["id"] not in trials.done:
            start = time.time()
            trials.add(push_question(session, lens, parts, saved))
            print(f"{len(trials.rows)} of {len(asked)} done ({time.time() - start:.0f}s)")


# ---- Summary ----

def D(rows, version):
    lead = lambda run: run["log p"]["1"] - run["log p"]["2"]
    return np.array([(lead(r["swaps"][0][version]) - lead(r["swaps"][1][version])) / 2 for r in rows])


def on_top(rows, version):
    return float(np.mean([[r["swaps"][k][version]["on top"] == side for k, side in enumerate(("1", "2"))] for r in rows]))


def above(rows, first, second):
    d = D(rows, first) - D(rows, second)
    return float(d.mean()), sign_flip_p(d)


def verdict(rows, own_rank):
    beats = lambda first, second: (lambda t: t[0] > 0 and t[1] < 0.01)(above(rows, first, second))
    right = [r for r in rows if r["clean"]["on top"] == "old"]
    top = {v: on_top(rows, v) for v in VERSIONS}
    for reason, bad in (("fewer than 20 questions right without an edit", len(right) < 20),
                        ("the J vector is not on top often enough", top["J vector"] < 0.4),
                        ("the J vector does not beat the twin", not beats("J vector", "twin")),
                        ("the probes do not hold their country", own_rank > 100)):
        if bad:
            return f"CANNOT BE JUDGED: {reason}"
    lines = {"D of the J part above the visible rest": beats("J part", "visible rest"),
             "J part on top at least two thirds of the J vector": top["J part"] >= top["J vector"] * 2 / 3,
             "both rests on top at most half of the J part": max(top[r] for r in RESTS) <= top["J part"] / 2}
    if all(lines.values()):
        return "REPLICATES"
    missed = "; missed: " + ", ".join(name for name, good in lines.items() if not good)
    if beats("J part", "visible rest") and beats("J part", "twin"):
        return "PARTLY" + missed
    if beats("J part", "full rest") and not beats("J part", "visible rest"):
        missed += ("\n  say: the paper's comparison comes out here only because most of the rest lies where the lens "
                   "and the pushes do not reach")
    return "FAILED" + missed


def own_country_rank(facts, rows):
    """Middle lens rank of the own country over the asked countries, at the best layer."""
    used = [facts["names"].index(r["hidden"]) for r in rows]
    return float(np.median(np.array(facts["own rank"])[:, used], axis=1).min())


def answer_among_words(facts, row):
    """Does an answer token stand among the 25 words of one of the three countries at any layer?"""
    ids = np.array(facts["word ids"])[:, [facts["names"].index(c) for c in (row["hidden"], *row["swap words"])]]
    return bool(np.isin(ids, row["answer tokens"]).any())


def table(rows, title):
    print(f"\n{title}: {len(rows)} questions\n{'version':<28}{'D':>7}{'on top':>9}")
    for v in ("original swap", *VERSIONS):
        print(f"{v:<28}{D(rows, v).mean():>+7.2f}{on_top(rows, v):>9.0%}")


def summary(rows, total, facts):
    if len(rows) < total or facts is None:
        print(f"{len(rows)} of {total} questions done; nothing is shown before the run is complete")
        return
    names, own = facts["names"], np.array(facts["own word chosen"])
    used = [names.index(r["hidden"]) for r in rows]
    print("layer   J part  visible   own country among the 25   own rank   cosine J part, J vector")
    cosine = np.mean([c["J part"] for r in rows for c in r["cosine"]], axis=0)
    for i in range(0, len(LAYERS), 3):
        share = lambda key: np.mean(np.array(facts[key])[i, used])
        print(f"{LAYERS[i]:>5}{share('share J part'):>9.1%}{share('share visible'):>9.1%}{own[i, used].mean():>27.0%}"
              f"{np.median(np.array(facts['own rank'])[i, used]):>11.0f}{cosine[i]:>26.2f}")
    table(rows, "all")
    for kind in KINDS:
        table([r for r in rows if r["kind"] == kind], f"{kind} (no verdict)")
    apart = [r for r in rows if answer_among_words(facts, r)]
    if apart and len(apart) < len(rows):
        table([r for r in rows if r not in apart], "no answer token among the 25 words (no verdict)")
    print(f"\n{len(apart)} questions have an answer token among the 25 words")
    print(f"left of the J part without the country words: {np.mean([r['left without country words'] for r in rows]):.0%} of its length")
    for pair in (("J vector", "twin"), ("J part", "visible rest"), ("J part", "full rest"), ("J part", "twin"),
                 ("visible rest", "twin"), ("full rest", "twin"), (BARE, "twin")):
        print("  {} beyond {}: {:+.2f}, p {:.4f}".format(*pair, *above(rows, *pair)))
    rank = own_country_rank(facts, rows)
    print(f"right without an edit {sum(r['clean']['on top'] == 'old' for r in rows)} of {len(rows)}; own country's middle rank {rank:.0f}")
    print("RULE: " + verdict(rows, rank))
    need = [r for r in RESTS if on_top(rows, r) >= 0.10]
    print("clamp needed for: " + ", ".join(need) if need else "clamp not needed")


def smoke_report(session, row, facts, saved, given):
    d = lambda v: D([row], v)[0]
    lead = lambda s: saved["versions"][s]["log p"]["1"] - saved["versions"][s]["log p"]["2"]
    checks = {"parts add up": facts["sum error"] < 1e-3, "blind part unseen": facts["blind seen"] < 1e-3,
              "no weight below 0": facts["lowest weight"] >= 0, "versions equally long": row["lengths apart"] < 1e-3,
              "original swap as saved before": abs(d("original swap") - (lead("swap 1") - lead("swap 2")) / 2) < 0.1,
              "normal run as saved before": abs(row["clean"]["log p"]["old"] - saved["clean"]["log p"]["old"]) < 1e-3,
              "probe prompts give nothing away": not given,
              "every country is one token": all(one_token(session, " " + c) is not None for c in facts["names"])}
    for name, good in checks.items():
        print(f"  {'ok' if good else 'NO'}  {name}")
    apart = abs(d("J vector") - d("original swap"))
    print(f"  replayed J vector against the original swap: {apart:.2f} apart in D" + ("" if apart <= 1 else ", above 1: name both"))
    return all(checks.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("states", "split", "push", "summary"))
    parser.add_argument("--smoke", action="store_true", help="one currency question that does not count")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    all_rows, data = Trials("two_step_swaps_qwen4").rows, probe_data()
    asked = questions(all_rows)
    facts_file, trials = Trials(NAME + "_facts"), Trials(NAME + ("_smoke" if args.smoke else ""))
    facts = next((r for r in facts_file.rows if r["id"] == "(split)"), None)
    if args.stage == "summary":
        summary(trials.rows, len(asked), facts)
        return
    if args.stage == "split":
        from asking_pairs import TokenizerOnly
        split(play.Lens(play.MODELS["qwen4"]["pack"]), TokenizerOnly(), data, facts_file)
        return
    preset = play.MODELS["qwen4"]
    session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
    if args.stage == "states":
        given = giveaways(data, asked)
        if given:
            sys.exit("these prompts give something away: " + "; ".join(given))
        collect(session, data)
        return
    smoke = next(r for r in all_rows if r["id"] == SMOKE)
    push(session, play.Lens(preset["pack"]), [smoke] if args.smoke else asked, trials)
    if args.smoke:
        sys.exit(0 if smoke_report(session, trials.rows[0], facts, smoke, giveaways(data, asked + [smoke])) else 1)
    summary(trials.rows, len(asked), facts)


if __name__ == "__main__":
    main()
