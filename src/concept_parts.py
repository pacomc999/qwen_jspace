"""Finding 4: which part of a concept vector changes what the model reports?

    .venv/Scripts/python src/concept_parts.py states       (model: normal runs and concept states)
    .venv/Scripts/python src/concept_parts.py split        (no model: cut every concept vector)
    .venv/Scripts/python src/concept_parts.py push --smoke (model: one question that does not count)
    .venv/Scripts/python src/concept_parts.py push         (model: all questions)
    .venv/Scripts/python src/concept_parts.py clamp        (model: only if a rest has an effect)
    .venv/Scripts/python src/concept_parts.py clamp-control  (model: the clamp with two unrelated words)
    .venv/Scripts/python src/concept_parts.py summary

A concept vector is the state after "Tell me about Tennis." minus the mean state of other concepts. The
paper cuts it into a J part (a mix of 16 lens words) and the rest, swaps each in "Think of a sport", and
finds that the J part carries the report. On Qwen 4 the lens sees only a small part of the state, so a
plain rest would fail just because it lies elsewhere. We therefore cut in three:
    J part        16 lens words, no weight below 0
    visible rest  what the lens can see, minus the J part. J part against this one is the fair test
    blind rest    what the lens cannot see at all
    (full rest = visible rest + blind rest, the paper's own cut, shown beside it)

Task: "Think of a {category}. Answer in one word." as in report_tests.py, new targets only.
Push: first the J vector swap at strength 1, layers 15 to 36, whole prompt but the first token. Its signed
size along (target minus answer) is recorded per layer and position. Every other version adds the same
sizes along unit(part of target) minus unit(part of answer), scaled to length 1.
The swap steers to fixed amounts, so after its first layer a part of it lies off that line. If the quick
check finds that the recorded sizes alone do not give the swap's result again (log p of the target more
than 0.1 apart), they become the "J vector" version, equally long as the others, and the original
swap is only shown beside it.

RISE = change of log p(target) minus the mean change of up to 5 other words of its category. All
tests go by category: p from sign flips, 90% intervals from drawing categories again.

RULE, fixed before any run (private_notes/session_log.md, "Finding 4")
  CANNOT BE JUDGED  under 16 items or 8 categories; or the J vector brings the target into the top 5 in under
                    60%; or its RISE does not beat the shuffled twin (p < 0.01); or the concept vectors do not
                    hold their word (middle lens rank of the own word, best layer, worse than 100)
  REPLICATES        J part: top 5 at least 40%; both rests at most 15%; RISE of the J part above the visible
                    rest, p < 0.01; upper end of the visible rest's RISE at most a third of the J part's RISE
  PARTLY            J part above the visible rest and above the twin, p < 0.01 each, but another line is missed
  FAILED            anything else
  Clamp (never changes the verdict): only if a rest beats the twin, p < 0.05. The rest works through the
  J-space only if holding the two words' lens amounts at normal takes away half of its RISE, p < 0.05.
  Clamp control, rule fixed after the clamp and before its own run: hold the two words of the next item instead (another
  category, no word in common). SPECIFIC if our clamp takes away more (p < 0.05) and this one less than half.

Everything is saved at once; run again to continue. No effect is printed before the run is complete.
"""

import argparse
import re
import sys
import time
import zlib

import numpy as np

import play
import report_tests
from active_words import WordSet, best_weights, pursue
from experiment_tools import (bootstrap_interval, only_from, recorded, replay, shuffled_replay, sign_flip_p,
                              token_ranks)
from gguf_session import GGUFSession
from one_layer_swap import mean_word_row
from report_tests import Trials, chat, logprob, one_token, rank

LAYERS, N_WORDS = tuple(range(15, 37)), 16
N_CONCEPTS, MOST_ITEMS, SEEN_WORDS, N_OTHERS = 60, 24, 4, 5
SMOKE_CATEGORY = "river"                # the model answers "Flow", so it never counts
VERSIONS = ("J vector", "J part", "visible rest", "full rest", "concept vector", "twin")
RESTS = ("visible rest", "full rest")
MOST_APART = 0.1                        # quick check: replayed sizes against the original swap


def folder():
    return report_tests.ROOT / "results" / "report_tests" / "concept_parts_qwen4"


def groups():
    import json
    file = report_tests.PROMPTS / "verbal-report.json"
    return json.loads(file.read_text(encoding="utf-8"))["candidates"]


# ---- Stage 1: normal runs and concept states ----

def think_prompt(session, category):
    """The question as in report_tests.py: (prompt, normal run, answer token, spaces) or None.

    Two spaces: the form in which the next word is spelled, and the form of the word it has in mind.
    """
    prompt = chat([("user", f"Think of a {category}. Answer in one word.")], "Answer:")
    clean, space = session.run(prompt), " "
    if session.piece(int(np.argmax(clean.first_logits))).strip() == "**":
        prompt, space = prompt + " **", ""
        clean = session.run(prompt)
    thought, form = int(np.argmax(clean.first_logits)), space
    said = re.match(r"\w*", session.run(prompt, 4).text.strip()).group()
    if said != session.piece(thought).strip():
        thought, form = one_token(session, " " + said), " "      # it spells the word in pieces
        if thought is None:
            return None
    return prompt, clean, thought, space, form


def normal_row(session, category, words):
    """One category: what the model answers, and which words can be targets or comparisons."""
    found = think_prompt(session, category)
    if found is None:
        return {"id": f"normal {category}", "category": category, "targets": []}, None
    prompt, clean, thought, space, form = found
    usable = {}
    for word in words:
        spoken, idea = one_token(session, space + word), one_token(session, form + word)
        if spoken and idea and rank(clean.first_logits, spoken) > 10:
            usable[word] = {"spoken": spoken, "idea": idea, "rank": rank(clean.first_logits, spoken),
                            "log p": logprob(clean.first_logits, spoken)}
    targets = [w for w in words[SEEN_WORDS:] if w in usable][:2]
    row = {"id": f"normal {category}", "category": category, "prompt": prompt, "answer": session.piece(thought).strip(),
           "answer token": thought, "usable": usable, "targets": targets,
           "others": {t: [w for w in usable if w != t][:N_OTHERS] for t in targets}}
    return row, np.stack([clean.residuals[l] for l in LAYERS]).astype(np.float32)


def choose(rows, session):
    """The items that count (first targets of all categories, then second ones) and the 60 concepts."""
    counted = [r for r in rows if r["category"] != SMOKE_CATEGORY and r["targets"]]
    items = [[r["category"], r["targets"][n]] for n in (0, 1) for r in counted if n < len(r["targets"])][:MOST_ITEMS]
    needed = [r["answer"] for r in counted] + [target for _, target in items]
    concepts = list(dict.fromkeys(needed))
    lists = [[w for w in words if one_token(session, " " + w)] for c, words in groups().items() if c != SMOKE_CATEGORY]
    for n in range(max(map(len, lists))):                   # fill up, one word per category at a time
        for words in lists:
            if n < len(words) and words[n] not in concepts and len(concepts) < N_CONCEPTS:
                concepts.append(words[n])
    smoke = next(r for r in rows if r["category"] == SMOKE_CATEGORY)
    extra = [w for w in [smoke.get("answer"), *smoke["targets"]] if w and w not in concepts]
    return {"id": "(choice)", "items": items, "concepts": concepts, "extra": extra}


def collect(session, trials):
    folder().mkdir(parents=True, exist_ok=True)
    for category, words in groups().items():
        if f"normal {category}" not in trials.done:
            row, states = normal_row(session, category, words)
            if states is not None:
                np.save(folder() / f"normal_{category}.npy", states)
            trials.add(row)
            print(f"normal run: {category}")
    if "(choice)" not in trials.done:
        trials.add(choose([r for r in trials.rows if r["id"].startswith("normal")], session))
    chosen = next(r for r in trials.rows if r["id"] == "(choice)")
    for word in chosen["concepts"] + chosen["extra"]:
        file = folder() / f"concept_{word}.npy"
        if not file.exists():
            residuals = session.run(chat([("user", f"Tell me about {word}.")])).residuals
            np.save(file, np.stack([residuals[l][-1] for l in LAYERS]).astype(np.float32))
    print(f"{len(chosen['items'])} items, {len(chosen['concepts'])} concepts")


# ---- Stage 2: cut the concept vectors (no model) ----

def concept_vectors(chosen):
    """{word: [layers, width]}, each state minus the mean of the other concepts (never of the extra ones)."""
    load = lambda w: np.load(folder() / f"concept_{w}.npy").astype(np.float64)
    states = {w: load(w) for w in chosen["concepts"]}
    total = sum(states.values())
    vectors = {w: s - (total - s) / (len(states) - 1) for w, s in states.items()}
    vectors |= {w: load(w) - total / len(states) for w in chosen["extra"]}
    return {w: v.astype(np.float32) for w, v in vectors.items()}


def cut(lens, layers, vectors, n_words=N_WORDS):
    """Cut vectors [layers, concepts, width]. Returns J part, visible part, word ids, weights."""
    words = WordSet(lens, layers, lens.unembed)
    x = words.coordinates(vectors)
    _, ids = pursue(words, x, (vectors.astype(float) ** 2).sum(-1).reshape(-1), n_words)
    weights, mix = np.zeros(ids.shape), np.zeros_like(x)
    for r, row in enumerate(ids):
        used = row >= 0
        layer = r // vectors.shape[1]
        D = np.stack([words.R[layer] @ lens.unembed[t].astype(np.float32) / words.lengths[layer][t]
                      for t in row[used]]).astype(np.float64)
        weights[r, used] = best_weights(D @ D.T, D @ x[r], np.zeros(used.sum()))
        mix[r] = weights[r, used] @ D
    shape = vectors.shape[:2]
    back = lambda c: np.stack([part @ Q.T for part, Q in zip(c.reshape(*shape, -1), words.Q)])
    return back(mix), back(x), ids.reshape(*shape, -1), weights.reshape(*shape, -1)


def split(lens, trials, at_once=4):
    """Save the parts of every concept vector that a swap needs, and the facts about them."""
    if "(split)" in trials.done:
        return
    chosen = next(r for r in trials.rows if r["id"] == "(choice)")
    normal = {r["category"]: r for r in trials.rows if r["id"].startswith("normal")}
    vectors = concept_vectors(chosen)
    needed = {}                                             # word -> its token as an idea
    for category, target in chosen["items"] + [[SMOKE_CATEGORY, t] for t in normal[SMOKE_CATEGORY]["targets"]]:
        needed[normal[category]["answer"]] = normal[category]["answer token"]
        needed[target] = normal[category]["usable"][target]["idea"]
    names, tokens = list(needed), list(needed.values())
    V = np.stack([vectors[w] for w in names], axis=1)       # [layers, concepts, width]
    J_part, visible, ids, weights, ranks = [], [], [], [], []
    for start in range(0, len(LAYERS), at_once):            # a few layers at a time, to save memory
        layers = LAYERS[start:start + at_once]
        for old, new in zip((J_part, visible, ids, weights), cut(lens, layers, V[start:start + at_once])):
            old.append(new)
        rows = np.concatenate([v @ lens.J(l).T for l, v in zip(layers, V[start:start + at_once])])
        found = token_ranks(lens, rows, tokens).reshape(len(layers), len(names), len(names))
        ranks.append(found[:, np.arange(len(names)), np.arange(len(names))])
        print(f"cut layers {layers[0]} to {layers[-1]}", flush=True)
    J_part, visible, ids, weights, ranks = map(np.concatenate, (J_part, visible, ids, weights, ranks))
    np.savez(folder() / "parts.npz", names=names, vector=V, j_part=J_part.astype(np.float32),
             visible=visible.astype(np.float32))
    trials.add({"id": "(split)", **split_facts(lens, V, J_part, visible, ids, weights, ranks, names, tokens)})


def split_facts(lens, V, J_part, visible, ids, weights, ranks, names, tokens):
    size = lambda x: (x.astype(float) ** 2).sum(-1)
    seen_by_lens = lambda x, i: np.linalg.norm(x[i] @ lens.J(LAYERS[i]).T, axis=-1)
    blind = V - visible
    whole = J_part + (visible - J_part) + blind
    own = np.stack([[lens.concept(l, t) for t in tokens] for l in LAYERS])
    cosine = (J_part * own).sum(-1) / np.maximum(np.sqrt(size(J_part)), 1e-12)
    return {"names": names,
            "sum error": float(np.sqrt(size(whole - V) / size(V)).max()),
            "blind seen": float(max((seen_by_lens(blind, i) / seen_by_lens(V, i)).max() for i in range(len(LAYERS)))),
            "lowest weight": float(weights.min()),
            "share J part": (size(J_part) / size(V)).round(4).tolist(),
            "share visible": (size(visible) / size(V)).round(4).tolist(),
            "own word chosen": (ids == np.array(tokens)[None, :, None]).any(-1).tolist(),
            "cosine to J vector": cosine.round(4).tolist(), "own rank": ranks.tolist()}


# ---- Stage 3: the pushes ----

def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def load_parts():
    """{version: {word: [layers, width]}}"""
    data = np.load(folder() / "parts.npz")
    V, J_part, visible = data["vector"], data["j_part"], data["visible"]
    parts = {"J part": J_part, "visible rest": visible - J_part, "full rest": V - J_part, "concept vector": V}
    return {name: {str(w): x[:, i] for i, w in enumerate(data["names"])} for name, x in parts.items()}


def between(part, answer, target):
    """Length one, from the answer's part towards the target's part: [layers, width]."""
    return unit(unit(part[target]) - unit(part[answer]))


def as_changes(sizes, directions):
    """Signed sizes {layer: [positions]} along one direction per layer."""
    return {l: (sizes[l][:, None] * directions[i]).astype(np.float32) for i, l in enumerate(LAYERS)}


def clamped(lens, changes, tokens, clean, seen):
    """Add the changes, then set the lens amounts of the two words back to those of the normal run.

    seen[layer]: how far the amounts are from normal afterwards, as a share of the largest normal one.
    """
    def make_edit(layer):
        V = np.stack([lens.concept(layer, t) for t in tokens], axis=1)
        V_pinv = np.linalg.pinv(V)
        normal = clean[layer] @ V_pinv.T

        def edit(h, positions):
            new = h + changes[layer]
            new = new + (normal - new @ V_pinv.T) @ V.T
            seen[layer] = float(np.abs(new @ V_pinv.T - normal)[1:].max() / np.abs(normal).max())
            return new
        return edit
    return only_from({layer: make_edit(layer) for layer in changes}, 1)


class Item:
    """One question with one target: its saved normal run and how to measure an edited one."""

    def __init__(self, normal, target):
        self.normal, self.target, self.name = normal, target, f"{normal['category']}/{target}"
        self.tokens = (normal["answer token"], normal["usable"][target]["idea"])
        states = np.load(folder() / f"normal_{normal['category']}.npy")
        self.clean = {l: states[i] for i, l in enumerate(LAYERS)}

    def measure(self, session, edits):
        scores = session.run(self.normal["prompt"], edits=edits).first_logits
        words = self.normal["usable"]
        rise = {w: logprob(scores, words[w]["spoken"]) - words[w]["log p"]
                for w in [self.target, *self.normal["others"][self.target]]}
        own = rise.pop(self.target)
        return {"rank": rank(scores, words[self.target]["spoken"]), "log p change": round(own, 4),
                "others change": round(float(np.mean(list(rise.values()))), 4) if rise else 0.0,
                "says": session.piece(int(np.argmax(scores)))}


def j_vector_run(session, lens, item):
    """The paper's swap. Returns (result, its changes, signed sizes along target minus answer)."""
    changes, answer, target = {}, *item.tokens
    edits = only_from(play.swap_edits(lens, answer, target, LAYERS, item.clean), 1)
    result = item.measure(session, recorded(edits, changes))
    along = {l: unit(lens.concept(l, target) - lens.concept(l, answer)) for l in LAYERS}
    return result, changes, {l: changes[l] @ along[l] for l in LAYERS}, np.stack([along[l] for l in LAYERS])


def version_changes(parts, item, sizes, streams):
    """{version: changes} for all versions but the J vector."""
    answer = item.normal["answer"]
    out = {name: as_changes(sizes, between(part, answer, item.target)) for name, part in parts.items()}
    twin = shuffled_replay(out["J part"], streams, zlib.crc32(item.name.encode()))
    zero = np.zeros_like(out["J part"][LAYERS[0]])
    out["twin"] = {l: edit(zero, np.arange(len(zero))) for l, edit in twin.items()}
    return out


def forecast(lens, changes, word):
    """What the lens alone expects for the target's score at the last prompt word, summed over layers."""
    return round(float(sum(change[-1] @ (word @ lens.J(l)) for l, change in changes.items())), 4)


def off_line(changes, sizes):
    """Length of the part of the swap that lies off the line from answer to target, as a share of the whole."""
    whole = sum(float((c.astype(np.float64) ** 2).sum()) for c in changes.values())
    along = sum(float((s.astype(np.float64) ** 2).sum()) for s in sizes.values())
    return round(float(np.sqrt(max(0.0, 1 - along / whole))), 4)


def cosines_to_j_vector(parts, item, along):
    """How much each version's direction is simply the J vector's: mean cosine over the layers."""
    return {name: round(float((between(part, item.normal["answer"], item.target) * along).sum(-1).mean()), 4)
            for name, part in parts.items()}


def replay_needed(smoke_rows):
    """The switch fixed before the run: do the recorded sizes alone miss the swap's result?"""
    apart = [r["checks"]["replayed swap apart"] for r in smoke_rows if "checks" in r]
    if not apart:
        sys.exit("run push --smoke first")
    return max(apart) > MOST_APART


def push(session, lens, trials, saved, smoke, replayed=False):
    parts, mean_row = load_parts(), mean_word_row(lens)
    normal = {r["category"]: r for r in saved if r["id"].startswith("normal")}
    items = [[SMOKE_CATEGORY, t] for t in normal[SMOKE_CATEGORY]["targets"]] if smoke else next(
        r for r in saved if r["id"] == "(choice)")["items"]
    for category, target in items:
        item, start = Item(normal[category], target), time.time()
        if item.name in trials.done:
            continue
        word = lens.unembed[item.tokens[1]].astype(np.float32) - mean_row
        result, changes, sizes, along = j_vector_run(session, lens, item)
        row = {"id": item.name, "category": category, "target": target, "runs": {"J vector": result},
               "forecast": {"J vector": forecast(lens, changes, word)}, "sizes": {l: s.tolist() for l, s in sizes.items()}}
        row["off the line"], row["cosine"] = off_line(changes, sizes), cosines_to_j_vector(parts, item, along)
        if replayed:
            line = as_changes(sizes, along)
            row["runs"] = {"original swap": result, "J vector": item.measure(session, replay(line))}
            row["forecast"] = {"original swap": row["forecast"]["J vector"], "J vector": forecast(lens, line, word)}
        versions = version_changes(parts, item, sizes, session.n_streams)
        for name, change in versions.items():
            row["runs"][name] = item.measure(session, replay(change))
            row["forecast"][name] = forecast(lens, change, word)
        if smoke:
            row["checks"] = smoke_checks(session, lens, item, result, sizes, along, versions)
        row["seconds"] = round(time.time() - start, 1)
        trials.add(row)
        print(f"{item.name} done ({row['seconds']:.0f}s)")


def smoke_checks(session, lens, item, result, sizes, along, versions):
    """Extra runs for the quick check: the same normal run, the replayed swap, the clamp."""
    again = session.run(item.normal["prompt"])
    spoken = item.normal["usable"][item.target]
    replayed = item.measure(session, replay(as_changes(sizes, along)))
    seen = {}
    item.measure(session, clamped(lens, versions["J part"], item.tokens, item.clean, seen))
    length = lambda change: np.concatenate([np.linalg.norm(change[l], axis=1) for l in LAYERS])
    wanted = np.concatenate([np.abs(sizes[l]) for l in LAYERS])
    return {"normal run apart": abs(logprob(again.first_logits, spoken["spoken"]) - spoken["log p"]),
            "replayed swap apart": abs(replayed["log p change"] - result["log p change"]),
            "lengths apart": float(max(np.abs(length(c) - wanted).max() for c in versions.values()) / wanted.max()),
            "clamp apart": max(seen.values())}


# ---- Stage 4: the clamp ----

def rises(rows, version):
    return np.array([r["runs"][version]["log p change"] - r["runs"][version]["others change"] for r in rows])


def by_category(rows, values):
    """Mean of the values in each category."""
    names = [r["category"] for r in rows]
    return np.array([np.mean([v for v, n in zip(values, names) if n == name]) for name in dict.fromkeys(names)])


def above(rows, first, second):
    """(mean difference of two RISEs over categories, p)"""
    d = by_category(rows, rises(rows, first) - rises(rows, second))
    return float(d.mean()), sign_flip_p(d)


def rests_that_act(rows):
    """The rests whose RISE beats the twin's: only for these is there something to clamp."""
    tests = {name: above(rows, name, "twin") for name in RESTS}
    return [name for name, (difference, p) in tests.items() if difference > 0 and p < 0.05]


def unrelated_item(rows, normal, i):
    """The next item with another category and no word in common: its two words are clamped as a control."""
    words = lambda r: {normal[r["category"]]["answer"], r["target"]}
    for step in range(1, len(rows)):
        other = rows[(i + step) % len(rows)]
        if other["category"] != rows[i]["category"] and not words(other) & words(rows[i]):
            return other
    raise ValueError("no unrelated item")


def clamp(session, lens, trials, saved, clamp_trials, control=False):
    rows = [r for r in trials.rows if "runs" in r]
    if len(rows) < len(next(r for r in saved if r["id"] == "(choice)")["items"]):
        sys.exit("the push stage is not complete")
    acting = rests_that_act(rows)
    if not acting:
        print("clamp not needed: no rest has an effect")
        return
    parts, normal = load_parts(), {r["category"]: r for r in saved if r["id"].startswith("normal")}
    for i, row in enumerate(rows):
        if row["id"] in clamp_trials.done:
            continue
        item = Item(normal[row["category"]], row["target"])
        sizes = {int(l): np.array(s, np.float32) for l, s in row["sizes"].items()}
        other = unrelated_item(rows, normal, i) if control else row
        tokens = Item(normal[other["category"]], other["target"]).tokens
        runs = {}
        for name in acting:
            change = as_changes(sizes, between(parts[name], item.normal["answer"], item.target))
            runs[name] = item.measure(session, clamped(lens, change, tokens, item.clean, {}))
        clamp_trials.add({"id": row["id"], "category": row["category"], "clamped words of": other["id"], "runs": runs})
        print(f"{row['id']} clamped")


# ---- Summary ----

def verdict(rows, own_rank):
    top5 = {v: np.mean([r["runs"][v]["rank"] <= 5 for r in rows]) for v in VERSIONS}
    n_categories = len({r["category"] for r in rows})
    beats = lambda test: test[0] > 0 and test[1] < 0.01
    vector, visible, twin, full = (above(rows, *pair) for pair in (
        ("J vector", "twin"), ("J part", "visible rest"), ("J part", "twin"), ("J part", "full rest")))
    for reason, bad in (("too few items", len(rows) < 16 or n_categories < 8),
                        ("the J vector does not reach the top 5 often enough", top5["J vector"] < 0.6),
                        ("the J vector does not beat the twin", not beats(vector)),
                        ("the concept vectors do not hold their word", own_rank > 100)):
        if bad:
            return f"CANNOT BE JUDGED: {reason}"
    upper = bootstrap_interval(by_category(rows, rises(rows, "visible rest")))[1]
    lines = {"J part in the top 5 in at least 40%": top5["J part"] >= 0.4,
             "both rests in the top 5 in at most 15%": max(top5[r] for r in RESTS) <= 0.15,
             "J part above the visible rest": beats(visible),
             "visible rest at most a third of the J part": upper <= by_category(rows, rises(rows, "J part")).mean() / 3}
    if all(lines.values()):
        return "REPLICATES"
    missed = "; missed: " + ", ".join(name for name, good in lines.items() if not good)
    if beats(visible) and beats(twin):
        return "PARTLY" + missed
    if beats(full) and not beats(visible):
        missed += ("\n  say: the paper's comparison comes out here only because most of the rest lies where the "
                   "lens and the pushes do not reach")
    return "FAILED" + missed


def facts(saved):
    """What the cut looks like. Returns the middle rank of the own word in the best layer."""
    s = next(r for r in saved if r["id"] == "(split)")
    own = np.median(np.array(s["own rank"]), axis=1)
    weak = {name: int(rank) for name, rank in zip(s["names"], np.array(s["own rank"]).min(0)) if rank > 100}
    print("own word never in the lens top 100 (another sense of the word?): " + (str(weak) if weak else "none"))
    print(f"{len(s['names'])} concept vectors. Own word: middle lens rank {own.min():.0f} at layer {LAYERS[own.argmin()]}")
    print("layer    J part  visible rest  blind rest   own word among the 16   cosine J part, J vector")
    for i in range(0, len(LAYERS), 3):
        j, v = np.mean(s["share J part"][i]), np.mean(s["share visible"][i])
        print(f"{LAYERS[i]:>5}{j:>10.1%}{v - j:>14.1%}{1 - v:>12.1%}{np.mean(s['own word chosen'][i]):>24.0%}"
              f"{np.mean(s['cosine to J vector'][i]):>26.2f}")
    return float(own.min())


def summary(rows, saved, clamp_rows, control_rows=()):
    total = len(next(r for r in saved if r["id"] == "(choice)")["items"])
    rows = [r for r in rows if "runs" in r]
    if len(rows) < total:
        print(f"{len(rows)} of {total} items done; nothing is shown before the run is complete")
        return
    own_rank = facts(saved)
    print(f"\n{len(rows)} items, {len({r['category'] for r in rows})} categories")
    print("version          top 5   on top    RISE   (90% interval)     log p(target)   lens forecast")
    for v in VERSIONS + (("original swap",) if "original swap" in rows[0]["runs"] else ()):
        ranks, values = np.array([r["runs"][v]["rank"] for r in rows]), by_category(rows, rises(rows, v))
        low, high = bootstrap_interval(values)
        print(f"{v:<15}{np.mean(ranks <= 5):>7.0%}{np.mean(ranks == 1):>9.0%}{values.mean():>+8.2f}   "
              f"({low:+.2f} to {high:+.2f}){np.mean([r['runs'][v]['log p change'] for r in rows]):>+16.2f}"
              f"{np.mean([r['forecast'][v] for r in rows]):>+16.2f}")
    print("cosine with the J vector direction: " + ", ".join(
        f"{v} {np.mean([r['cosine'][v] for r in rows]):.2f}" for v in rows[0]["cosine"])
          + f"; off the line, original swap: {np.mean([r['off the line'] for r in rows]):.0%}")
    for pair in (("J vector", "twin"), ("J part", "visible rest"), ("J part", "full rest"), ("J part", "twin"),
                 ("visible rest", "twin"), ("full rest", "twin")):
        difference, p = above(rows, *pair)
        print(f"  {pair[0]} beyond {pair[1]}: {difference:+.2f}, p {p:.4f}")
    print("RULE: " + verdict(rows, own_rank))
    clamp_summary(rows, clamp_rows, control_rows)


def clamp_summary(rows, clamp_rows, control_rows=()):
    acting = rests_that_act(rows)
    if not acting:
        print("clamp not needed: no rest has an effect")
        return
    done = {r["id"]: r for r in clamp_rows}
    if any(r["id"] not in done for r in rows):
        print(f"clamp needed for: {', '.join(acting)} (not complete)")
        return
    for name in acting:
        before, after = rises(rows, name), rises([done[r["id"]] for r in rows], name)
        lost = by_category(rows, before - after)
        whole, p = by_category(rows, before).mean(), sign_flip_p(lost)
        works = lost.mean() >= whole / 2 and p < 0.05
        top5 = np.mean([done[r["id"]]["runs"][name]["rank"] <= 5 for r in rows])
        print(f"clamp, {name}: RISE {whole:+.2f} falls by {lost.mean():.2f}, p {p:.4f}, top 5 then {top5:.0%}. "
              + ("It works through the J-space" if works else "Not shown to work through the J-space"))
        control = {r["id"]: r for r in control_rows}
        if all(r["id"] in control for r in rows):
            lost_by_control = by_category(rows, before - rises([control[r["id"]] for r in rows], name))
            more = lost - lost_by_control
            p_more = sign_flip_p(more)
            specific = more.mean() > 0 and p_more < 0.05 and lost_by_control.mean() < whole / 2
            print(f"  two unrelated words clamped: falls by {lost_by_control.mean():.2f}; ours takes away {more.mean():+.2f} more, "
                  f"p {p_more:.4f}. " + ("SPECIFIC" if specific else "NOT SPECIFIC: holding any two words takes it away"))


def smoke_report(rows, saved):
    s = next(r for r in saved if r["id"] == "(split)")
    results = {"parts add up": s["sum error"] < 1e-3, "blind rest is blind": s["blind seen"] < 1e-3,
               "no weight below 0": s["lowest weight"] >= 0}
    print(f"split: error {s['sum error']:.1e}, blind seen {s['blind seen']:.1e}, lowest weight {s['lowest weight']:.3f}")
    print("the full run uses " + ("the REPLAYED push as J vector" if replay_needed(rows) else "the original swap as J vector"))
    limits = {"normal run apart": 0.01, "lengths apart": 1e-3, "clamp apart": 1e-3}
    for r in rows:
        if "checks" in r:
            print(f"{r['id']}: " + ", ".join(f"{k} {v:.1e}" for k, v in r["checks"].items()) + f"  ({r['seconds']}s)")
            results |= {f"{r['id']} {k}": r["checks"][k] < limit for k, limit in limits.items()}
    for name, good in results.items():
        print(f"  {'ok' if good else 'NO'}  {name}")
    return all(results.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("states", "split", "push", "clamp", "clamp-control", "summary"))
    parser.add_argument("--smoke", action="store_true", help="push: the river question only, with checks")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    saved = Trials("concept_parts_qwen4_states")
    trials = Trials("concept_parts_qwen4" + ("_smoke" if args.smoke else ""))
    clamp_trials, control_trials = Trials("concept_parts_qwen4_clamp"), Trials("concept_parts_qwen4_clamp_control")
    preset = play.MODELS["qwen4"]
    if args.stage != "summary":
        lens = play.Lens(preset["pack"])
        if args.stage == "split":
            split(lens, saved)
            return
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
        if args.stage == "states":
            collect(session, saved)
            return
        if args.stage == "push":
            replayed = not args.smoke and replay_needed(Trials("concept_parts_qwen4_smoke").rows)
            push(session, lens, trials, saved.rows, args.smoke, replayed)
        else:
            control = args.stage == "clamp-control"
            clamp(session, lens, trials, saved.rows, control_trials if control else clamp_trials, control)
    if args.smoke:
        sys.exit(0 if smoke_report(trials.rows, saved.rows) else 1)
    summary(trials.rows, saved.rows, clamp_trials.rows, control_trials.rows)


if __name__ == "__main__":
    main()
