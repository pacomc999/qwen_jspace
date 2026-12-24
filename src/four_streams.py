"""What do Qwen 4's four parallel streams each hold? Our own question, the paper has no such finding.

    .venv/Scripts/python src/four_streams.py --part read
    .venv/Scripts/python src/four_streams.py --part write

Exploratory: it never counts in the scorecard.

What the model's source already says: the streams start as four copies of the same word vector, and
every block adds the SAME output to all four, each with its own weight (0 to 2). So they are four mixes
of the same writes, not four separate stores. The model also normalises each stream by itself before a
block reads it, so an edit counts by its size compared with that stream's own length.

PART READ, nothing is edited. The J-lens output is a plain sum of four parts, one per stream:
J h = J1 h1 + J2 h2 + J3 h3 + J4 h4. "Mean" is the layer's mean state over the OTHER questions or texts
(also without questions that have the same hidden word). Readings of each stream:
    on its own         only J_s (h_s - mean_s). Its size does not matter
    dropped            the normal state, but this stream at its mean
Hidden word: all two-step questions with a one-token hidden word that the model gets right. Score =
log2 of the best rank over the question's words (not "Fact"), averaged over the layers 15 to 36.
Next word: 16 WikiText prompts, every fourth position from 16 on. Score = log2 rank of the word that
really follows, averaged over positions and the same layers. Low is good in both.

PART WRITE. Swap the hidden word at double strength, layers 15 to 36, on the scan's confirm half.
Then replay slices of the change that this full swap made:
    full                       the whole swap
    stream s                   only its part in stream s
    stream s, equal share      the same, scaled per layer: every stream is changed by the same share of
                               its OWN length, namely the largest share the full swap has in any stream
    without stream s           the whole swap except stream s (compared with full, no twin)
All but the last have a shuffled twin. Score = change in log p(new answer) - log p(old answer).
Gain = score minus the twin's score.

RULE, fixed before any run (private_notes/session_log.md, "The four streams"), sign-flip tests:
  HOLDS THE WORD   on its own, the stream ranks the question's hidden word better than hidden words of
                   other questions, p < 0.0125
  SPLIT OF ROLES   of two streams, one is better at the hidden word and the other at the next word, each
                   p < 0.01 / 6. Otherwise "no split shown"
  WORKS            stream s as it is beats its twin, p < 0.0125
  MAIN CARRIER     alone it keeps at least half of the full gain, and at equal share it beats each other
                   stream, p < 0.01 each. Only the first: "the lens puts most of the edit there"
  NEEDED           without it at least half of the full gain is lost, p < 0.0125
  Fewer than 15 usable questions: CANNOT BE JUDGED. We speak of "the edit", never of "the word", unless
  the scan's REASONS ON passes for the band.
Added while building: if the full swap does not beat its own twin (p < 0.01), there is no gain to divide,
so MAIN CARRIER and NEEDED cannot be judged.

Every question is saved at once in results/report_tests/; run again to continue, --summary to only
print the totals. A quick try: --limit 3 --tag smoke.
"""

import argparse
import json
import sys
import time
import zlib
from functools import lru_cache

import numpy as np

import play
from experiment_tools import (answer_starts, change_sizes, only_from, recorded, replay, run_to_answer,
                              shuffled_replay, sign_flip_p, word_slices)
from gguf_session import GGUFSession
from prefix_test import load_questions, measured
from report_tests import Trials, one_token
from workspace_layers import CORPUS

STREAMS = (1, 2, 3, 4)
READ_LAYERS, SCORED_FROM = tuple(range(3, 37, 3)), 15
FIRST_PROMPT, N_TEXTS, N_TOKENS, FIRST_POSITION, STEP = 970, 16, 100, 16, 4
N_OTHERS = 10                       # hidden words of other questions, as the comparison
BAND, SCALE, NEW_WORDS, MOST_QUESTIONS, FEWEST = (15, 36), 2, 3, 20, 15
BITS_SET = np.array([bin(byte).count("1") for byte in range(256)], np.uint8)   # used to count fast
OWN_READINGS = ("on its own", "dropped")
TWINNED = ("full",) + tuple(f"stream {s}" for s in STREAMS) + tuple(f"stream {s}, equal share" for s in STREAMS)
LEFT_OUT = tuple(f"without stream {s}" for s in STREAMS)


def split(h):
    """[rows, 4 x width] -> [rows, 4, width]: one part per stream."""
    return h.reshape(len(h), len(STREAMS), -1)


# ---- Part read, step 1: the states (the only step that needs the model) ----

def stream_lengths(residuals, positions):
    """Typical length of each stream per layer, and of what each layer adds to it: [layers, 4]."""
    layers = [l for l in sorted(residuals) if len(residuals[l]) > positions[-1]]
    size = lambda h: np.linalg.norm(split(h), axis=2).mean(0)
    lengths = [size(residuals[l][positions]) for l in layers]
    added = [size(residuals[l][positions] - residuals[l - 1][positions]) for l in layers[1:]]
    return {"layers": layers, "length": np.round(lengths, 2).tolist(), "added": np.round(added, 2).tolist()}


def collect_question(session, question, number, file):
    """Run one question and keep its states. Returns the row for the results file."""
    row = {"id": f"states {question['name']}", "kind": "question", "file": file.name, "place": number}
    hidden = one_token(session, " " + question["intermediate"])
    if hidden is None:
        return {**row, "skip": "the hidden word is not one token"}
    prompt, run = run_to_answer(session, question["prompt"].rstrip(), 1)
    row.update(prompt=prompt, hidden=hidden, text=run.text)
    if int(np.argmax(run.first_logits)) not in answer_starts(session, question["answer"]):
        return {**row, "skip": "not right"}
    np.savez(file, states=np.stack([run.residuals[l][1:] for l in READ_LAYERS]).astype(np.float32))
    return row


def collect_text(session, number, file):
    """Run one WikiText prompt; keep the states at some positions and the words that follow them."""
    line = CORPUS.read_text(encoding="utf-8").splitlines()[number]
    tokens = session.tokenize(json.loads(line)["text"])[:N_TOKENS]
    positions = list(range(FIRST_POSITION, len(tokens) - 1, STEP))
    residuals = session.run(tokens).residuals
    np.savez(file, states=np.stack([residuals[l][positions] for l in READ_LAYERS]).astype(np.float32))
    return {"id": f"states text {number}", "kind": "text", "file": file.name,
            "next words": [int(tokens[p + 1]) for p in positions], "streams": stream_lengths(residuals, positions)}


def collect_all(open_model, trials, folder, limit):
    """All states, one file per question or text. Opens the model only if something is missing."""
    questions, texts = load_questions(), range(FIRST_PROMPT, FIRST_PROMPT + min(N_TEXTS, limit or N_TEXTS))
    if "(all states)" in trials.done:
        return
    session = open_model()
    for number, question in enumerate(questions):
        if limit and sum(r.get("kind") == "question" and "skip" not in r for r in trials.rows) >= limit:
            break
        if f"states {question['name']}" not in trials.done:
            row = collect_question(session, question, number, folder / f"question_{number}.npz")
            trials.add(row)
            print(f"states {number + 1:>3} of {len(questions)} {question['name']:<34} {row.get('skip', 'kept')}")
    for number in texts:
        if f"states text {number}" not in trials.done:
            trials.add(collect_text(session, number, folder / f"text_{number}.npz"))
            print(f"states of text {number}")
    trials.add({"id": "(all states)"})
    session.close()


# ---- Part read, step 2: the readings ----

def lens_readings(lens, states, mean):
    """({reading: rows [layers x positions, d]}, each stream's part in the lens output per layer)."""
    rows, parts = {}, []
    for layer, h, middle in zip(READ_LAYERS, states, mean):
        blocks = split(lens.J(layer))                                          # [d, 4, width]
        moved = split(h - middle)                                              # h without its mean
        own = np.stack([moved[:, i] @ blocks[:, i].T for i in range(4)])       # [4, positions, d]
        base = np.repeat((lens.J(layer) @ middle)[None], len(h), axis=0)       # all four at their mean
        out = {"all four": base + own.sum(0), "all four at their mean": base}
        for i, s in enumerate(STREAMS):
            out[f"stream {s}, on its own"] = own[i]
            out[f"stream {s}, dropped"] = base + own.sum(0) - own[i]
        for name, x in out.items():
            rows.setdefault(name, []).append(x.astype(np.float32))
        # how much of the output's squared length comes from each stream; the four add up to 1, and
        # a stream that works against the others gets a number below 0
        total = own.sum(0)
        parts.append([float((part * total).sum() / max((total * total).sum(), 1e-12)) for part in own])
    return {name: np.concatenate(x) for name, x in rows.items()}, parts


def ranks_of(lens, rows, targets):
    """Rank of each row's own target words, 1 = top word. targets: word ids [rows, k]."""
    wanted = np.stack([np.einsum("ij,ij->i", rows, lens.unembed[t].astype(np.float32)) for t in targets.T], axis=1)
    # the margin stops rounding from ranking a word above itself; it follows the row's size,
    # because the parts of small streams have small scores
    limit = wanted + 1e-5 * np.linalg.norm(rows, axis=1, keepdims=True)
    better = np.zeros(wanted.shape, int)
    for _, scores in word_slices(lens, rows):
        for j in range(wanted.shape[1]):
            # packed into bits and counted per byte: several times faster than a plain sum
            better[:, j] += BITS_SET[np.packbits(scores > limit[:, [j]], axis=1)].sum(1, dtype=np.uint16)
    return better + 1


def read_item(lens, item, states, mean, others):
    """One question or text: log2 ranks per reading and layer."""
    rows, parts = lens_readings(lens, states, mean)
    n_positions = states.shape[1]
    all_rows = np.concatenate(list(rows.values()))
    if item["kind"] == "question":
        targets = np.tile([item["hidden"], *others], (len(all_rows), 1))
    else:
        targets = np.tile(item["next words"], len(all_rows) // n_positions)[:, None]
    logs = np.log2(ranks_of(lens, all_rows, targets)).reshape(len(rows), len(READ_LAYERS), n_positions, -1)
    # question: its best word position. text: the mean over positions
    logs = logs.min(2) if item["kind"] == "question" else logs.mean(2)
    out = {"id": item["id"].replace("states", "ranks", 1), "kind": item["kind"], "others": others,
           "part of the output": np.round(parts, 4).tolist(),
           "log2 rank": {name: np.round(x[:, 0], 3).tolist() for name, x in zip(rows, logs)}}
    if others:
        out["log2 rank of others"] = {name: np.round(x[:, 1:].mean(1), 3).tolist() for name, x in zip(rows, logs)}
    return out


def read_all(open_model, lens, args, trials):
    trials.check_settings({"part": "read", "model": args.model, "layers": READ_LAYERS, "limit": args.limit,
                           "first prompt": FIRST_PROMPT, "texts": N_TEXTS, "others": N_OTHERS,
                           "n_ctx": args.n_ctx, "repack": False})
    folder = trials.path.with_suffix("")
    folder.mkdir(exist_ok=True)
    collect_all(open_model, trials, folder, args.limit)
    print("all states are there, the model is not needed any more")

    items = [r for r in trials.rows if r["id"].startswith("states") and "skip" not in r]
    load = lambda item: np.load(folder / item["file"])["states"]
    means = {item["id"]: load(item).mean(1) for item in items}               # [layers, 4 x width] each
    hidden_words = sorted({item["hidden"] for item in items if item["kind"] == "question"})
    for count, item in enumerate(items, 1):
        if item["id"].replace("states", "ranks", 1) in trials.done:
            continue
        start = time.time()
        # the mean comes from other questions (or texts), without those with the same hidden word
        same_kind = [i for i in items if i["kind"] == item["kind"] and i["id"] != item["id"]]
        used = [i for i in same_kind if item["kind"] == "text" or i["hidden"] != item["hidden"]]
        mean = np.mean([means[i["id"]] for i in used], axis=0)
        others = []
        if item["kind"] == "question":
            pool = [w for w in hidden_words if w != item["hidden"]]
            pick = np.random.default_rng(zlib.crc32(item["id"].encode()))
            others = sorted(int(w) for w in pick.choice(pool, min(N_OTHERS, len(pool)), replace=False))
        row = read_item(lens, item, load(item), mean, others)
        row["seconds"] = round(time.time() - start, 1)
        trials.add(row)
        print(f"ranks {count:>3} of {len(items)} {item['id'][7:]:<34} ({row['seconds']:.0f}s)")


# ---- Part read: totals and the rule ----

def layer_score(row, reading, key="log2 rank"):
    """Mean log2 rank over the scored layers."""
    return float(np.mean([x for l, x in zip(READ_LAYERS, row[key][reading]) if l >= SCORED_FROM]))


def read_rule(questions, texts):
    """(streams that hold the word, {stream: (own, others, p)}, pairs with a split of roles)."""
    column = lambda rows, s, key="log2 rank": np.array([layer_score(r, f"stream {s}, on its own", key) for r in rows])
    hidden = {s: column(questions, s) for s in STREAMS}
    others = {s: column(questions, s, "log2 rank of others") for s in STREAMS}
    following = {s: column(texts, s) for s in STREAMS}
    tests = {s: (hidden[s].mean(), others[s].mean(), sign_flip_p(hidden[s] - others[s])) for s in STREAMS}
    holds = [s for s in STREAMS if tests[s][0] < tests[s][1] and tests[s][2] < 0.0125]

    better = lambda scores, a, b: scores[a].mean() < scores[b].mean() and sign_flip_p(scores[a] - scores[b]) < 0.01 / 6
    splits = [(a, b) for a in STREAMS for b in STREAMS if a != b and better(hidden, a, b) and better(following, b, a)]
    return holds, tests, splits


def print_streams(texts, ranks):
    """Length of every stream, what the layers add, and its part in the lens output."""
    streams = [t["streams"] for t in texts]
    layers = streams[0]["layers"]
    length, added = (np.mean([s[k] for s in streams], axis=0) for k in ("length", "added"))
    parts = np.mean([r["part of the output"] for r in ranks if r["kind"] == "text"], axis=0)
    print("\nper stream 1 to 4 (WikiText): mean length | length one layer adds | share of h squared | part of the "
          "lens output, mean state taken away (adds up to 1)")
    for i, layer in enumerate(READ_LAYERS):
        at = layers.index(layer)
        share = length[at] ** 2 / (length[at] ** 2).sum()
        print(f"  layer {layer:>2} " + " |".join("".join(f"{x:>{w}}" for x in block) for block, w in (
            ([f"{x:.1f}" for x in length[at]], 8), ([f"{x:.1f}" for x in added[at - 1]], 8),
            ([f"{x:.0%}" for x in share], 6), ([f"{x:.0%}" for x in parts[i]], 6))))


def read_summary(rows):
    ranks = [r for r in rows if r["id"].startswith("ranks")]
    questions, texts = ([r for r in ranks if r["kind"] == k] for k in ("question", "text"))
    states = [r for r in rows if r["id"].startswith("states")]
    skips = [r["skip"] for r in states if "skip" in r]
    print(f"\n{len(questions)} questions and {len(texts)} texts read; questions skipped: "
          + (", ".join(f"{skips.count(s)} {s}" for s in dict.fromkeys(skips)) or "none"))
    if not questions or not texts:
        return
    print_streams([r for r in states if r["kind"] == "text"], ranks)

    print(f"\nmean log2 rank, layers {SCORED_FROM} to 36 (0 = always the top word)"
          f"\n{'reading':<29}{'hidden word':>13}{'others':>9}{'next word':>12}")
    names = ["all four", "all four at their mean"] + [f"stream {s}, {k}" for k in OWN_READINGS for s in STREAMS]
    for name in names:
        print(f"{name:<29}{np.mean([layer_score(r, name) for r in questions]):>13.2f}"
              f"{np.mean([layer_score(r, name, 'log2 rank of others') for r in questions]):>9.2f}"
              f"{np.mean([layer_score(r, name) for r in texts]):>12.2f}")
    for what, group in (("hidden word", questions), ("next word", texts)):
        print(f"\n{what} by layer, log2 rank: all four, then streams 1 to 4 on their own")
        table = [np.mean([r["log2 rank"][n] for r in group], axis=0) for n in ["all four"] + names[2:6]]
        for i, layer in enumerate(READ_LAYERS):
            print(f"  layer {layer:>2}" + "".join(f"{column[i]:>8.2f}" for column in table))

    # --- The rule ---
    finished = any(r["id"] == "(all states)" for r in rows) and len(ranks) == len(states) - len(skips)
    note = "" if finished else "  (not final: ranks are missing)"
    if len(questions) < FEWEST or len(texts) < N_TEXTS:
        print("\nRULE: CANNOT BE JUDGED, too few questions or texts" + note)
        return
    holds, tests, splits = read_rule(questions, texts)
    print()
    for s, (own, other, p) in tests.items():
        print(f"  stream {s} on its own: hidden word {own:.2f}, other hidden words {other:.2f}, p {p:.4f}")
    print(f"RULE: HOLDS THE WORD: {', '.join(f'stream {s}' for s in holds) or 'no stream'}" + note)
    if len(holds) == len(STREAMS):
        print("  All four hold it. The model's design makes that likely: every block writes the same to all streams.")
    print("RULE: " + ("SPLIT OF ROLES: " + ", ".join(f"stream {a} better at the hidden word, stream {b} at the next word"
                                                     for a, b in splits) if splits else "no split of roles shown") + note)


# ---- Part write: one question ----

def only_streams(changes, kept):
    """The change in some streams only, zero in the others."""
    mask = np.array([s in kept for s in STREAMS], np.float32)[None, :, None]
    return {l: (split(c) * mask).reshape(c.shape) for l, c in changes.items()}


def shares_of_own_length(changes, normal):
    """{layer: [4]}: length of the change in each stream, as a share of that stream's own length.

    normal: the states of the unedited run. The first word is left out, as it is never edited.
    """
    size = lambda h: np.linalg.norm(split(h[1:]), axis=(0, 2))
    return {l: size(c) / np.maximum(size(normal[l]), 1e-12) for l, c in changes.items()}


def equal_share(changes, shares, stream):
    """One stream's slice, scaled per layer to the largest share that any stream has there."""
    return {l: c * np.float32(shares[l].max() / max(shares[l][stream - 1], 1e-12))
            for l, c in only_streams(changes, (stream,)).items()}


def ask(session, lens, question, number, layers):
    row = {"id": question["name"], "place": number}
    src, dst = (one_token(session, " " + question[k]) for k in ("intermediate", "swap_to"))
    if src is None or dst is None:
        return {**row, "skip": "a swap word is not one token"}
    old, new = (answer_starts(session, question[k]) for k in ("answer", "swap_answer"))
    if set(old) & set(new):
        return {**row, "skip": "old and new answer start with the same token"}
    prompt, clean = run_to_answer(session, question["prompt"].rstrip(), NEW_WORDS)
    row.update(prompt=prompt, clean=measured(session, clean, new, old))
    if int(np.argmax(clean.first_logits)) not in old:
        return {**row, "skip": "not right without an edit"}
    seed, versions = zlib.crc32(question["name"].encode()), {}

    def run(name, edits):
        """Run one version, keep its answers and sizes. Returns the change it made."""
        changes = {}
        result = session.run(prompt, NEW_WORDS, edits=recorded(edits, changes), edit_new_tokens=False)
        shares = shares_of_own_length(changes, clean.residuals)
        versions[name] = {**measured(session, result, new, old), "change": change_sizes(changes),
                          "share per stream": {str(l): np.round(s, 4).tolist() for l, s in shares.items()}}
        return changes

    def run_with_twin(name, edits):
        changes = run(name, edits)
        run(f"{name}, shuffled", shuffled_replay(changes, session.n_streams, seed))
        return changes

    full = run_with_twin("full", only_from(play.swap_edits(lens, src, dst, layers, clean.residuals, SCALE), 1))
    shares = shares_of_own_length(full, clean.residuals)
    for s in STREAMS:
        run_with_twin(f"stream {s}", replay(only_streams(full, (s,))))
        run_with_twin(f"stream {s}, equal share", replay(equal_share(full, shares, s)))
        run(f"without stream {s}", replay(only_streams(full, set(STREAMS) - {s})))
    return {**row, "versions": versions}


def write_all(open_model, lens, args, trials):
    layers = [l for l in lens.layers if BAND[0] <= l <= BAND[1]]
    trials.check_settings({"part": "write", "model": args.model, "layers": layers, "scale": SCALE,
                           "most questions": MOST_QUESTIONS, "n_ctx": args.n_ctx, "repack": False})
    lens.concept = lru_cache(maxsize=1000)(lens.concept)
    session, most = open_model(), min(MOST_QUESTIONS, args.limit or MOST_QUESTIONS)
    for number, question in enumerate(load_questions()):
        if number % 2 == 0:                 # the scan's choosing half
            continue
        if sum("versions" in r for r in trials.rows) >= most:
            break
        if question["name"] in trials.done:
            continue
        start = time.time()
        row = ask(session, lens, question, number, layers)
        row["seconds"] = round(time.time() - start, 1)
        trials.add(row)
        note = row.get("skip") or "gain " + ", ".join(f"{k} {gain([row], k)[0]:+.1f}" for k in TWINNED[:5])
        print(f"{number:>3} {question['name']:<34} {note}  ({row['seconds']:.0f}s)")
    session.close()


# ---- Part write: totals and the rule ----

def score(row, version):
    """Change in log p(new) - log p(old) against the normal run."""
    gap = lambda run: run["log p new"] - run["log p old"]
    return gap(row["versions"][version]) - gap(row["clean"])


def gain(rows, kind):
    return np.array([score(r, kind) - score(r, f"{kind}, shuffled") for r in rows])


def write_rule(rows):
    """{stream: {"works", "carrier", "needed": wording, and the numbers behind them}}."""
    full = gain(rows, "full")
    full_works = full.mean() > 0 and sign_flip_p(full) < 0.01
    equal = {s: gain(rows, f"stream {s}, equal share") for s in STREAMS}
    results = {}
    for s in STREAMS:
        alone = gain(rows, f"stream {s}")
        lost = np.array([score(r, "full") - score(r, f"without stream {s}") for r in rows])
        beaten = [o for o in STREAMS if o != s and equal[s].mean() > equal[o].mean()
                  and sign_flip_p(equal[s] - equal[o]) < 0.01]
        p_alone, p_lost = sign_flip_p(alone), sign_flip_p(lost)
        half = alone.mean() >= full.mean() / 2
        carrier = "MAIN CARRIER" if half and len(beaten) == 3 else \
            "the lens puts most of the edit there" if half else "no"
        needed = "NEEDED" if lost.mean() >= full.mean() / 2 and p_lost < 0.0125 else "not shown"
        results[s] = {"works": "WORKS" if alone.mean() > 0 and p_alone < 0.0125 else "not shown",
                      "carrier": carrier if full_works else "cannot be judged",
                      "needed": needed if full_works else "cannot be judged",
                      "alone": alone.mean(), "p alone": p_alone, "beats": beaten, "lost": lost.mean(), "p lost": p_lost}
    return full.mean(), full_works, results


def write_summary(rows):
    used = [r for r in rows if "versions" in r]
    skips = [r["skip"] for r in rows if "skip" in r]
    print(f"\n{len(used)} questions counted; skipped: "
          + (", ".join(f"{skips.count(s)} {s}" for s in dict.fromkeys(skips)) or "none"))
    if not used:
        return
    size = lambda version: np.median([np.linalg.norm(list(r["versions"][version]["change"].values())) for r in used])
    print(f"\n{'version':<25}{'score':>8}{'twin':>8}{'gain':>8}{'new on top':>12}{'twin':>7}{'size':>8}{'gain per 100 of size':>22}")
    for version in TWINNED + LEFT_OUT:
        top = lambda v: np.mean([r["versions"][v]["new on top"] for r in used])
        line = f"{version:<25}{np.mean([score(r, version) for r in used]):>+8.2f}"
        if version in TWINNED:
            twin, mean_gain = f"{version}, shuffled", gain(used, version).mean()
            print(line + f"{np.mean([score(r, twin) for r in used]):>+8.2f}{mean_gain:>+8.2f}{top(version):>12.0%}"
                  f"{top(twin):>7.0%}{size(version):>8.1f}{100 * mean_gain / max(size(version), 1e-9):>+22.2f}")
        else:
            print(line + f"{'':>16}{top(version):>12.0%}{'':>7}{size(version):>8.1f}")

    print("\nlength of the full swap's change as a share of each stream's own length, streams 1 to 4 (median)")
    for layer in used[0]["versions"]["full"]["share per stream"]:
        middle = np.median([r["versions"]["full"]["share per stream"][layer] for r in used], axis=0)
        print(f"  layer {layer:>2}" + "".join(f"{x:>8.1%}" for x in middle))

    # how much "equal share" had to stretch each slice: far above 10, its result says little
    share = lambda r, version, s: np.array([x[s - 1] for x in r["versions"][version]["share per stream"].values()])
    print("equal share made each slice longer by a factor of (median): " + ", ".join(
        f"stream {s} x{np.median([share(r, f'stream {s}, equal share', s) / np.maximum(share(r, f'stream {s}', s), 1e-9) for r in used]):.1f}"
        for s in STREAMS))

    # --- The rule ---
    finished = len(used) >= MOST_QUESTIONS or len(used) + len(skips) == len(load_questions()) // 2
    note = "" if finished else "  (not final: questions are missing)"
    if len(used) < FEWEST:
        print(f"\nRULE: CANNOT BE JUDGED, only {len(used)} usable questions" + note)
        return
    full, full_works, results = write_rule(used)
    print(f"\nfull swap: gain {full:+.2f}, " + ("beats its twin" if full_works else "does NOT beat its twin"))
    for s, r in results.items():
        print(f"RULE stream {s}: works: {r['works']} (gain {r['alone']:+.2f}, p {r['p alone']:.4f}); main carrier: "
              f"{r['carrier']} (at equal share beats {r['beats'] or 'none'}); needed: {r['needed']} "
              f"(lost without it {r['lost']:+.2f}, p {r['p lost']:.4f})" + note)
        if r["carrier"] == "MAIN CARRIER" and r["needed"] != "NEEDED":
            print("  a main carrier that is not shown to be needed: the others may be able to stand in for it")


# ---- Start ----

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=["read", "write"], required=True)
    parser.add_argument("--model", choices=["qwen4"], default="qwen4")
    parser.add_argument("--limit", type=int, help="only this many questions and texts (a quick try, needs --tag)")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--tag", default="", help="extra name for the results file")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    if args.limit and not args.tag:
        parser.error("--limit needs its own --tag: the means would come from too few questions")
    if args.limit and args.limit < 2:
        parser.error("--limit must be 2 or more: the mean comes from the other questions")
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials = Trials(f"four_streams_{args.part}_{args.model}" + (f"_{args.tag}" if args.tag else ""))
    if not args.summary:
        preset = play.MODELS[args.model]
        open_model = lambda: GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
        {"read": read_all, "write": write_all}[args.part](open_model, play.Lens(preset["pack"]), args, trials)
    {"read": read_summary, "write": write_summary}[args.part](trials.rows)


if __name__ == "__main__":
    main()
