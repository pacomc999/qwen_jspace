"""Trim control: what does taking out the answer part really take out?

    .venv/Scripts/python src/trim_control.py --model qwen4

In the layer scan most of a swap's effect was gone once the answer part was taken out of its change,
although that part is small. Two questions about this:
  1. Would taking out ANY related part of the same length do the same harm?
  2. Does the answer part push straight at the output, or does it work through the later layers?

Exploratory: designed after the scan's confirm rows were seen, on the same questions.
Questions and settings: the scan's usable confirm questions, double strength, prompt only, never the
first token, no neutral text. Layers 15 to 36 decide, 28 to 35 are reported beside them.
Versions, all made from the real swap's recorded change and replayed:
    real             the swap itself
    answer removed   (A) without its part along the J-lens directions of both answers, as in the scan
    related removed  (R) without a part of exactly the same length per layer, along RELATED words.
                     The answers' directions are first taken out of those words' directions, so the
                     answer part of the change stays whole
    logit removed    (L) without its part along the LOGIT lens directions of both answers, the path that
                     skips the later layers. Only if two halves of the prompts behind those directions
                     agree (median cosine 0.9 or more)
Related words: for each swap word the 20 tokens (a space, then 3 letters or more) whose J directions at
layer 24 are closest to it. Left out: the swap words, the answers, and words that share their first 4
letters with one of them. If the related part is shorter than the answer part, more words are used, up
to 60 per swap word; if that is still too short, the part is made longer, and we report how often.

Score = change in log p(new answer) - log p(old answer).
E = score minus the score of the real swap's shuffled twin (taken from the scan's rows).

RULE, fixed before any run of it (private_notes/session_log.md, "Trim control"), per range:
  TRIMMING IS SPECIFIC   R keeps at least two thirds of E(real) and beats A (paired sign-flip, p < 0.01)
  TRIMMING ITSELF HURTS  R keeps half of E(real) or less: "a cut of this length into the word itself
                         hurts as well, so the answer removed tests cannot tell the answer from the
                         word". Then no "answer removed" result of any test may count against reasoning
                         (many related words are the swap word itself in another language)
  DIRECT PUSH            L keeps half of E(real) or less. If L's part is longer than A's (median), we add
                         "but it cut more than the answer part did"
  THROUGH LATER LAYERS   L keeps at least two thirds of E(real) and beats A (p < 0.01)
  Otherwise open. Fewer than 15 questions: CANNOT BE JUDGED.
"Swap left" in the table: how much of the swap's change is left along its own direction, 100% for real.
The normal run, real and A must match the scan's rows within 0.01.

Every question is saved at once in results/report_tests/; run again to continue, --summary to
only print the totals.
"""

import argparse
import re
import sys
import time

import numpy as np

import play
import swap_layer_scan as scan
from experiment_tools import (answer_starts, change_sizes, logit_directions, only_from, recorded, replay, sign_flip_p,
                              span_of_words, without_words)
from gguf_session import GGUFSession
from j_against_logit import agreement, collect_states
from prefix_test import load_questions, measured
from report_tests import Trials, one_token
from where_it_acts import compare_with_scan

RANGES = {scan.BAND: scan.RANGES[scan.BAND], "28-35": scan.RANGES["28-35"]}
A, R, L = "answer removed", "related removed", "logit removed"
RELATED_LAYER, FEWEST_WORDS, MOST_WORDS, STEP = 24, 20, 60, 10
CANDIDATES = 500                        # closest words looked at per swap word, before leaving words out
WORD = re.compile(r" [^\W\d_]{3,}")     # a space, then 3 letters or more
HURTS = ("TRIMMING ITSELF HURTS: a cut of this length into the word itself hurts as well, so the answer "
         "removed tests cannot tell the answer from the word")
PROMPTS_FOR_LOGIT, LEAST_AGREEMENT = 8, 0.9


# ---- Related words ----

def closest_words(session, lens, tokens, size=1024):
    """{token: its closest word tokens, best first, as (id, cosine)}, by the J directions at one layer.

    One walk through the word matrix in small slices, for all swap words together.
    """
    tokens = sorted(set(tokens))
    J, n_words = lens.J(RELATED_LAYER), lens.unembed.shape[0]
    between = J @ J.T                   # word a @ between @ word b = product of their two directions
    is_word = np.array([bool(WORD.fullmatch(session.piece(t))) for t in range(n_words)])
    wanted = lens.unembed[tokens].astype(np.float32)
    wanted /= np.sqrt(((wanted @ between) * wanted).sum(1, keepdims=True))
    cosines = np.empty((n_words, len(tokens)), np.float32)
    for start in range(0, n_words, size):
        words = lens.unembed[start:start + size].astype(np.float32)
        moved = words @ between
        length = np.sqrt(np.maximum((moved * words).sum(1, keepdims=True), 1e-12))
        cosines[start:start + size] = moved @ wanted.T / length
    cosines[~is_word] = -np.inf
    best = np.argsort(-cosines, axis=0)[:CANDIDATES]
    return {t: [(int(i), float(cosines[i, k])) for i in best[:, k] if np.isfinite(cosines[i, k])]
            for k, t in enumerate(tokens)}


def shares_start(word, own_words):
    """Do the first 4 letters agree with one of our own words? (" Italian" and " Italy" do)"""
    word = word.strip().lower()
    return any(word.startswith(own[:4]) or own.startswith(word[:4]) for own in own_words)


def own_words_of(session, question, answers):
    """All words a related word may not look like: swap words and answers, in every spelling."""
    texts = [question[k] for k in ("intermediate", "swap_to", "answer", "swap_answer")]
    texts += [session.piece(t) for t in answers]
    return {w.lower() for text in texts for w in re.findall(r"[^\W\d_]{3,}", text)}


def related_words(session, question, closest, token, answers):
    """Up to 60 related words of one swap word: [(id, cosine)], closest first."""
    own = own_words_of(session, question, answers)
    return [(i, c) for i, c in closest[token] if not shares_start(session.piece(i), own)][:MOST_WORDS]


# ---- Taking a part out ----

class ExactDirections:
    """J directions of a few words, worked out exactly as in Lens.concept, but reading J once per layer.

    Exactly matters: a difference of 0.0000001 in a direction grows from layer to layer, and at the end
    log p can differ by 0.4. Then a run is no longer the same run as in the scan.
    """

    def __init__(self, lens, layers, tokens):
        self.table = {}
        for layer in layers:
            across = lens.J(layer).T
            for token in sorted(set(tokens)):
                direction = across @ lens.unembed[token].astype(np.float32)
                self.table[layer, token] = direction / np.linalg.norm(direction)

    def concept(self, layer, token):
        return self.table[layer, token]


class LogitTable:
    """Logit lens directions of a few words, all words of a layer at once because that is much faster."""

    def __init__(self, lens, states, tokens):
        tokens = sorted(set(tokens))
        self.table = {(layer, t): d for layer, h in states.items()
                      for t, d in zip(tokens, logit_directions(lens, h, tokens))}

    def concept(self, layer, token):
        return self.table[layer, token]


def without_related(lens, words, changes, taken_out, related, answers):
    """R: (the trimmed change, {layer: [words used per swap word, factor on the related part]}).

    words: the J directions of the answers. taken_out: {layer: length of the part that A took out}.
    related: one list of token ids per swap word.
    """
    trimmed, notes = {}, {}
    for layer, change in changes.items():
        # --- Directions of the related words, without anything the answers' directions span ---
        J, answer_base = lens.J(layer), span_of_words([words], layer, answers).astype(np.float64)
        directions = [lens.unembed[ids].astype(np.float32) @ J for ids in related]
        directions = [(d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float64) for d in directions]
        directions = [d - (d @ answer_base) @ answer_base.T for d in directions]

        # --- The change's part along them; more words while it is shorter than the answer part ---
        for count in range(FEWEST_WORDS, MOST_WORDS + 1, STEP):
            some = np.concatenate([d[:count] for d in directions])
            _, strength, base = np.linalg.svd(some, full_matrices=False)
            base = base[strength > 1e-6 * strength[0]]
            part = (change @ base.T) @ base
            length = np.linalg.norm(part)
            if length >= taken_out[layer]:
                break
        factor = taken_out[layer] / max(length, 1e-12)
        trimmed[layer] = (change - factor * part).astype(np.float32)
        notes[str(layer)] = [count, round(float(factor), 4)]
    return trimmed, notes


def swap_left(trimmed, real):
    """How much of the real change is left along its own direction, over all layers (1 = all of it)."""
    along = sum(float((trimmed[l] * real[l]).sum(dtype=np.float64)) for l in real)
    return along / sum(float((real[l] ** 2).sum(dtype=np.float64)) for l in real)


# ---- One question ----

def ask(session, lens, states, question, scan_row, closest):
    """states: {layer: h of the WikiText prompts} for the logit directions, or None if they are not settled."""
    src, dst = (one_token(session, " " + question[k]) for k in ("intermediate", "swap_to"))
    old, new = (answer_starts(session, question[k]) for k in ("answer", "swap_answer"))
    answers = old + new
    prompt = scan_row["prompt"]
    clean = session.run(prompt, scan.NEW_WORDS)
    related = [related_words(session, question, closest, token, answers) for token in (src, dst)]
    row = {"id": question["name"], "half": "confirm", "place": scan_row["place"], "prompt": prompt,
           "clean": measured(session, clean, new, old), "ranges": {},
           "related words": {session.piece(t): [[session.piece(i), round(c, 3)] for i, c in listed]
                             for t, listed in zip((src, dst), related)}}
    related = [[i for i, _ in listed] for listed in related]

    # --- All directions of this question, prepared together ---
    words = ExactDirections(lens, band_layers(lens), [src, dst, *answers])
    logit = LogitTable(lens, states, answers) if states else None

    for name, (start, end) in RANGES.items():
        real, out = {}, {}

        def run(version, edits, changes):
            """Run one version and save it. changes: what it adds to h (filled in for the real swap)."""
            result = session.run(prompt, scan.NEW_WORDS, edits=edits, edit_new_tokens=False)
            out[version] = {**measured(session, result, new, old), "change": change_sizes(changes),
                            "taken out": change_sizes({l: real[l] - changes[l] for l in changes}),
                            "swap left": round(swap_left(changes, real), 4)}

        swap = play.swap_edits(words, src, dst, list(range(start, end + 1)), clean.residuals, scan.SCALE)
        run("real", recorded(only_from(swap, 1), real), real)
        trimmed = without_words(words, real, answers)
        run(A, replay(trimmed), trimmed)
        lengths = {l: float(np.linalg.norm(real[l] - trimmed[l])) for l in real}
        trimmed, notes = without_related(lens, words, real, lengths, related, answers)
        run(R, replay(trimmed), trimmed)
        out[R]["words and factor"] = notes
        if logit:
            trimmed = without_words(logit, real, answers)
            run(L, replay(trimmed), trimmed)
        row["ranges"][name] = out
    return row


# ---- Running ----

def scan_questions(scan_rows):
    """The scan's usable confirm rows. All 45 must be there."""
    if sum(r.get("half") == "confirm" for r in scan_rows) != 45:
        sys.exit("the layer scan is not complete, so there are no rows to compare with")
    return scan.used_rows(scan_rows, "confirm")


def band_layers(lens):
    """All layers that any range edits (28 to 35 lie inside the band)."""
    start, end = RANGES[scan.BAND]
    return [l for l in lens.layers if start <= l <= end]


def settled_states(session, lens, trials, answers):
    """h of the WikiText prompts for the logit directions, or None if two halves of the prompts disagree."""
    states, half = collect_states(session, band_layers(lens), PROMPTS_FOR_LOGIT, trials.path.with_suffix("") / "states.npz")
    if "(directions)" not in trials.done:
        cosines = agreement(lens, states, half, answers[:20])
        trials.add({"id": "(directions)", "median cosine of two halves": round(float(np.median(cosines)), 4),
                    "lowest": round(float(cosines.min()), 4)})
    cosine = next(r for r in trials.rows if r["id"] == "(directions)")["median cosine of two halves"]
    settled = cosine >= LEAST_AGREEMENT
    print(f"logit directions from two halves of the prompts: median cosine {cosine}"
          + ("" if settled else ", below 0.9: 'logit removed' is left out"))
    return states if settled else None


def run_all(session, lens, args, trials, scan_rows):
    trials.check_settings({"model": args.model, "ranges": RANGES, "scale": scan.SCALE, "new words": scan.NEW_WORDS,
                           "related layer": RELATED_LAYER, "words": [FEWEST_WORDS, MOST_WORDS, STEP],
                           "prompts for logit directions": PROMPTS_FOR_LOGIT, "n_ctx": args.n_ctx, "repack": False})
    by_name = {q["name"]: q for q in load_questions()}
    chosen = scan_questions(scan_rows)[:args.limit]
    questions = [by_name[r["id"]] for r in chosen]
    if all(r["id"] in trials.done for r in chosen):
        return

    # --- Prepared once for all questions ---
    swap_words = [one_token(session, " " + q[k]) for q in questions for k in ("intermediate", "swap_to")]
    closest = closest_words(session, lens, swap_words)
    first_tokens = [answer_starts(session, q[k])[0] for q in questions for k in ("answer", "swap_answer")]
    states = settled_states(session, lens, trials, list(dict.fromkeys(first_tokens)))

    for question, scan_row in zip(questions, chosen):
        if question["name"] in trials.done:
            continue
        start = time.time()
        row = ask(session, lens, states, question, scan_row, closest)
        row["seconds"] = round(time.time() - start, 1)
        trials.add(row)
        band = row["ranges"][scan.BAND]
        print(f"{row['place']:>3} {row['id']:<34} beyond the twin: "
              + ", ".join(f"{v} {effect([row], scan_rows, scan.BAND, v)[0]:+.1f}" for v in band)
              + f"  ({row['seconds']:.0f}s)")


# ---- Totals and the rule ----

def effect(rows, scan_rows, name, version):
    """E per question: the score minus that of the real swap's shuffled twin in the scan."""
    twins = {r["id"]: scan.score(r, name, "shuffled") for r in scan.used_rows(scan_rows, "confirm")}
    return np.array([scan.score(r, name, version) - twins[r["id"]] for r in rows])


def judge(real, a, r, l=None, l_cut_more=False):
    """l_cut_more: was L's part longer than A's?
    Returns (what the related part says, what the logit part says, {version: (share kept, lead over A, p)})."""
    if len(real) < scan.FEWEST:
        return "CANNOT BE JUDGED: too few questions", "CANNOT BE JUDGED: too few questions", {}
    if real.mean() <= 0:
        return "CANNOT BE JUDGED: the swap itself does nothing here", "CANNOT BE JUDGED", {}
    numbers = {name: (float(e.mean() / real.mean()), float((e - a).mean()), sign_flip_p(e - a))
               for name, e in ((R, r), (L, l)) if e is not None}

    def verdict(name, good, bad):
        kept, lead, p = numbers[name]
        if kept <= 1 / 2:
            return bad
        return good if kept >= 2 / 3 and lead > 0 and p < 0.01 else "open"

    return (verdict(R, "TRIMMING IS SPECIFIC", HURTS),
            verdict(L, "THROUGH LATER LAYERS",
                    "DIRECT PUSH" + (", but it cut more than the answer part did" if l_cut_more else "")) if l is not None
            else "left out: the logit directions were not settled", numbers)


def length(row, name, version, what):
    """Length of the whole change, or of the part taken out, over all layers."""
    return float(np.linalg.norm(list(row["ranges"][name][version][what].values())))


def show_questions(rows, e, a_parts):
    """E of every version per question, the questions with the longest answer part first."""
    print("  E per question, sorted by the length of A's part (as a share of the change)")
    print(f"  {'':<36}{'A part':>7}" + "".join(f"{v:>17}" for v in e))
    for i in np.argsort(a_parts)[::-1]:
        print(f"  {rows[i]['id']:<36}{a_parts[i]:>7.0%}" + "".join(f"{x[i]:>+17.2f}" for x in e.values()))


def summary(rows, scan_rows):
    used = [r for r in rows if "ranges" in r and "clean" in r]
    if not used:
        return
    shared, gap = compare_with_scan(used, scan_rows)
    print(f"\n{len(used)} questions. Check against the scan: {shared} shared runs, largest difference in log p {gap:.4f} "
          + ("(the same)" if gap < 0.01 else "(NOT the same: find out why before using these numbers)"))
    missing = "" if len(used) == len(scan.used_rows(scan_rows, "confirm")) else "  (not final: questions are missing)"

    parts = lambda name, v: [length(r, name, v, "taken out") / length(r, name, "real", "change") for r in used]

    for name in RANGES:
        versions = [v for v in ("real", A, R, L) if all(v in r["ranges"][name] for r in used)]
        e = {v: effect(used, scan_rows, name, v) for v in versions}
        print(f"\nlayers {name}\n{'version':<17}{'E':>8}{'kept':>7}{'log p(new)':>12}{'log p(old)':>12}{'new on top':>12}"
              f"{'part taken out / change':>25}{'swap left':>11}")
        share = lambda v: f"{e[v].mean() / e['real'].mean():.0%}" if e["real"].mean() > 0 else "-"
        for v in versions:
            new = np.mean([scan.score(r, name, v, True) for r in used])
            old = new - np.mean([scan.score(r, name, v) for r in used])
            part, left = np.median(parts(name, v)), np.median([r["ranges"][name][v]["swap left"] for r in used])
            top = np.mean([r["ranges"][name][v]["new on top"] for r in used])
            print(f"{v:<17}{e[v].mean():>+8.2f}{share(v):>7}{new:>+12.2f}{old:>+12.2f}{top:>12.0%}{part:>25.0%}{left:>11.0%}")
        notes = [x for r in used for x in r["ranges"][name][R]["words and factor"].values()]
        print(f"related part: more than {FEWEST_WORDS} words per swap word in {sum(n > FEWEST_WORDS for n, _ in notes)} of "
              f"{len(notes)} layers, made longer in {sum(f > 1.0001 for _, f in notes)} (at most x{max(f for _, f in notes):.2f})")

        trimming, push, numbers = judge(*(e.get(v) for v in ("real", A, R, L)),
                                         L in versions and np.median(parts(name, L)) > np.median(parts(name, A)))
        for v, (kept, lead, p) in numbers.items():
            print(f"  {v}: keeps {kept:.0%} of the swap's effect; beyond 'answer removed' {lead:+.2f}, p {p:.4f}")
        if name == scan.BAND:
            show_questions(used, e, parts(name, A))
        side = "RULE" if name == scan.BAND else "beside it"
        print(f"{side} ({name}): related part: {trimming}; logit part: {push}" + missing)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["qwen4"], default="qwen4")
    parser.add_argument("--limit", type=int, help="only the first N questions (a quick try)")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--tag", default="", help="extra name for the results file")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    scan_rows = Trials(f"swap_layer_scan_{args.model}").rows
    trials = Trials(f"trim_control_{args.model}" + (f"_{args.tag}" if args.tag else ""))
    if not args.summary:
        scan_questions(scan_rows)       # stop before loading the model if the scan is not complete
        preset = play.MODELS[args.model]
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
        run_all(session, play.Lens(preset["pack"]), args, trials, scan_rows)
    summary(trials.rows, scan_rows)


if __name__ == "__main__":
    main()
