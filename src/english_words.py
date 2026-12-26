"""Finding 12: do other languages pass through English words that can be swapped?

    .venv/Scripts/python src/english_words.py --model qwen4

The paper shows one example. Asked in Chinese for the opposite of small, the model says "big" in Chinese,
while the lens shows the English "big". Swapping big and bigger for long and longer turns the answer into
the Chinese word for long. A whole set of items is our extension. Note that the swapped English word is a
translation of the ANSWER, not a step before it, so the swap could simply push the answer itself. That
is why the version without the answer part matters most.

Items: jacobian-lens/data/evaluations/lens-eval-multilingual.json. We swap an item's English answer
word for that of another item (the partner) in the same language, so the new foreign answer comes from
the authors' data as well. Left out: old and new answer start with the same token, an English word
starts like its foreign one, or a swap word stands in the prompt.

STEP 1  normal runs of all items. An item is usable if the model's top next word starts the right foreign
        answer and the written text agrees with it (one is the beginning of the other). We also note at which layer the English and the foreign answer first enter the lens's
        10 top words (last prompt word). Then it is decided which items count: those with a partner of
        the same kind (month for month), or all if fewer than 15 of those are usable
STEP 2  the swaps: layers 15 to 36, double strength (or --strength 1), prompt only, never the first token. Versions:
    real                           English answer word against the partner's English word
    shuffled                       its shuffled twin
    unrelated                      swapped to an English word that has nothing to do with the item
    answer removed                 the change without its part along both FOREIGN answers, and its twin
    unrelated, answer removed      the same for the unrelated change. It also takes the old English word
                                   away, so it shows what that alone does
    third language                 the same two words in a third language, where the set has them
    third language, equal length   its change made as long as the English one in every layer
Score = change in log p(new foreign answer) - log p(old foreign answer).

RULE, fixed before any run (private_notes/session_log.md, "Finding 12, English words"). In the
sign-flip tests all items with the same English answer flip together, as they are not independent:
  SWAPS            real beats its twin and the unrelated word, p < 0.01 each, and real minus twin is
                   above 0 in at least 3 of the 4 big languages
  THROUGH ENGLISH  answer removed beats its own twin, also in 3 of the 4 languages, and beats
                   "unrelated, answer removed" in the score and in log p(new) alone, p < 0.01 each.
                   If it fails and the change became more than 25% shorter (median): cannot be judged
  REPLICATES       both. Only SWAPS: PARTLY. SWAPS not shown: FAILED
  CANNOT BE JUDGED fewer than 15 usable items, 8 different English answers, or 3 big languages with items
  "Like the paper" only if the new foreign answer is the top word in 40% or more.
Beside it, no verdict: is English special? Only if the English swap beats the third language at equal
length (p < 0.01, 15 items or more) may we say "through English". Otherwise "through an idea that
English words also describe".
The paper's own example is run with both word pairs, at single and double strength, and shown apart.

Every item is saved at once in results/report_tests/ (normal runs in groups of 20); run again to
continue, --summary to only print the totals.
"""

import argparse
import json
import re
import sys
import time
import zlib

import numpy as np

import play
from experiment_tools import (MOST_REMOVED, answer_starts, change_sizes, holds_word, only_from, predicted_push,
                              push_directions, recorded, replay, run_to_answer, shorter_text, shuffled_replay,
                              top_words_and_kurtosis, without_words)
from gguf_session import GGUFSession
from j_against_logit import equal_length
from list_capacity import word_pools
from prefix_test import measured
from report_tests import ROOT, Trials, one_token
from swap_layer_scan import unrelated_word

BAND, SCALE, NEW_WORDS, GROUP = (15, 36), 2, 5, 20
FEWEST, FEWEST_ANSWERS, FEWEST_LANGUAGES = 15, 8, 3
SAME_LANGUAGE = {"español": "Spanish", "português": "Portuguese", "français": "French"}
BIG_LANGUAGES = ("Spanish", "French", "German", "Portuguese")
# the paper's example: the opposite of small, in Chinese
PAPER = {"name": "paper example", "prompt": "“小”的反义词是“", "old": "大", "new": "长",
         "pairs": (("big", "long"), ("bigger", "longer"))}


# ---- Items and partners ----

def load_items():
    file = ROOT / "jacobian-lens" / "data" / "evaluations" / "lens-eval-multilingual.json"
    items = json.loads(file.read_text(encoding="utf-8"))["items"]
    return [{"name": i["name"], "prompt": i["prompt"].rstrip(), "answer": i["target"],
             "language": SAME_LANGUAGE.get(i["intermediates"][0], i["intermediates"][0]),
             "kind": i["intermediates"][1], "english": i["intermediates"][3]} for i in items]


def fits(session, item, other):
    """May this other item be the partner?"""
    if other["language"] != item["language"] or other["english"] == item["english"]:
        return False
    starts = lambda word: set(answer_starts(session, word))
    in_prompt = set(re.findall(r"\w+", item["prompt"].lower()))
    both = (item, other)
    return not (starts(item["answer"]) & starts(other["answer"])
                or any(starts(i["english"]) & starts(i["answer"]) for i in both)
                or any(i["english"].lower() in in_prompt or i["answer"].lower() in in_prompt for i in both)
                or any(one_token(session, " " + i["english"]) is None for i in both))


def third_language(session, items, item, partner, pick):
    """(language, old word, new word) in another language of the set, each one token, or None."""
    words = {}
    for i in items:
        words.setdefault(i["language"], {})[i["english"]] = i["answer"]
    taken = {t for i in (item, partner) for w in (i["answer"], i["english"]) for t in answer_starts(session, w)}
    fitting = []
    for language in sorted(words):
        pair = [words[language].get(i["english"]) for i in (item, partner)]
        if language == item["language"] or None in pair:
            continue
        tokens = [one_token(session, " " + w) for w in pair]
        if None not in tokens and tokens[0] != tokens[1] and not taken & set(tokens):
            fitting.append((language, *pair))
    return fitting[pick.integers(len(fitting))] if fitting else None


def with_partners(session, items):
    """Every item that has a partner, with a fixed random choice. The same kind comes first."""
    chosen = []
    for item in items:
        possible = [o for o in items if fits(session, item, o)]
        same_kind = [o for o in possible if o["kind"] == item["kind"]]
        if possible:
            pick = np.random.default_rng(zlib.crc32(item["name"].encode()))
            group = same_kind or possible
            # if some of them also have both words in a third language, choose among those
            group = [o for o in group if third_language(session, items, item, o, pick)] or group
            partner = group[pick.integers(len(group))]
            chosen.append({**item, "same kind": bool(same_kind), "partner": partner["name"],
                           "new english": partner["english"], "new answer": partner["answer"],
                           "third": third_language(session, items, item, partner, pick)})
    return chosen


# ---- Step 1: normal runs ----

def agrees(text, answer):
    """Is one the beginning of the other? The text may be cut in the middle of a long word."""
    text, answer = (t.strip(" \n\"'“”„«»").lower() for t in (text, answer))
    return bool(text) and (text.startswith(answer) or answer.startswith(text))


def first_layer(ids, layers, tokens):
    """First layer at which one of these words is among the lens's top words, or None."""
    found = np.isin(ids, list(tokens)).any(axis=1)
    return int(layers[int(found.argmax())]) if found.any() else None


def normal_runs(session, lens, chosen, trials):
    """Is the model right without an edit, and when do the two words enter the lens?"""
    layers = [l for l in lens.layers if l < session.n_layer - 1]
    todo = [i for i in chosen if f"normal {i['name']}" not in trials.done]
    for start in range(0, len(todo), GROUP):
        group, begin, rows, states = todo[start:start + GROUP], time.time(), [], []
        for item in group:
            old, new = (answer_starts(session, item[k]) for k in ("answer", "new answer"))
            prompt, run = run_to_answer(session, item["prompt"], NEW_WORDS)
            rows.append({"id": f"normal {item['name']}", **item, "prompt": prompt,
                         "clean": measured(session, run, new, old),
                         "usable": int(np.argmax(run.first_logits)) in old and agrees(run.text, item["answer"])})
            states.append(np.stack([run.residuals[l][-1] for l in layers]))
        states = np.stack(states)                                             # [items, layers, width of h]
        readout = np.stack([states[:, i] @ lens.J(l).T for i, l in enumerate(layers)], axis=1)
        ids = top_words_and_kurtosis(lens, readout.reshape(-1, readout.shape[-1]).astype(np.float32), k=10)[0]
        for row, top in zip(rows, ids.reshape(len(rows), len(layers), 10)):
            row["first layer"] = {what: first_layer(top, layers, answer_starts(session, row[what]))
                                  for what in ("english", "answer")}
            trials.add(row)
        print(f"normal runs {start + len(group)} of {len(todo)}: {sum(r['usable'] for r in rows)} of {len(group)} "
              f"right  ({(time.time() - begin) / len(group):.1f}s each)")


def choose_items(trials):
    """Which items count, decided from the normal runs only. Written to the file once."""
    if "(choice)" not in trials.done:
        usable = [r for r in trials.rows if r["id"].startswith("normal") and r["usable"]]
        same_kind = [r for r in usable if r["same kind"]]
        only_same = len(same_kind) >= FEWEST
        trials.add({"id": "(choice)", "only partners of the same kind": only_same, "usable": len(usable),
                    "usable, same kind": len(same_kind),
                    "names": [r["name"] for r in (same_kind if only_same else usable)]})
    return next(r for r in trials.rows if r["id"] == "(choice)")


# ---- Step 2: the swaps ----

class WordDirections:
    """Lens directions of a few words, worked out together: reading J once per layer saves much time."""

    def __init__(self, lens, layers, tokens):
        self.table, tokens = {}, sorted(set(tokens))
        for layer in layers:
            d = lens.unembed[tokens].astype(np.float32) @ lens.J(layer)
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            self.table.update({(layer, t): v for t, v in zip(tokens, d)})

    def concept(self, layer, token):
        return self.table[layer, token]


def overlap(words, layers, src, dst, old, new):
    """Cosine between the direction of the swap and that of the change of answer (median over layers)."""
    cosines = []
    for l in layers:
        mean = lambda tokens: np.mean([words.concept(l, t) for t in tokens], axis=0)
        swap, answer = words.concept(l, dst) - words.concept(l, src), mean(new) - mean(old)
        cosines.append(swap @ answer / (np.linalg.norm(swap) * np.linalg.norm(answer)))
    return round(float(np.median(cosines)), 4)


def swap_item(session, lens, item, layers, pool, scale):
    """All versions of one item."""
    old, new = (answer_starts(session, item[k]) for k in ("answer", "new answer"))
    prompt, clean = run_to_answer(session, item["prompt"], NEW_WORDS)
    seed = zlib.crc32(item["name"].encode())
    # the scan's function has its own names for the same things
    as_question = {"intermediate": item["english"], "swap_to": item["new english"], "answer": item["answer"],
                   "swap_answer": item["new answer"], "prompt": item["prompt"]}
    other = unrelated_word(session, as_question, pool, seed)
    src, dst, unrelated = (one_token(session, " " + w) for w in (item["english"], item["new english"], other))
    third = [one_token(session, " " + w) for w in item["third"][1:]] if item["third"] else []
    words = WordDirections(lens, layers, [src, dst, unrelated, *third, *old, *new])
    push, changes, versions = push_directions(lens, layers, new, old), {}, {}

    def run(name, edits):
        changes[name] = {}
        result = session.run(prompt, NEW_WORDS, edits=recorded(edits, changes[name]), edit_new_tokens=False)
        versions[name] = {**measured(session, result, new, old), "change": change_sizes(changes[name]),
                          "predicted push": predicted_push(push, changes[name])}

    def swap(a, b):
        return only_from(play.swap_edits(words, a, b, layers, clean.residuals, scale), 1)

    run("real", swap(src, dst))
    run("shuffled", shuffled_replay(changes["real"], session.n_streams, seed))
    run("unrelated", swap(src, unrelated))
    run("answer removed", replay(without_words(words, changes["real"], old + new)))
    run("answer removed, shuffled", shuffled_replay(changes["answer removed"], session.n_streams, seed))
    run("unrelated, answer removed", replay(without_words(words, changes["unrelated"], old + new)))
    if third:
        run("third language", swap(*third))
        run("third language, equal length", replay(equal_length(changes["third language"], changes["real"])))
    kept = ("name", "language", "kind", "english", "new english", "answer", "new answer", "third")
    return {"id": f"swap {item['name']}", **{k: item[k] for k in kept}, "unrelated word": other,
            "overlap": overlap(words, layers, src, dst, old, new),
            "clean": measured(session, clean, new, old), "versions": versions}


# ---- The paper's own example ----

def pairs_swap(words, pairs, layers, clean, scale):
    """Swap several word pairs at once: (big, long) and (bigger, longer). Prompt only.

    All words are measured together, because big and bigger overlap.
    """
    n = len(pairs)
    exchanged = [*range(n, 2 * n), *range(n)]           # old words take the places of new ones and back

    def make_edit(layer):
        V = np.stack([words.concept(layer, pair[side]) for side in (0, 1) for pair in pairs], axis=1)
        to_amounts = np.linalg.pinv(V)
        normal = clean[layer] @ to_amounts.T
        goal = normal + scale * (normal[:, exchanged] - normal)
        return lambda h, positions: h + (goal - h @ to_amounts.T) @ V.T if positions[0] == 0 else h
    return only_from({layer: make_edit(layer) for layer in layers}, 1)


def paper_example(session, lens, layers):
    """The Chinese example with both word pairs, at single and double strength."""
    old, new = ([one_token(session, PAPER[k])] for k in ("old", "new"))
    pairs = [tuple(one_token(session, " " + w) for w in pair) for pair in PAPER["pairs"]]
    clean = session.run(PAPER["prompt"], NEW_WORDS)
    row = {"id": PAPER["name"], "prompt": PAPER["prompt"], "clean": measured(session, clean, new, old),
           "right without an edit": int(np.argmax(clean.first_logits)) in old, "versions": {}}
    words = WordDirections(lens, layers, [t for pair in pairs for t in pair] + old + new)
    seed = zlib.crc32(PAPER["name"].encode())
    for scale in (1, 2):
        changes = {}

        def run(name, edits):
            changes[name] = {}
            result = session.run(PAPER["prompt"], NEW_WORDS, edits=recorded(edits, changes[name]), edit_new_tokens=False)
            row["versions"][f"x{scale} {name}"] = {**measured(session, result, new, old),
                                                   "change": change_sizes(changes[name])}

        run("real", pairs_swap(words, pairs, layers, clean.residuals, scale))
        run("shuffled", shuffled_replay(changes["real"], session.n_streams, seed))
        run("answer removed", replay(without_words(words, changes["real"], old + new)))
        run("answer removed, shuffled", shuffled_replay(changes["answer removed"], session.n_streams, seed))
    return row


# ---- Running ----

def run_all(session, lens, args, trials):
    layers = [l for l in lens.layers if BAND[0] <= l <= BAND[1]]
    trials.check_settings({"model": args.model, "layers": layers, "scale": args.strength, "new words": NEW_WORDS,
                           "limit": args.limit, "n_ctx": args.n_ctx, "repack": False})
    if PAPER["name"] not in trials.done:
        trials.add(paper_example(session, lens, layers))
        print("the paper's example is done")
    chosen = with_partners(session, load_items())
    if args.limit:                          # a quick try: the first items with a partner of the same kind
        chosen = [i for i in chosen if i["same kind"]][:args.limit]
    normal_runs(session, lens, chosen, trials)
    choice = choose_items(trials)
    print(f"usable: {choice['usable']}, with a partner of the same kind: {choice['usable, same kind']}. Counted: "
          + ("only the same kind" if choice["only partners of the same kind"] else "all usable items"))
    pool = word_pools(session)["concepts"]
    for item in chosen:
        if item["name"] not in choice["names"] or f"swap {item['name']}" in trials.done:
            continue
        start = time.time()
        row = swap_item(session, lens, item, layers, pool, args.strength)
        row["seconds"] = round(time.time() - start, 1)
        trials.add(row)
        print(f"{item['name']:<28} {item['english']} -> {item['new english']}: beyond twin {gain([row])[0]:+.1f}, "
              f"without the answers {gain([row], 'answer removed', 'answer removed, shuffled')[0]:+.1f}, "
              f"{row['versions']['real']['text']!r}  ({row['seconds']:.0f}s)")


# ---- The rule ----

def score(row, version, only_new=False):
    """Change in log p(new) - log p(old), or in log p(new) alone, against the normal run."""
    gap = lambda run: run["log p new"] - (0 if only_new else run["log p old"])
    return gap(row["versions"][version]) - gap(row["clean"])


def gain(rows, version="real", control="shuffled", only_new=False):
    return np.array([score(r, version, only_new) - score(r, control, only_new) for r in rows])


def grouped_p(differences, groups, seed=0, tries=20000):
    """Two-sided sign-flip test in which all items of one group get the same random sign."""
    names, group = np.unique(groups, return_inverse=True)
    sums = np.bincount(group, weights=differences)
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], (tries, len(names)))
    return float(((np.abs(signs @ sums) >= abs(sums.sum()) - 1e-9).sum() + 1) / (tries + 1))


def shorter(rows):
    """How much shorter the change became without the foreign answers (median)."""
    size = lambda r, version: np.linalg.norm(list(r["versions"][version]["change"].values()))
    return float(np.median([1 - size(r, "answer removed") / size(r, "real") for r in rows]))


def apply_rule(rows):
    """(verdict, {what: (mean, p, number of big languages above 0)})."""
    answers, language = (np.array([r[k] for r in rows]) for k in ("english", "language"))

    def test(differences):
        above = sum((language == big).any() and differences[language == big].mean() > 0 for big in BIG_LANGUAGES)
        return float(differences.mean()), grouped_p(differences, answers), int(above)

    twin, unrelated = test(gain(rows)), test(gain(rows, "real", "unrelated"))
    removed = test(gain(rows, "answer removed", "answer removed, shuffled"))
    new_word = test(gain(rows, "answer removed", "unrelated, answer removed"))
    new_word_alone = test(gain(rows, "answer removed", "unrelated, answer removed", True))
    results = {"real beyond its twin": twin, "real beyond the unrelated word": unrelated,
               "answer removed beyond its twin": removed, "answer removed beyond unrelated, answer removed": new_word,
               "the same in log p(new) alone": new_word_alone}
    clear = lambda result: result[0] > 0 and result[1] < 0.01
    if len(rows) < FEWEST or len(set(answers)) < FEWEST_ANSWERS:
        verdict = "CANNOT BE JUDGED: too few usable items or different answers"
    elif len(set(language) & set(BIG_LANGUAGES)) < FEWEST_LANGUAGES:
        verdict = "CANNOT BE JUDGED: usable items in too few of the 4 big languages"
    elif not (clear(twin) and clear(unrelated) and twin[2] >= 3):
        verdict = "FAILED: SWAPS not shown"
    elif clear(removed) and removed[2] >= 3 and clear(new_word) and clear(new_word_alone):
        verdict = "REPLICATES"
    elif shorter(rows) > MOST_REMOVED:
        verdict = "PARTLY: SWAPS; whether it is more than a push on the answer cannot be judged"
    else:
        verdict = "PARTLY: SWAPS, but perhaps only a push on the answer itself"
    return verdict, results


def english_special(rows):
    """(items with a third language, mean lead of English at equal length, p)."""
    both = [r for r in rows if "third language, equal length" in r["versions"]]
    if not both:
        return 0, float("nan"), 1.0
    lead = gain(both, "real", "third language, equal length")
    return len(both), float(lead.mean()), grouped_p(lead, [r["english"] for r in both])


# ---- Totals ----

def says(text, word):
    """Chinese is written without spaces, so there we look for the word anywhere."""
    return word in text if ord(word[0]) > 0x2E80 else holds_word(text, word)


def summary(rows):
    example = next((r for r in rows if r["id"] == PAPER["name"]), None)
    if example:
        print(f"\nTHE PAPER'S EXAMPLE, {example['prompt']} without an edit: {example['clean']['text']!r}"
              + ("" if example["right without an edit"] else "  (not the expected answer, so it shows nothing)"))
        for name, run in example["versions"].items():
            print(f"  {name:<28}{run['text']!r:<30} score {score(example, name):+.2f}"
                  + ("   new answer on top" if run["new on top"] else ""))
    normal = [r for r in rows if r["id"].startswith("normal")]
    usable = [r for r in normal if r["usable"]]
    if usable:
        first = [(r["first layer"]["english"], r["first layer"]["answer"]) for r in usable]
        both = [(e, a) for e, a in first if e is not None and a is not None]
        print(f"\n{len(usable)} of {len(normal)} items usable. In the lens's top 10 at the last word: English answer in "
              f"{sum(e is not None for e, _ in first)}, foreign answer in {sum(a is not None for _, a in first)}; "
              f"English first in {sum(e < a for e, a in both)}, foreign first in {sum(e > a for e, a in both)} "
              f"of {len(both)} with both")
    used, choice = [r for r in rows if r["id"].startswith("swap")], next((r for r in rows if r["id"] == "(choice)"), None)
    if not used:
        return
    print("counted: " + ("partners of the same kind only" if choice["only partners of the same kind"] else "all usable items")
          + f"; {len(used)} of {len(choice['names'])} done, {len({r['english'] for r in used})} different English answers")

    moved = lambda group, version, side: np.mean([r["versions"][version][side] - r["clean"][side] for r in group])
    print(f"\n{'version':<31}{'items':>6}{'score':>8}{'log p(new)':>12}{'log p(old)':>12}{'new on top':>12}{'says new answer':>17}{'says new English word':>23}")
    for version in dict.fromkeys(v for r in used for v in r["versions"]):
        group = [r for r in used if version in r["versions"]]
        share = lambda what: np.mean([says(r["versions"][version]["text"], r[what]) for r in group])
        print(f"{version:<31}{len(group):>6}{np.mean([score(r, version) for r in group]):>+8.2f}"
              f"{moved(group, version, 'log p new'):>+12.2f}{moved(group, version, 'log p old'):>+12.2f}"
              f"{np.mean([r['versions'][version]['new on top'] for r in group]):>12.0%}"
              f"{share('new answer'):>17.0%}{share('new english'):>23.0%}")
    print("\nmean per language: real beyond its twin / answer removed beyond its twin")
    for language in sorted({r["language"] for r in used}, key=lambda l: (l not in BIG_LANGUAGES, l)):
        group = [r for r in used if r["language"] == language]
        print(f"  {language:<12}{len(group):>3} items {gain(group).mean():>+8.2f} / "
              f"{gain(group, 'answer removed', 'answer removed, shuffled').mean():+.2f}")
    print(f"without the answers the change became {shorter_text(shorter(used))}; median overlap of swap and answer "
          f"directions {np.median([r['overlap'] for r in used]):.2f}")

    # --- The rule ---
    verdict, results = apply_rule(used)
    print()
    for what, (mean, p, above) in results.items():
        print(f"  {what}: {mean:+.2f}, p {p:.4f}, above 0 in {above} of the 4 big languages")
    count, lead, p = english_special(used)
    print(f"  English beyond a third language at equal length: {lead:+.2f}, p {p:.4f}, {count} items")
    print(f"RULE: {verdict}" + ("" if len(used) == len(choice["names"]) else "  (not final: items are missing)"))
    if verdict == "REPLICATES":
        special = count >= FEWEST and lead > 0 and p < 0.01
        print("  say: " + ("through English" if special else "through an idea that English words also describe"))
    top = np.mean([r["versions"]["real"]["new on top"] for r in used])
    print(f"  new answer on top in {top:.0%}: " + ("like the paper" if top >= 0.40 else 'do not say "like the paper"'))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["qwen4"], default="qwen4")
    parser.add_argument("--strength", type=int, choices=[1, 2], default=SCALE,
                        help="1 trades the amounts of the two words, 2 moves twice as far (needs a --tag if not 2)")
    parser.add_argument("--limit", type=int, help="only this many items (a quick try, needs --tag)")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--tag", default="", help="extra name for the results file")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    if args.limit and not args.tag:
        parser.error("--limit needs its own --tag: the choice of items is written to the file")
    if args.strength != SCALE and not args.tag:
        parser.error("another strength needs its own --tag: the rule was fixed for double strength")
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials = Trials(f"english_words_{args.model}" + (f"_{args.tag}" if args.tag else ""))
    if not args.summary:
        preset = play.MODELS[args.model]
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
        run_all(session, play.Lens(preset["pack"]), args, trials)
    summary(trials.rows)


if __name__ == "__main__":
    main()
