"""Test 3: remove the top J-space directions. Does two-step reasoning break, or everything?

    .venv/Scripts/python src/remove_jspace.py --model qwen4

In the paper, removing the 10 strongest J directions ruins two-step reasoning and spares plain text.
Three kinds of prompt, each used only if the model gets it right without an edit:

    two-step   "The capital of the country where Lyon is located is" (probe-swap.json, 30)
    one-step   "The capital of France is the city of" (flexible-generalization.json, 20; without
               "begins with the letter", which is spelling and not a fact)
    text       the first 30 tokens of held-out WikiText prompts, number 900 and up (20)

The edit, at every prompt word but the first and every layer 15 to 36: take the lens's 10 top words
there and remove their directions from h, all 10 together (they overlap, so one by one would not do).
The first word is never edited: the lens was not fitted there, and its numbers can be unusually large.
Never removed: the 10 words the model is about to say, the first token of the right answer, and every
other spelling of those (" Paris", "paris"; "8", " eight"), or we would just be deleting the answer.
Different from the paper: we pick the words in the normal run (the paper picks them while editing),
and we only know the model's next words at the last prompt word, so the same ones are kept everywhere.

Controls, also on the prompt only:
    random words   remove the directions of 10 random words instead
    shuffled       replay the real edit's change with its numbers shuffled: same size, no meaning

Right = the top next word is unchanged, for all three kinds. A question counts only if that word
starts the right answer in the normal run. Second score: the answer stands anywhere in the 6 words
the model writes (weaker, since new words are not edited and it may work the answer out again).
Raw text and the answer's log-probability are saved for every run.

RULE, fixed before any run (private_notes/session_log.md, test 3):
  PASS             two-step falls by 40 points or more, by 25 points or more beyond each control
                   (exact McNemar p < 0.05), and by 20 points or more beyond one-step
  GENERAL DAMAGE   all of that, except that one-step falls about as much
  PARTLY           PASS, but by the second score two-step falls by less than 20 points more
  FAIL             anything else
  Text cannot settle it: easy next words survive almost anything.

Every prompt is saved at once in results/report_tests/; run again to continue, --summary to
only print the totals.
"""

import argparse
import json
import random
import re
import sys
import time
import zlib

import numpy as np

import play
from experiment_tools import (NUMBERS, answer_starts, change_sizes, final_rows, log_probability, mcnemar,
                              plain, recorded, run_to_answer, shuffled_replay, top_words_and_kurtosis)
from gguf_session import GGUFSession
from report_tests import PROMPTS, ROOT, Trials, rank

WANTED = {"two-step": 30, "one-step": 20, "text": 20}
EDITS = ("real", "random words", "shuffled")
NEW_WORDS, TEXT_TOKENS, FIRST_TEXT = 6, 30, 900


# ---- The prompts, always in the same order ----

def load_prompts():
    """{kind: [{"name", "prompt", "answer"}, ...]}. Text has no answer."""
    questions = json.loads((PROMPTS / "probe-swap.json").read_text(encoding="utf-8"))["items"]
    random.Random(0).shuffle(questions)          # the same order as swap_eval.py
    two = [{"name": q["name"], "prompt": q["prompt"].rstrip(), "answer": q["answer"]} for q in questions]

    data = json.loads((PROMPTS / "flexible-generalization.json").read_text(encoding="utf-8"))
    one = [{"name": f"{f['name']}/{arg}", "prompt": f["template"].format(arg=arg), "answer": f["answers"][arg]}
           for c in data["categories"] for f in c["funcs"] for arg in c["args"] if f["name"] != "first_letter"]
    random.Random(0).shuffle(one)

    lines = (ROOT / "data" / "wikitext_prompts.jsonl").read_text(encoding="utf-8").splitlines()
    text = [{"name": f"text {FIRST_TEXT + i}", "prompt": json.loads(line)["text"], "answer": None}
            for i, line in enumerate(lines[FIRST_TEXT:])]
    return {"two-step": two, "one-step": one, "text": text}


def mentions(text, answer):
    """Does the answer stand anywhere in the text? (whole words, 'four' = '4', case ignored)"""
    split = lambda t: [NUMBERS.get(w, w) for w in re.findall(r"\w+", t.lower())]
    words, target = split(text), split(answer)
    return any(words[i:i + len(target)] == target for i in range(len(words) - len(target) + 1))


# ---- The edit ----

def words_to_remove(session, lens, clean, layers, top, keep):
    """The lens's top words per layer and prompt word (without the first): [layers, words - 1, top].

    keep: token ids that must stay, together with all their other spellings.
    """
    keep_words = {plain(session.piece(int(t))) for t in keep}
    allowed = {}                      # token id -> may it be removed? (asked many times)

    def may_go(token):
        if token not in allowed:
            allowed[token] = plain(session.piece(int(token))) not in keep_words
        return allowed[token]

    positions = np.arange(1, len(clean.prompt_tokens))
    rows = final_rows(lens, clean.residuals, layers, positions)["J-lens"]
    extra = 40
    while True:                       # look further down the lens's list if too few words remain
        ids, _ = top_words_and_kurtosis(lens, rows, k=top + extra)
        chosen = [[t for t in row if may_go(t)][:top] for row in ids.tolist()]
        if min(map(len, chosen)) == top:
            return np.array(chosen).reshape(len(layers), len(positions), top)
        extra *= 2


def removal_edits(lens, layers, words):
    """Remove the directions of words[layer][position - 1] from h, as one set. Position 0 stays."""
    def make_edit(layer, chosen):
        # --- Directions of all words needed at this layer, then an orthonormal set per position ---
        unique, where = np.unique(chosen, return_inverse=True)
        directions = lens.unembed[unique].astype(np.float32) @ lens.J(layer)
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        sets = directions[where.reshape(chosen.shape)]                       # [positions, top, width]
        bases = np.linalg.qr(sets.transpose(0, 2, 1))[0].astype(np.float32)  # [positions, width, top]

        def edit(h, positions):
            if positions[0] != 0:            # a new word: leave it alone
                return h
            amounts = np.einsum("pwt,pw->pt", bases, h[1:])
            new = h.copy()
            new[1:] -= np.einsum("pwt,pt->pw", bases, amounts)
            return new
        return edit
    return {layer: make_edit(layer, words[i]) for i, layer in enumerate(layers)}


# ---- One prompt ----

def result(session, run, clean_word, starts):
    top = session.piece(int(np.argmax(run.first_logits)))
    return {"text": run.text, "top word": top,
            "same top word": plain(top) == plain(session.piece(clean_word)),
            "rank of normal top word": rank(run.first_logits, clean_word),
            "log-probability of answer": round(log_probability(run.first_logits, starts), 3)}


def try_prompt(session, lens, item, kind, layers, top):
    """The normal run, the real edit and both controls. Skips what the model gets wrong."""
    prompt = item["prompt"] if item["answer"] else session.tokenize(item["prompt"])[:TEXT_TOKENS]
    if item["answer"]:
        prompt, clean = run_to_answer(session, prompt, NEW_WORDS)
    else:
        clean = session.run(prompt, NEW_WORDS)
    clean_word = int(np.argmax(clean.first_logits))
    # for text there is no right answer: follow the model's own next word
    starts = answer_starts(session, item["answer"]) if item["answer"] else [clean_word]
    row = {"id": f"{kind}/{item['name']}", "kind": kind, "answer": item["answer"],
           "prompt": prompt if item["answer"] else None, "clean": result(session, clean, clean_word, starts)}
    if clean_word not in starts:
        return {**row, "skip": "the top next word does not start the right answer"}

    seed = zlib.crc32(row["id"].encode())        # one fixed seed per prompt
    keep = [int(t) for t in np.argsort(-clean.first_logits)[:10]] + starts
    words = words_to_remove(session, lens, clean, layers, top, keep)
    # the same random words at every layer, new ones at every position
    random_words = np.random.default_rng(seed).integers(0, lens.unembed.shape[0], words.shape[1:])
    size_of_h = {str(l): round(float(np.linalg.norm(clean.residuals[l][1:])), 1) for l in layers}
    row["kept"] = sorted({session.piece(t) for t in keep})
    row["removed at the last word"] = {str(l): [session.piece(int(t)) for t in words[i, -1]]
                                       for i, l in enumerate(layers) if i % 5 == 0}
    del clean

    real_changes = {}
    for name in EDITS:
        if name == "real":
            edits = removal_edits(lens, layers, words)
        elif name == "random words":
            edits = removal_edits(lens, layers, np.broadcast_to(random_words, words.shape))
        else:
            edits = shuffled_replay(real_changes, session.n_streams, seed)
        changes = real_changes if name == "real" else {}
        run = session.run(prompt, NEW_WORDS, edits=recorded(edits, changes), edit_new_tokens=False)
        row[name] = {**result(session, run, clean_word, starts), "change": change_sizes(changes)}
    return {**row, "size of h": size_of_h}


def is_right(row, name, second=False):
    """Main score: the top next word is unchanged. Second score: the answer stands in the text."""
    if second and row["answer"]:
        return mentions(row[name]["text"], row["answer"])
    return row[name]["same top word"]


def run_all(session, lens, args, trials):
    layers = [l for l in lens.layers if args.band[0] <= l <= args.band[1]]
    trials.check_settings({"model": args.model, "layers": layers, "top": args.top, "n_ctx": args.n_ctx,
                           "new words": NEW_WORDS, "text tokens": TEXT_TOKENS, "repack": False,
                           "first word edited": False})
    prompts = {kind: iter(items) for kind, items in load_prompts().items()}
    counted = {kind: 0 for kind in prompts}
    goal = {kind: min(n, args.limit or n) for kind, n in WANTED.items()}
    # --- The kinds take turns, so that a stopped run is still balanced ---
    while any(counted[k] < goal[k] for k in goal):
        for kind in goal:
            while counted[kind] < goal[kind]:
                item = next(prompts[kind], None)
                if item is None:
                    print(f"{kind}: only {counted[kind]} usable prompts")
                    goal[kind] = counted[kind]
                    break
                name = f"{kind}/{item['name']}"
                if name not in trials.done:
                    start = time.time()
                    row = try_prompt(session, lens, item, kind, layers, args.top)
                    row["seconds"] = round(time.time() - start, 1)
                    trials.add(row)
                    print(f"{name:<42} " + (row.get("skip") or "  ".join(
                        f"{e}: {'right' if is_right(row, e) else 'WRONG'} {row[e]['text']!r}" for e in EDITS))
                        + f"  ({row['seconds']:.0f}s)")
                row = next(r for r in trials.rows if r["id"] == name)
                if "skip" not in row:
                    counted[kind] += 1
                    break


# ---- Totals and the rule ----

def apply_rule(two, one, two_second, one_second):
    """two, one: {edit: yes/no per prompt, still right?}, main score; then the second score."""
    fall = lambda results, name: 1 - np.mean(results[name])
    beyond_controls = all(fall(two, "real") - fall(two, c) >= 0.25 - 1e-9
                          and mcnemar(two["real"], two[c]) < 0.05 for c in EDITS[1:])
    if fall(two, "real") < 0.40 - 1e-9 or not beyond_controls:
        return "FAIL"
    if fall(two, "real") - fall(one, "real") < 0.20 - 1e-9:
        return "GENERAL DAMAGE"
    return "PASS" if fall(two_second, "real") - fall(one_second, "real") >= 0.20 - 1e-9 else "PARTLY"


def similar_certainty(two, one, within=0.5):
    """Pairs of a two-step and a one-step prompt whose answers were about equally likely before."""
    certainty = lambda r: r["clean"]["log-probability of answer"]
    pairs, free = [], list(two)
    for r in sorted(one, key=certainty):
        if free:
            best = min(free, key=lambda t: abs(certainty(t) - certainty(r)))
            if abs(certainty(best) - certainty(r)) <= within:
                pairs.append((best, r))
                free.remove(best)
    return pairs


def summary(rows):
    used = {kind: [r for r in rows if r.get("kind") == kind and "skip" not in r] for kind in WANTED}
    if not any(used.values()):
        return
    skipped = {kind: sum(r.get("kind") == kind and "skip" in r for r in rows) for kind in WANTED}
    table = {}
    for second, title in ((False, "main score: top next word unchanged"),
                          (True, "second score: the answer stands in the 6 words")):
        right = {kind: {e: np.array([is_right(r, e, second) for r in used[kind]], bool) for e in EDITS}
                 for kind in used}
        table[second] = right
        print(f"\n{title}\n{'':<10}{'prompts':>8}{'skipped':>9}" + "".join(f"{e:>15}" for e in EDITS)
              + "   real against controls, exact McNemar p")
        for kind, results in right.items():
            if used[kind] and not (second and kind == "text"):
                print(f"{kind:<10}{len(used[kind]):>8}{skipped[kind]:>9}"
                      + "".join(f"{results[e].mean():>15.0%}" for e in EDITS) + "   "
                      + ", ".join(f"{mcnemar(results['real'], results[c]):.4f}" for c in EDITS[1:]))
    print("\nmedian log-probability of the answer, and size of the change as a share of h (first word left out)")
    for kind in used:
        if used[kind]:
            cells = [f"normal {np.median([r['clean']['log-probability of answer'] for r in used[kind]]):.2f}"]
            for e in EDITS:
                share = np.median([np.mean([r[e]["change"][l] / r["size of h"][l] for l in r["size of h"]])
                                   for r in used[kind]])
                chance = np.median([r[e]["log-probability of answer"] for r in used[kind]])
                cells.append(f"{e} {chance:.2f} ({share:.1%})")
            print(f"  {kind:<10}" + ", ".join(cells))
    if used["two-step"] and used["one-step"]:
        pairs = similar_certainty(used["two-step"], used["one-step"])
        if pairs:
            still = [np.mean([is_right(pair[side], "real") for pair in pairs]) for side in (0, 1)]
            print(f"{len(pairs)} pairs equally certain before the edit: still right after it, "
                  f"two-step {still[0]:.0%}, one-step {still[1]:.0%}")
        full = all(len(used[k]) >= n for k, n in WANTED.items())
        print("RULE: " + apply_rule(table[False]["two-step"], table[False]["one-step"],
                                    table[True]["two-step"], table[True]["one-step"])
              + ("" if full else "  (not final: fewer prompts than planned)"))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=play.MODELS, default="qwen4")
    parser.add_argument("--limit", type=int, help="only this many prompts of each kind (a quick try)")
    parser.add_argument("--top", type=int, default=10, help="how many directions to remove")
    parser.add_argument("--band", type=int, nargs=2, default=(15, 36), help="first and last layer to edit")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--tag", default="", help="extra name for the results file")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    name = f"remove_jspace_{args.model}_{args.band[0]}-{args.band[1]}_top{args.top}"
    trials = Trials(name + (f"_{args.tag}" if args.tag else ""))
    if not args.summary:
        preset = play.MODELS[args.model]
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
        run_all(session, play.Lens(preset["pack"]), args, trials)
    if (args.top, tuple(args.band)) != (10, (15, 36)):
        print("NOTE: not the settings the rule was written for")
    summary(trials.rows)


if __name__ == "__main__":
    main()
