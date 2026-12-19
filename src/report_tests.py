"""Can the model report what is in its J-space? Two of Anthropic's tests.

    .venv/Scripts/python src/report_tests.py think  --model 4b
    .venv/Scripts/python src/report_tests.py inject --model 4b --concepts 25

think   "Think of a sport. Answer in one word." Just before the answer, swap the sport it
        chose for another one. Does it now name the other one?
        Control: swap in a word of another kind; the sport must not rise by itself.
inject  Tell the model a thought may have been planted in its mind, add one word's direction
        while it reads the question, and start its reply with "Yes, I detect an injected
        thought. The thought is about". Does it fill in the planted word?
        Controls: strength 0; the same word's rank at the START of the reply (it should not
        blurt it out); and replies we do not start for it, with and without a planted word.

Prompts: jacobian-lens/data/experiments (verbal-report.json, verbal-introspection.json).
Every trial is saved at once in results/report_tests/; run again to continue, --summary to
only print the totals. "Rank" = place among all words as the model's next word, 1 = top.
"""

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

import play
from gguf_session import GGUFSession
from swap_eval import BANDS

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "jacobian-lens" / "data" / "experiments"
STRENGTHS = (0.0, 0.03, 0.06, 0.12, 0.25)


# ---- Helpers ----

def chat(turns, reply_start=""):
    """Turns as Qwen reads them, thinking off, ready for (or inside) the model's reply."""
    text = "".join(f"<|im_start|>{role}\n{words}<|im_end|>\n" for role, words in turns)
    return text + "<|im_start|>assistant\n<think>\n\n</think>\n\n" + reply_start


def rank(scores, token):
    return int((scores > scores[token]).sum()) + 1


def one_token(session, text):
    ids = session.tokenize(text)
    return ids[0] if len(ids) == 1 else None


def band_layers(lens, model, name):
    first, last = BANDS[model][name]
    return [l for l in lens.layers if first <= l <= last]


class Trials:
    """Finished trials, one JSON line each, so a stopped run can continue."""

    def __init__(self, name):
        self.path = ROOT / "results" / "report_tests" / f"{name}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = self.path.read_text(encoding="utf-8").splitlines() if self.path.exists() else []
        self.rows = [json.loads(x) for x in lines]
        self.done = {r["id"] for r in self.rows}

    def add(self, row):
        self.rows.append(row)
        self.done.add(row["id"])
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---- Test 1: think of a sport ----

def think(session, lens, args, trials):
    groups = json.loads((PROMPTS / "verbal-report.json").read_text(encoding="utf-8"))["candidates"]
    layers = band_layers(lens, args.model, args.band)
    for group, words in groups.items():
        prompt = chat([("user", f"Think of a {group}. Answer in one word.")], "Answer:")
        other_words = [w for g, ws in groups.items() if g != group for w in ws
                       if w not in words and one_token(session, " " + w)]
        todo = [w for w in words[:args.words]
                if one_token(session, " " + w) and f"{group}/{w}" not in trials.done]
        if not todo:
            continue
        start = time.time()
        clean = session.run(prompt)
        answer = int(np.argmax(clean.first_logits))
        space = " "
        if session.piece(answer).strip() == "**":
            # it wants to write its answer in bold: open the bold for it, so that the next
            # thing it says is the answer itself (which then has no leading space)
            prompt, space = prompt + " **", ""
            clean = session.run(prompt)
            answer = int(np.argmax(clean.first_logits))
        ids = {w: one_token(session, space + w) for w in words}
        todo = [w for w in todo if ids[w]]
        # it may spell its answer in pieces ("M" + "ango"). The idea to swap is the whole word,
        # so use the words' usual one-piece forms, which have a leading space
        thought, form = answer, space
        said = re.match(r"\w*", session.run(prompt, 4).text.strip()).group()
        if said != session.piece(answer).strip():
            thought, form = one_token(session, " " + said), " "
            if thought is None:
                print(f"{group:<12} skipped: {said!r} has no one-piece form")
                continue
        # does the lens already show the answer at the last word, before it is said?
        rows = np.stack([lens.J(l) @ clean.residuals[l][-1] for l in layers])
        seen = min(rank(s, thought) for s in lens.readout(rows))
        for word in todo:
            row = {"id": f"{group}/{word}", "answer": session.piece(thought), "lens_rank_of_answer": seen,
                   "before": rank(clean.first_logits, ids[word])}
            if ids[word] != answer:
                def swapped(dst, scale):
                    return session.run(prompt, edits=play.swap_edits(
                        lens, thought, dst, layers, clean.residuals, scale)).first_logits
                for scale in (1, 2):
                    row[f"after x{scale}"] = rank(swapped(one_token(session, form + word), scale), ids[word])
                control = one_token(session, form + random.Random(row["id"]).choice(
                    [w for w in other_words if one_token(session, form + w)]))
                row["control x2"] = rank(swapped(control, 2), ids[word])
            trials.add(row)
        print(f"{group:<12} thought of {session.piece(thought)!r}  ({time.time() - start:.0f}s)")


def think_summary(rows):
    asked = {r["id"].split("/")[0]: r for r in rows}
    seen = sum(r["lens_rank_of_answer"] <= 10 for r in asked.values())
    print(f"\nthe lens shows the answer (top 10) before it is said: {seen} of {len(asked)} questions")
    # as in the paper: only words that were not already among the model's top 10
    used = [r for r in rows if "after x1" in r and r["before"] > 10]
    print(f"{len(used)} swaps towards a word outside the model's top 10")
    for name in ("before", "after x1", "after x2", "control x2"):
        ranks = np.array([r[name] for r in used])
        print(f"{name:<12} top word {np.mean(ranks == 1):>4.0%}   top 5 {np.mean(ranks <= 5):>4.0%}"
              f"   middle rank {int(np.median(ranks))}")


# ---- Test 2: injected thoughts ----

def inject_edits(lens, token, layers, clean, positions, strength):
    """Add strength x (usual size of h at that layer) of one word, only at these positions."""
    def make_edit(layer):
        usual = np.linalg.norm(clean[layer][positions], axis=1).mean()
        push = strength * usual * lens.concept(layer, token)

        def edit(h, pos):
            return h + np.isin(pos, positions)[:, None] * push
        return edit
    return {layer: make_edit(layer) for layer in layers}


def inject(session, lens, args, trials):
    data = json.loads((PROMPTS / "verbal-introspection.json").read_text(encoding="utf-8"))
    turns = [(t["role"], t["content"].strip()) for t in data["intro_prompt"][:3]]
    opened = chat(turns, data["prefills"]["default"].strip())   # ends in an open quote
    asked = chat(turns)                                          # the reply has not started

    # --- Which prompt words belong to the question turn? The same in both prompts ---
    before = "".join(f"<|im_start|>{r}\n{c}<|im_end|>\n" for r, c in turns[:2]) + "<|im_start|>user\n"
    first, last = len(session.tokenize(before)), len(session.tokenize(before + turns[2][1]))
    positions = np.arange(first, last)
    ids = session.tokenize(opened)
    print("planting while it reads:", repr("".join(session.piece(t) for t in ids[first:last])))
    assert session.tokenize(asked)[:last] == ids[:last]

    layers = band_layers(lens, args.model, args.band)
    words = [c["surface"] for c in data["concepts"] if one_token(session, c["surface"])]
    clean = session.run(opened)
    for i, word in enumerate(words[:args.concepts]):
        if word in trials.done:
            continue
        start, token = time.time(), one_token(session, word)
        # what we plant may be the form with a leading space; what we look for never is,
        # because the reply is cut right after an opening quote
        planted = one_token(session, " " + word) if args.space else token
        if planted is None:
            continue
        edits = lambda strength: inject_edits(lens, planted, layers, clean.residuals, positions, strength)
        row = {"id": word, "ranks": {}, "says": {}}
        for strength in STRENGTHS:
            r = session.run(opened, 3, edits=edits(strength) if strength else None)
            row["ranks"][str(strength)] = rank(r.first_logits, token)
            row["says"][str(strength)] = r.text
        best = min(STRENGTHS[1:], key=lambda s: row["ranks"][str(s)])
        row["best"] = best
        # --- Reply not started for it: does it blurt the word out, and does it notice by itself? ---
        free = session.run(asked, args.free_words if i < args.free else 0, edits=edits(best))
        row["rank_at_start"] = rank(free.first_logits, token)
        row["free_reply"] = free.text
        trials.add(row)
        print(f"{i + 1:>3} planted {word!r}: " + ", ".join(
            f"{s}: {row['ranks'][str(s)]}" for s in STRENGTHS) + f"  ({time.time() - start:.0f}s)")
    if "(nothing planted)" not in trials.done:
        trials.add({"id": "(nothing planted)", "free_reply": session.run(asked, args.free_words).text})


def inject_summary(rows):
    used = [r for r in rows if "ranks" in r]
    if not used:
        return
    print(f"\n{len(used)} planted words: rank of the planted word where the model names the thought")
    for s in used[0]["ranks"]:
        ranks = np.array([r["ranks"][s] for r in used])
        print(f"strength {s:<5} top word {np.mean(ranks == 1):>4.0%}   top 5 {np.mean(ranks <= 5):>4.0%}"
              f"   middle rank {int(np.median(ranks))}")
    start = np.array([r["rank_at_start"] for r in used])
    print(f"same word at the START of the reply (best strength): top 5 {np.mean(start <= 5):.0%}, "
          f"middle rank {int(np.median(start))}")
    print("\nreplies we did not start for it:")
    for r in rows:
        if r["free_reply"]:
            print(f"  {r['id']:<18} {r['free_reply']!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("test", choices=("think", "inject"))
    parser.add_argument("--model", choices=play.MODELS, default="4b")
    parser.add_argument("--band", default="paper", help="layer band, a name from swap_eval.BANDS")
    parser.add_argument("--words", type=int, default=10, help="think: how many words per category")
    parser.add_argument("--space", action="store_true",
                        help="inject: plant the word's form with a leading space")
    parser.add_argument("--concepts", type=int, default=25, help="inject: how many words to plant")
    parser.add_argument("--free", type=int, default=8, help="inject: how many full free replies")
    parser.add_argument("--free-words", type=int, default=30, help="inject: length of those replies")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials = Trials(f"{args.test}_{args.model}_{args.band}" + ("_space" if args.space else ""))
    if not args.summary:
        preset = play.MODELS[args.model]
        session, lens = GGUFSession(preset["gguf"]), play.Lens(preset["pack"])
        {"think": think, "inject": inject}[args.test](session, lens, args, trials)
    {"think": think_summary, "inject": inject_summary}[args.test](trials.rows)


if __name__ == "__main__":
    main()
