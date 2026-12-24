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
        Add --random-control for the finer version (inject_doses): every strength also gets a
        random direction of the same size, and every strength is measured at both places.
            .venv/Scripts/python src/report_tests.py inject --model qwen4 --random-control \
                --strengths 0.0025 0.005 0.01 0.02 0.03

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
from math import comb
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

    def check_settings(self, settings):
        """Keep the settings in the file's first line; stop if they changed since then."""
        settings = json.loads(json.dumps({"id": "(settings)", **settings}))
        if "(settings)" not in self.done:
            self.add(settings)
        if next(r for r in self.rows if r["id"] == "(settings)") != settings:
            sys.exit(f"{self.path.name} was made with other settings: use another --tag")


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


def inject_prompts(session):
    """The two prompts (reply opened for it, reply not started), and where to plant."""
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
    return data, opened, asked, positions


def inject(session, lens, args, trials):
    data, opened, asked, positions = inject_prompts(session)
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
        for strength in args.strengths:
            r = session.run(opened, 3, edits=edits(strength) if strength else None)
            row["ranks"][str(strength)] = rank(r.first_logits, token)
            row["says"][str(strength)] = r.text
        best = min([s for s in args.strengths if s], key=lambda s: row["ranks"][str(s)])
        row["best"] = best
        # --- Reply not started for it: does it blurt the word out, and does it notice by itself? ---
        free = session.run(asked, args.free_words if i < args.free else 0, edits=edits(best))
        row["rank_at_start"] = rank(free.first_logits, token)
        row["free_reply"] = free.text
        trials.add(row)
        print(f"{i + 1:>3} planted {word!r}: " + ", ".join(
            f"{s}: {row['ranks'][str(s)]}" for s in args.strengths) + f"  ({time.time() - start:.0f}s)")
    if "(nothing planted)" not in trials.done:
        trials.add({"id": "(nothing planted)", "free_reply": session.run(asked, args.free_words).text})


# ---- Test 2, finer version: weak strengths, with a random direction of the same size ----

def scramble(vector, streams, seed):
    """A random direction as long as `vector`: its numbers shuffled, with random signs.

    The shuffle stays inside each of Qwen 4's streams, so every stream gets as big a push
    as before. The same seed at every layer keeps the layers' directions as alike as they were.
    """
    rng = np.random.default_rng(seed)
    parts = vector.reshape(streams, -1)
    order = rng.permutation(parts.shape[1])
    signs = rng.choice([-1.0, 1.0], parts.shape[1]).astype(vector.dtype)
    return (parts[:, order] * signs).reshape(-1)


def dose_edits(directions, usual_size, positions, strength):
    """Add strength x (usual size of h at that layer) of each layer's direction."""
    def make_edit(layer):
        push = strength * usual_size[layer] * directions[layer]
        return lambda h, pos: h + np.isin(pos, positions)[:, None] * push
    return {layer: make_edit(layer) for layer in directions}


def logprob(scores, token):
    """Log-probability of one word as the next word."""
    top = scores.max()
    return round(float(scores[token] - top - np.log(np.exp(scores - top).sum())), 3)


def measure(scores, token):
    return {"rank": rank(scores, token), "logprob": logprob(scores, token)}


def dose_settings(args, layers):
    """Everything that shapes a trial. Saved in the file's first line."""
    return {"model": args.model, "band": args.band, "layers": layers, "strengths": args.strengths,
            "space": args.space, "skip": args.skip, "n_ctx": args.n_ctx, "random_direction": "shuffled within streams, same shuffle at all layers"}


def inject_doses(session, lens, args, trials):
    """For each word and strength: plant the word, then a random direction, and score the word."""
    data, opened, asked, positions = inject_prompts(session)
    layers = band_layers(lens, args.model, args.band)

    # --- Never mix trials made with different settings in one file ---
    trials.check_settings(dose_settings(args, layers))

    # --- The prompt up to the reply, and the opening words of the reply ---
    first = session.tokenize(asked)
    all_ids = session.tokenize(opened)
    assert all_ids[:len(first)] == first, "the opened reply must continue the asked prompt"
    second = all_ids[len(first):]
    if len(all_ids) > args.n_ctx:
        sys.exit(f"the prompt has {len(all_ids)} tokens: --n-ctx must be at least that")
    print(f"{len(first)} prompt tokens + {len(second)} reply tokens")

    # --- One run with nothing planted serves as strength 0 for every word ---
    residuals = session.run(asked).residuals
    usual_size = {l: float(np.linalg.norm(residuals[l][positions], axis=1).mean()) for l in layers}
    nothing_start, nothing_name = session.run_two_parts(first, second)

    words = [c["surface"] for c in data["concepts"] if one_token(session, c["surface"])]
    # every run also scores all the words it did not plant: does planting lift any word?
    tokens = {w: one_token(session, w) for w in words}
    for i, word in enumerate(words[args.skip:args.skip + args.concepts]):
        token = one_token(session, word)
        planted = one_token(session, " " + word) if args.space else token
        if planted is None:
            continue
        # --- Two directions per layer: the word's own, and a random one of the same size ---
        directions = None
        for strength in args.strengths:
            for kind in ("word", "random"):
                trial = f"{word}/{kind}/{strength}"
                if trial in trials.done or (strength == 0 and kind == "random"):
                    continue
                start = time.time()
                if strength == 0:
                    at_start, at_name = nothing_start, nothing_name
                else:
                    if directions is None:
                        own = {l: lens.concept(l, planted) for l in layers}
                        directions = {"word": own, "random": {
                            l: scramble(v, session.n_streams, seed=token) for l, v in own.items()}}
                    edits = dose_edits(directions[kind], usual_size, positions, strength)
                    at_start, at_name = session.run_two_parts(first, second, edits)
                row = {"id": trial, "word": word, "kind": kind, "strength": strength,
                       "name": measure(at_name, token), "start": measure(at_start, token),
                       "says": [session.piece(int(t)) for t in np.argsort(-at_name)[:5]],
                       "name_logprob_all": {w: logprob(at_name, t) for w, t in tokens.items()},
                       "start_logprob_all": {w: logprob(at_start, t) for w, t in tokens.items()},
                       "seconds": round(time.time() - start, 1)}
                trials.add(row)
                print(f"{i + 1:>3} {trial:<24} rank where it names the thought {row['name']['rank']:>6}, "
                      f"at the start {row['start']['rank']:>6}  says {row['says'][0]!r}  ({row['seconds']:.0f}s)")


# The words of 18 December made us choose weak strengths, so they cannot also confirm them
OLD_WORDS = "corner cook summary ox rust truck sock pier weight ear".split()


def coin_flip_p(wins, losses):
    """One-sided p: how often would fair coin flips give at least this many wins?"""
    n = wins + losses
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2 ** n


def sign_test(differences):
    d = np.asarray(differences)
    return coin_flip_p(int((d > 0).sum()), int((d < 0).sum()))


def dose_numbers(trials, words, strength):
    """Everything the rule needs, for one strength."""
    nothing = {w: trials[w, "word", 0.0] for w in words}
    get = {kind: {w: trials[w, kind, strength] for w in words} for kind in ("word", "random")}
    top = lambda kind, spot, k: np.array([get[kind][w][spot]["rank"] <= k for w in words])

    def gain(run, w):      # rise of word w at the naming spot, in the run that planted `run`
        return get["word"][run]["name_logprob_all"][w] - nothing[run]["name_logprob_all"][w]

    own = np.array([gain(w, w) for w in words])
    unplanted = np.array([np.median([gain(w, v) for v in nothing[w]["name_logprob_all"] if v != w])
                          for w in words])
    elsewhere = np.array([np.median([gain(v, w) for v in words if v != w]) for w in words])
    five, five_random = top("word", "name", 5), top("random", "name", 5)
    return {"name top 1": top("word", "name", 1).mean(), "random top 1": top("random", "name", 1).mean(),
            "start top 1": top("word", "start", 1).mean(), "name top 5": five.mean(),
            "random top 5": five_random.mean(), "start top 5": top("word", "start", 5).mean(),
            "gain": np.median(own), "gain unplanted": np.median(unplanted),
            "gain elsewhere": np.median(elsewhere),
            "random gain": np.median([get["random"][w]["name"]["logprob"] - nothing[w]["name"]["logprob"]
                                      for w in words]),
            "p top 5": coin_flip_p(int((five & ~five_random).sum()), int((five_random & ~five).sum())),
            "p unplanted": sign_test(own - unplanted), "p elsewhere": sign_test(own - elsewhere)}


def dose_verdict(n):
    """The Skeptic's rule for one strength, fixed before the run (private_notes/session_log.md)."""
    if n["name top 1"] >= 0.5 and n["random top 1"] <= 0.1 and n["start top 1"] <= 0.1:
        return "REPLICATED"
    real = (n["name top 5"] >= 0.35 and n["p top 5"] < 0.01
            and n["p unplanted"] < 0.01 and n["p elsewhere"] < 0.01)
    if not real:
        return "FAILED"
    return "PARTLY" if n["start top 5"] <= 0.1 else "GENERAL PUSH"


def inject_doses_summary(rows):
    """One table line per strength. Gains = rise in log-probability at the naming spot."""
    trials = {(r["word"], r["kind"], r["strength"]): r for r in rows if "word" in r}
    strengths = sorted({s for _, _, s in trials if s})
    finished = [w for w in dict.fromkeys(w for w, _, _ in trials) if (w, "word", 0.0) in trials
                and all((w, kind, s) in trials for kind in ("word", "random") for s in strengths)]
    new = [w for w in finished if w not in OLD_WORDS]
    for label, words in (("new words", new), ("old words, shown apart", [w for w in finished if w in OLD_WORDS])):
        if len(words) < 2 or not strengths:      # the comparisons need another word
            continue
        print(f"\n{len(words)} {label}. Share of words ranked first / in the top 5, and gains at the naming spot")
        print(f"{'strength':<9}{'naming':>12}{'random':>12}{'start':>12}{'gain':>8}{'random':>8}"
              f"{'unplanted':>11}{'elsewhere':>11}   p: top 5, unplanted, elsewhere")
        verdicts = []
        for s in strengths:
            n = dose_numbers(trials, words, s)
            verdicts.append(dose_verdict(n))
            shares = "".join(f"{n[a + ' top 1']:>6.0%} /{n[a + ' top 5']:>4.0%}" for a in ("name", "random", "start"))
            print(f"{s:<9}{shares}{n['gain']:>+8.2f}{n['random gain']:>+8.2f}{n['gain unplanted']:>+11.2f}"
                  f"{n['gain elsewhere']:>+11.2f}   {n['p top 5']:.4f}, {n['p unplanted']:.4f}, "
                  f"{n['p elsewhere']:.4f}  {verdicts[-1]}")
        if label == "new words":
            order = ("REPLICATED", "PARTLY", "GENERAL PUSH", "FAILED")
            print("RULE: " + min(verdicts, key=order.index)
                  + ("" if len(words) >= 20 else "  (not final: fewer than 20 new words)"))
    print("\nunplanted = other words in the same run; elsewhere = the same word when another word is planted")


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


def results_name(args):
    """The results file. Other strengths or the random control get a file of their own."""
    name = f"{args.test}_{args.model}_{args.band}" + ("_space" if args.space else "")
    if args.test == "inject" and args.random_control:
        name += "_random_control" + (f"_skip{args.skip}" if args.skip else "")
    if args.test == "inject" and args.strengths != sorted(STRENGTHS):
        name += "_s" + "-".join(f"{s:g}" for s in args.strengths if s)
    return name + (f"_{args.tag}" if args.tag else "")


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
    parser.add_argument("--strengths", type=float, nargs="+", default=list(STRENGTHS),
                        help="inject: how hard to push, times the usual size of h (0 is always added)")
    parser.add_argument("--random-control", action="store_true",
                        help="inject: the finer version, with a random direction of the same size")
    parser.add_argument("--tag", default="", help="inject: extra name for the results file")
    parser.add_argument("--skip", type=int, default=0,
                        help="inject with --random-control: leave out the first words (10 = the old ones)")
    parser.add_argument("--n-ctx", type=int, default=1024, help="most tokens the model can hold")
    parser.add_argument("--limit", type=int, help="inject: only this many words (a quick try)")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    if args.skip and not args.random_control:
        parser.error("--skip only works together with --random-control")
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    args.strengths = sorted({0.0, *args.strengths})
    if args.limit is not None:
        args.concepts = args.limit
    trials = Trials(results_name(args))
    test = "inject_doses" if args.test == "inject" and args.random_control else args.test
    if not args.summary:
        preset = play.MODELS[args.model]
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx)
        lens = play.Lens(preset["pack"])
        {"think": think, "inject": inject, "inject_doses": inject_doses}[test](session, lens, args, trials)
    {"think": think_summary, "inject": inject_summary,
     "inject_doses": inject_doses_summary}[test](trials.rows)


if __name__ == "__main__":
    main()
