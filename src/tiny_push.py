"""How much do the model's answers wobble from rounding alone? The noise floor for all edit tests.

    .venv/Scripts/python src/tiny_push.py --model qwen4

20 short two-step questions. Each is read normally, and then with a random push of one ten millionth
of h (1e-7) after layer 1, at every word: about the size of one rounding step, with no meaning at all.
Whatever changes in log p(new answer) - log p(old answer) is noise. An edit test can only claim
differences clearly larger than this.
The first 5 questions are also read twice without a push: that must give exactly the same numbers.

No pass or fail: this measures a spread. Every run is saved at once in results/report_tests/; run
again to continue, --summary to only print the totals.
"""

import argparse
import sys
import time

import numpy as np

import play
from experiment_tools import answer_starts, log_probability, run_to_answer
from gguf_session import GGUFSession
from prefix_test import load_questions
from report_tests import Trials

LAYER, SIZE, REPEATS = 1, 1e-7, 5


def push(seed, moved):
    """A random push of SIZE times the length of h at every word. moved: share of numbers changed."""
    def edit(h, positions):
        direction = np.random.default_rng(seed).normal(size=h.shape)
        direction *= SIZE * np.linalg.norm(h, axis=1, keepdims=True) / np.linalg.norm(direction, axis=1, keepdims=True)
        new = (h.astype(np.float64) + direction).astype(np.float32)
        moved.append(float(np.mean(new != h)))
        return new
    return {LAYER: edit}


def measured(session, run, new, old):
    top = int(np.argmax(run.first_logits))
    return {"log p new": log_probability(run.first_logits, new), "log p old": log_probability(run.first_logits, old),
            "top": top, "top word": session.piece(top)}


def run_all(session, args, trials):
    trials.check_settings({"model": args.model, "layer": LAYER, "size": SIZE, "n_ctx": args.n_ctx, "repack": False})
    counted = 0
    for question in load_questions():
        if counted == args.limit:
            break
        old, new = (answer_starts(session, question[k]) for k in ("answer", "swap_answer"))
        if set(old) & set(new):
            continue
        counted += 1
        names = ["normal"] + (["repeat"] if counted <= REPEATS else []) + [f"push {s}" for s in range(args.seeds)]
        if all(f"{question['name']}/{name}" in trials.done for name in names):
            continue
        start, moved = time.time(), []
        prompt, clean = run_to_answer(session, question["prompt"].rstrip(), 0)
        for name in names:
            edits = push(int(name[5:]), moved) if name.startswith("push") else None
            run = clean if name == "normal" else session.run(prompt, 0, edits=edits)
            if f"{question['name']}/{name}" not in trials.done:
                trials.add({"id": f"{question['name']}/{name}", "question": question["name"], "run": name,
                            "prompt": prompt, **measured(session, run, new, old),
                            "share of numbers moved": round(moved[-1], 3) if edits else 0.0})
        print(f"{counted:>3} {question['name']:<34} ({time.time() - start:.0f}s)")


def summary(rows):
    normal = {r["question"]: r for r in rows if r.get("run") == "normal"}
    gap = lambda r: r["log p new"] - r["log p old"]
    for kind, title in (("repeat", "read twice, no push"), ("push", "tiny random push")):
        used = [r for r in rows if r.get("run", "").startswith(kind) and r["question"] in normal]
        if not used:
            continue
        print(f"\n{title}: {len(used)} runs of {len({r['question'] for r in used})} questions")
        for name, value in (("log p new - log p old", gap), ("log p new", lambda r: r["log p new"]),
                            ("log p old", lambda r: r["log p old"])):
            change = np.array([value(r) - value(normal[r["question"]]) for r in used])
            print(f"  change in {name:<22} mean {change.mean():+.3f}  typical size (root mean square) "
                  f"{np.sqrt(np.mean(change ** 2)):.3f}  largest {np.abs(change).max():.3f}")
        flips = [r["top"] != normal[r["question"]]["top"] for r in used]
        print(f"  top word changed in {sum(flips)} of {len(flips)}")
        if kind == "push":
            print(f"  numbers of h that really moved: {np.mean([r['share of numbers moved'] for r in used]):.0%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=play.MODELS, default="qwen4")
    parser.add_argument("--limit", type=int, default=20, help="how many questions")
    parser.add_argument("--seeds", type=int, default=2, help="random pushes per question")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--tag", default="", help="extra name for the results file")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials = Trials(f"tiny_push_{args.model}" + (f"_{args.tag}" if args.tag else ""))
    if not args.summary:
        session = GGUFSession(play.MODELS[args.model]["gguf"], n_ctx=args.n_ctx, repack=False)
        run_all(session, args, trials)
    summary(trials.rows)


if __name__ == "__main__":
    main()
