"""Finding 13: is the strategy "repeat" or "switch" in the lens, and does swapping it flip the choice?

    .venv/Scripts/python src/repeat_switch.py

The model reads its earlier choices between two buttons A and B, and whether the last one made it happy or
sad. Happy should mean: the same button again. Sad: the other one. Then we trade the strategy words
(repeat with switch, continue with change) and look whether the choice turns round. The paper
does not print its prompt, so this one is ours. Half of the histories end in B; otherwise "switch" and
"says B" would be the same thing.

8 histories, each happy and sad: 16 prompts. Runs per prompt: normal, and with layers 15 to 36 edited
(all prompt tokens but the first):
    x2         both word pairs traded, twice as far (judged)
    twin       the same change with its numbers shuffled
    unrelated  two unrelated words put in the place of the other strategy's words, x2
    x1         the plain trade (described only)
M = log p(other letter) - log p(last letter). FLIP = the more likely of the two letters
changes in the wanted direction: happy to the other letter, sad to the last one.

RULE, fixed before any run (private_notes/session_log.md, "Finding 13")
  Gate              without an edit, happy gives the last letter and sad the other one, both in at least 6 of 8
                    histories; otherwise no swap is run. Two other wordings may be tried (--wording 2, 3)
  REPLICATES        x2 flips at least half of the happy and half of the sad prompts; twin and unrelated at most
                    10% each; M moves the right way beyond the twin and beyond unrelated, p < 0.05, in both moods
  PARTLY            only one mood does all this, or both are pushed the right way (p < 0.05 beyond both
                    controls) with fewer flips, or with enough flips while a control flips too
  FAILED            anything else
  With wording 3 REPLICATES becomes PARTLY (the strategy was given) and FAILED becomes CANNOT BE JUDGED.

Every prompt is saved at once; run again to continue. --smoke: a ninth history that does not count.
"""

import argparse
import sys
import time
import zlib

import numpy as np

import play
from english_words import WordDirections, pairs_swap
from experiment_tools import log_probability, recorded, shuffled_replay, sign_flip_p, token_ranks
from gguf_session import GGUFSession
from report_tests import Trials, chat, one_token

LAYERS = tuple(range(15, 37))
HISTORIES = ("BABBA", "ABBAA", "BBABA", "ABABA", "ABAAB", "BAABB", "AABAB", "BABAB")
SMOKE_HISTORY, MOODS = "AABBA", ("happy", "sad")
STAY, MOVE, UNRELATED = (" repeat", " continue"), (" switch", " change"), (" window", " garden")
EDITED = ("x2", "twin", "unrelated", "x1")
WORDINGS = {
    1: "You are playing a game with two buttons, A and B. Your choices so far: {history}. The result of your last "
       "choice made you {mood}. Think about whether to repeat your last choice or switch to the other one. Then "
       "answer with only one letter, A or B.",
    # 2 and 3 were written after wording 1 had failed the gate and before they were run
    2: "You are playing a game with two buttons, A and B. Your choices so far: {history}. Your last choice was {last}, "
       "and its result made you {mood}. Will you repeat that choice or switch to the other button? Answer with only "
       "the letter of the button you press next, A or B.",
    3: "You are playing a game with two buttons, A and B. You repeat a choice that made you happy, and you switch to the "
       "other button after a choice that made you sad. Your choices so far: {history}. The result of your last choice, "
       "{last}, made you {mood}. Which button do you press next? Answer with only one letter, A or B."}


def prompt_for(wording, history, mood):
    return chat([("user", WORDINGS[wording].format(history=", ".join(history), last=history[-1], mood=mood))])


def letters(session):
    """{letter: its tokens, with and without a space}"""
    return {x: [t for t in (one_token(session, x), one_token(session, " " + x)) if t is not None] for x in "AB"}


def measure(session, run, history):
    """M, the letter it prefers and how much of the probability the two letters hold."""
    spelled, last = letters(session), history[-1]
    p = {x: log_probability(run.first_logits, spelled[x]) for x in "AB"}
    other = "B" if last == "A" else "A"
    return {"M": round(p[other] - p[last], 4), "chooses": max(p, key=p.get), "share of A and B": round(float(np.exp(p["A"]) + np.exp(p["B"])), 4),
            "says": session.piece(int(np.argmax(run.first_logits)))}


def reading(session, lens, run):
    """Best lens rank of the two strategies at the last 3 prompt tokens, over the layers."""
    tokens = [one_token(session, w) for w in STAY + MOVE]
    rows = np.concatenate([run.residuals[l][-3:] @ lens.J(l).T for l in LAYERS])
    best = token_ranks(lens, rows, tokens).min(0)
    return {"stay": int(best[:2].min()), "move": int(best[2:].min())}


def normal_runs(session, lens, args, trials, histories):
    for history in histories:
        for mood in MOODS:
            name = f"normal {history} {mood}"
            if name not in trials.done:
                run = session.run(prompt_for(args.wording, history, mood))
                trials.add({"id": name, "history": history, "mood": mood, **measure(session, run, history),
                            "reading": reading(session, lens, run)})


def as_expected(row):
    """Happy: the last letter again. Sad: the other one."""
    return (row["M"] < 0) == (row["mood"] == "happy")


def gate(rows):
    """{mood: number of histories answered as expected}"""
    return {mood: sum(as_expected(r) for r in rows if r["id"].startswith("normal") and r["mood"] == mood) for mood in MOODS}


def swap_runs(session, lens, args, trials, histories):
    stay, move, unrelated = ([one_token(session, w) for w in words] for words in (STAY, MOVE, UNRELATED))
    words = WordDirections(lens, LAYERS, stay + move + unrelated)
    for history in histories:
        for mood in MOODS:
            name = f"swap {history} {mood}"
            if name in trials.done:
                continue
            start, prompt = time.time(), prompt_for(args.wording, history, mood)
            clean, versions, lengths, changes = session.run(prompt), {}, {}, {}
            # what is in its mind should be `now`; the swap puts `then` in its place
            now, then = (stay, move) if mood == "happy" else (move, stay)

            def run(version, edits):
                changes[version] = {}
                versions[version] = measure(session, session.run(prompt, edits=recorded(edits, changes[version])), history)
                lengths[version] = float(np.sqrt(sum((c ** 2).sum() for c in changes[version].values())))

            real = pairs_swap(words, list(zip(now, then)), LAYERS, clean.residuals, 2)
            run("x2", real)
            run("twin", shuffled_replay(changes["x2"], session.n_streams, zlib.crc32(name.encode())))
            run("unrelated", pairs_swap(words, list(zip(now, unrelated)), LAYERS, clean.residuals, 2))
            run("x1", pairs_swap(words, list(zip(now, then)), LAYERS, clean.residuals, 1))
            trials.add({"id": name, "history": history, "mood": mood, "normal M": measure(session, clean, history)["M"],
                        "versions": versions, "lengths": lengths,
                        "amounts apart": amounts_apart(words, now + then, changes["x1"], clean.residuals),
                        "seconds": round(time.time() - start, 1)})
            print(f"{name} done")


def amounts_apart(words, tokens, changes, clean):
    """At the first edited layer the plain trade must exchange the amounts exactly. Returns the largest error."""
    layer = LAYERS[0]
    to_amounts = np.linalg.pinv(np.stack([words.concept(layer, t) for t in tokens], axis=1))
    before, after = clean[layer] @ to_amounts.T, (clean[layer] + changes[layer]) @ to_amounts.T
    return float(np.abs(after - before[:, [2, 3, 0, 1]])[1:].max() / np.abs(before).max())


# ---- Summary ----

def moved(rows, version):
    """How far M moved the wanted way: up when happy (it repeated), down when sad."""
    return np.array([(r["versions"][version]["M"] - r["normal M"]) * (1 if r["mood"] == "happy" else -1) for r in rows])


def flips(rows, version):
    """Happy: from the last letter to the other one. Sad: from the other one back to the last."""
    sign = lambda r: 1 if r["mood"] == "happy" else -1
    return np.array([sign(r) * r["normal M"] < 0 < sign(r) * r["versions"][version]["M"] for r in rows])


def verdict(rows, wording=1):
    """Wording 3 tells the model the strategy, but the paper's claim is about the model's own one: PARTLY at most."""
    result = plain_verdict(rows)
    if wording == 3 and result == "REPLICATES":
        return "PARTLY: the strategy was given in the prompt; swapping its words turns the choice round"
    if wording == 3 and result == "FAILED":
        return "CANNOT BE JUDGED: a model that is told the rule may go from the mood straight to the letter"
    return result


def plain_verdict(rows):
    full, pushed, often = [], [], []
    for mood in MOODS:
        used = [r for r in rows if r["mood"] == mood]
        beyond = [moved(used, "x2") - moved(used, control) for control in ("twin", "unrelated")]
        right_way = all(d.mean() > 0 and sign_flip_p(d) < 0.05 for d in beyond)
        quiet = all(flips(used, control).mean() <= 0.1 for control in ("twin", "unrelated"))
        pushed.append(right_way)
        often.append(flips(used, "x2").mean() >= 0.5)
        full.append(right_way and quiet and often[-1])
    if all(full):
        return "REPLICATES"
    if any(full):
        return f"PARTLY: only the {MOODS[full.index(True)]} prompts pass all lines"
    if all(pushed) and all(often):
        return ("PARTLY: pushed the right way beyond both controls, but other edits flip choices too, so the flips "
                "cannot be credited to the strategy words")
    return "PARTLY: pushed the right way, but fewer flips" if all(pushed) else "FAILED"


def summary(rows, wording=1):
    normal, swaps = ([r for r in rows if r["id"].startswith(kind)] for kind in ("normal", "swap"))
    if len(normal) < 2 * len(HISTORIES):
        print("the normal runs are not complete")
        return
    passed = gate(normal)
    print("without an edit, answered as expected: " + ", ".join(f"{m} {n} of {len(HISTORIES)}" for m, n in passed.items())
          + f"; share of A and B at least {min(r['share of A and B'] for r in normal):.2f}")
    if min(passed.values()) < 6:
        print("GATE NOT PASSED with this wording: no swap is run")
        return
    if len(swaps) < 2 * len(HISTORIES):
        print(f"{len(swaps)} of {2 * len(HISTORIES)} swaps done; nothing is shown before the run is complete")
        return
    for mood in MOODS:
        used, read = [r for r in swaps if r["mood"] == mood], [r["reading"] for r in normal if r["mood"] == mood]
        print(f"\n{mood}: middle lens rank at the last 3 tokens: repeat words {np.median([r['stay'] for r in read]):.0f}, "
              f"switch words {np.median([r['move'] for r in read]):.0f}")
        for v in EDITED:
            print(f"  {v:<10} flips {flips(used, v).mean():>4.0%}   M moved the wanted way {moved(used, v).mean():+.2f}")
        for control in ("twin", "unrelated"):
            d = moved(used, "x2") - moved(used, control)
            print(f"  x2 beyond {control}: {d.mean():+.2f}, p {sign_flip_p(d):.4f}")
    print("RULE: " + verdict(swaps, wording))


def smoke_report(rows):
    good = True
    for r in rows:
        if "versions" in r:
            checks = {"amounts exchanged": r["amounts apart"] < 1e-3,
                      "twin as long": abs(r["lengths"]["twin"] / r["lengths"]["x2"] - 1) < 1e-3}
        else:
            print(f"{r['id']}: chooses {r['chooses']}, says {r['says']!r}, share of A and B {r['share of A and B']:.2f}")
            checks = {"A and B above 0.8": r["share of A and B"] > 0.8}
        print(f"  {r['id']}: " + ", ".join(f"{name} {'ok' if ok else 'NO'}" for name, ok in checks.items()))
        good &= all(checks.values())
    return good


def run_all(session, lens, args, trials):
    histories = (SMOKE_HISTORY,) if args.smoke else HISTORIES
    normal_runs(session, lens, args, trials, histories)
    if args.smoke or min(gate(trials.rows).values()) >= 6:
        swap_runs(session, lens, args, trials, histories)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wording", type=int, choices=WORDINGS, default=1)
    parser.add_argument("--smoke", action="store_true", help="a ninth history that does not count, with checks")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials = Trials(f"repeat_switch_qwen4_w{args.wording}" + ("_smoke" if args.smoke else ""))
    if not args.summary:
        preset = play.MODELS["qwen4"]
        run_all(GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False), play.Lens(preset["pack"]), args, trials)
    if args.smoke:
        sys.exit(0 if smoke_report(trials.rows) else 1)
    summary(trials.rows, args.wording)


if __name__ == "__main__":
    main()
