"""Finding 13, follow-up: put the strategy of the OTHER prompt in, as the paper did.

    .venv/Scripts/python src/strategy_from_other.py --smoke
    .venv/Scripts/python src/strategy_from_other.py

repeat_switch.py traded "repeat" and "switch" within one prompt, and no choice changed. But the question names both
words, so that trade also turned the question itself round. The paper took the amounts from the other prompt instead.
Happy and sad prompts differ in one token, so token i of one matches token i of the other.

Wording 2, the same 8 histories, layers 15 to 36, all prompt tokens but the first. Versions:
    ceiling    the whole state of the other mood's normal run is put in. A check of the code, not of the finding: layers
               37 to 39 then get the other run's input, so the other choice must come out
    x2         the amounts of the four strategy words go to normal + 2 x (other prompt's amounts - normal) (judged)
    twin       the x2 change with its numbers shuffled
    unrelated  the same four amount changes laid along window, garden, pencil and river, equally long
    x1         the other prompt's amounts exactly, the paper's edit (described only)

RULE, fixed before this script (private_notes/session_log.md, "Finding 13, follow-up")
  CEILING first: if it flips fewer than 6 of 8 in either mood, the edit does not arrive as planned: stop and look for a
  bug, no status. Otherwise the lines and limits of repeat_switch.py.
  Status of finding 13: REPLICATES or PARTLY here gives partly (only with the other prompt's amounts, not with a
  plain trade). FAILED gives failed. No third edit.

Every step is saved at once; run again to continue. --smoke: a ninth history that does not count.
"""

import argparse
import sys
import zlib

import numpy as np

import play
from english_words import WordDirections
from experiment_tools import only_from, recorded, replay, shuffled_replay, sign_flip_p
from gguf_session import GGUFSession
from repeat_switch import (HISTORIES, LAYERS, MOODS, MOVE, SMOKE_HISTORY, STAY, flips, measure, moved, plain_verdict,
                           prompt_for)
from report_tests import Trials, one_token

WORDING, UNRELATED = 2, (" window", " garden", " pencil", " river")
EDITED, CEILING_NEEDED = ("x2", "twin", "unrelated", "x1"), 6


def other_mood(mood):
    return MOODS[1 - MOODS.index(mood)]


def matching(first, second):
    """Same number of tokens and exactly one different?"""
    return len(first) == len(second) and sum(a != b for a, b in zip(first, second)) == 1


def normal_runs(session, history):
    runs = {mood: session.run(prompt_for(WORDING, history, mood)) for mood in MOODS}
    if not matching(*(runs[m].prompt_tokens for m in MOODS)):
        raise RuntimeError(f"the two prompts of {history} do not match token by token")
    return runs


def whole_state(other):
    """Put the other run's state in. This must bring out the other choice, or the edit does not arrive."""
    return only_from({l: (lambda h, positions, new=other[l]: new) for l in LAYERS}, 1)


def amounts_edit(words, tokens, clean, other, scale):
    """Set the amounts of these words to normal + scale x (other prompt - normal). Everything else stays."""
    def make_edit(layer):
        V = np.stack([words.concept(layer, t) for t in tokens], axis=1)
        to_amounts = np.linalg.pinv(V)
        normal = clean[layer] @ to_amounts.T
        goal = normal + scale * (other[layer] @ to_amounts.T - normal)
        return lambda h, positions: h + (goal - h @ to_amounts.T) @ V.T
    return only_from({l: make_edit(l) for l in LAYERS}, 1)


def along_others(words, tokens, others, changes):
    """The same amount changes, but along other words, scaled to the same length per layer and token."""
    out = {}
    for layer, change in changes.items():
        V, W = (np.stack([words.concept(layer, t) for t in group], axis=1) for group in (tokens, others))
        new = change @ np.linalg.pinv(V).T @ W.T
        lengths = np.linalg.norm(change, axis=1, keepdims=True)
        out[layer] = (new * lengths / np.maximum(np.linalg.norm(new, axis=1, keepdims=True), 1e-12)).astype(np.float32)
    return out


def total(changes):
    return float(np.sqrt(sum((c.astype(np.float64) ** 2).sum() for c in changes.values())))


def ceiling_runs(session, trials, histories):
    for history in histories:
        if f"ceiling {history} {MOODS[-1]}" in trials.done:
            continue
        runs = normal_runs(session, history)
        for mood in MOODS:
            name = f"ceiling {history} {mood}"
            if name not in trials.done:
                edited = session.run(prompt_for(WORDING, history, mood), edits=whole_state(runs[other_mood(mood)].residuals))
                trials.add({"id": name, "history": history, "mood": mood, "normal M": measure(session, runs[mood], history)["M"],
                            "versions": {"ceiling": measure(session, edited, history)}})
        print(f"ceiling {history} done")


def ceiling_flips(rows):
    """{mood: how many of its prompts the whole other state turns round}"""
    used = [r for r in rows if r["id"].startswith("ceiling")]
    return {mood: int(flips([r for r in used if r["mood"] == mood], "ceiling").sum()) for mood in MOODS}


def swap_runs(session, lens, trials, histories):
    tokens, others = ([one_token(session, w) for w in group] for group in (STAY + MOVE, UNRELATED))
    words = WordDirections(lens, LAYERS, tokens + others)
    for history in histories:
        if all(f"swap {history} {mood}" in trials.done for mood in MOODS):
            continue
        runs = normal_runs(session, history)
        for mood in MOODS:
            name = f"swap {history} {mood}"
            if name in trials.done:
                continue
            clean, other, versions, changes = runs[mood].residuals, runs[other_mood(mood)].residuals, {}, {}

            def run(version, edits):
                changes[version] = {}
                edited = session.run(prompt_for(WORDING, history, mood), edits=recorded(edits, changes[version]))
                versions[version] = measure(session, edited, history)

            run("x2", amounts_edit(words, tokens, clean, other, 2))
            run("twin", shuffled_replay(changes["x2"], session.n_streams, zlib.crc32(name.encode())))
            run("unrelated", replay(along_others(words, tokens, others, changes["x2"])))
            run("x1", amounts_edit(words, tokens, clean, other, 1))
            trials.add({"id": name, "history": history, "mood": mood, "normal M": measure(session, runs[mood], history)["M"],
                        "versions": versions, "lengths": {v: total(c) for v, c in changes.items()},
                        "whole difference": total({l: (other[l] - clean[l])[1:] for l in LAYERS}),
                        "amounts apart": amounts_apart(words, tokens, changes, clean, other)})
            print(f"{name} done")


def amounts_apart(words, tokens, changes, clean, other):
    """At the first edited layer the amounts must be exactly at their goal. Returns the largest error, as a share."""
    layer = LAYERS[0]
    to_amounts = np.linalg.pinv(np.stack([words.concept(layer, t) for t in tokens], axis=1))
    normal, wanted = clean[layer] @ to_amounts.T, other[layer] @ to_amounts.T
    errors = [np.abs((clean[layer] + changes[v][layer]) @ to_amounts.T - (normal + s * (wanted - normal)))[1:].max()
              for v, s in (("x2", 2), ("x1", 1))]
    return float(max(errors) / np.abs(normal).max())


def run_all(session, lens, trials, smoke=False):
    histories = (SMOKE_HISTORY,) if smoke else HISTORIES
    ceiling_runs(session, trials, histories)
    if smoke or min(ceiling_flips(trials.rows).values()) >= CEILING_NEEDED:
        swap_runs(session, lens, trials, histories)


# ---- Summary ----

def summary(rows):
    ceilings, swaps = ([r for r in rows if r["id"].startswith(kind)] for kind in ("ceiling", "swap"))
    if len(ceilings) < 2 * len(HISTORIES):
        print("the ceiling runs are not complete")
        return
    turned = ceiling_flips(rows)
    print("the whole state of the other prompt flips: " + ", ".join(f"{m} {n} of {len(HISTORIES)}" for m, n in turned.items()))
    if min(turned.values()) < CEILING_NEEDED:
        print("NO RESULT: the edit does not arrive as planned, look for a bug")
        return
    if len(swaps) < 2 * len(HISTORIES):
        print(f"{len(swaps)} of {2 * len(HISTORIES)} swaps done; nothing is shown before the run is complete")
        return
    for mood in MOODS:
        used = [r for r in swaps if r["mood"] == mood]
        print(f"\n{mood}: ceiling moved M the wanted way {moved([r for r in ceilings if r['mood'] == mood], 'ceiling').mean():+.2f}")
        for v in EDITED:
            print(f"  {v:<10} flips {flips(used, v).mean():>4.0%}   M moved the wanted way {moved(used, v).mean():+.2f}")
        share = np.mean([r["lengths"]["x1"] / r["whole difference"] for r in used])
        print(f"  the x1 change is {share:.0%} as long as the whole difference between the two prompts")
        for control in ("twin", "unrelated"):
            d = moved(used, "x2") - moved(used, control)
            print(f"  x2 beyond {control}: {d.mean():+.2f}, p {sign_flip_p(d):.4f}")
    result = plain_verdict(swaps)
    print(f"RULE: {result}\nfinding 13: " + ("failed" if result == "FAILED" else
          "partly: only with the other prompt's amounts, not with a plain trade"))


def smoke_report(rows):
    good, normal = True, {r["mood"]: r["normal M"] for r in rows if r["id"].startswith("ceiling")}
    for r in rows:
        if r["id"].startswith("ceiling"):
            apart = abs(r["versions"]["ceiling"]["M"] - normal[other_mood(r["mood"])])
            print(f"  {r['id']}: M apart from the other mood's normal run {apart:.3f} {'ok' if apart < 1 else 'NO'}")
            good &= apart < 1
        else:
            size = r["lengths"]
            checks = {"amounts at their goal": r["amounts apart"] < 1e-3,
                      "controls as long": max(abs(size[v] / size["x2"] - 1) for v in ("twin", "unrelated")) < 1e-3}
            print(f"  {r['id']}: " + ", ".join(f"{name} {'ok' if ok else 'NO'}" for name, ok in checks.items()))
            good &= all(checks.values())
    print("  the two prompts match token by token ok")         # normal_runs stops the script otherwise
    return good


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="a ninth history that does not count, with checks")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials = Trials("strategy_from_other_qwen4" + ("_smoke" if args.smoke else ""))
    if not args.summary:
        preset = play.MODELS["qwen4"]
        run_all(GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False), play.Lens(preset["pack"]), trials, args.smoke)
    if args.smoke:
        sys.exit(0 if smoke_report(trials.rows) else 1)
    summary(trials.rows)


if __name__ == "__main__":
    main()
