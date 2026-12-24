"""Why do scores shift when Qwen 4 reads a prompt in two parts? (needs the model, about 2 minutes)

    .venv/Scripts/python tests/check_split_decode.py
    .venv/Scripts/python tests/check_split_decode.py --repack      # the same with repacked weights

Every generated word is a separate decode, so a real fault here would touch all our tests.
Suspects, and how this tells them apart:

  lost n-gram lookup  Qwen 4 looks up each word together with the 2 before it (layer 1). The looked
                      up numbers involve no rounding, so whole and split must be EXACTLY equal.
  lost memory         linear attention (layers 0, 1, 2, 4, ...) and the n-gram history carry a state
                      across the border. If lost, words right AFTER the border are far off already in
                      layers 0 to 2. For scale we also lose it on purpose ("no history").
  rounding            batches of another size round differently. Words BEFORE the border then differ
                      as well, although nothing after them can reach them. The differences start tiny
                      and grow, helped by words being sent to other experts.
  small push          last check: a whole run with a tiny random push at layer 1, as big as the
                      split's own difference there. If the scores shift as much, the model is simply
                      that sensitive, and the split does nothing special.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import play  # noqa: E402
from gguf_session import GGUFSession  # noqa: E402
from report_tests import inject_prompts  # noqa: E402

WATCH = ("ple_embd", "ffn_moe_logits-")
SHOWN = (0, 1, 2, 3, 7, 15, 23, 31, 38)
REACH = 9            # the n-gram history looks back 9 words at most
EXPERTS = 8          # experts used per word


# ---- Running a prompt in pieces, catching everything ----

def run_pieces(session, pieces, edits=None):
    """Read the pieces one after the other. Returns residuals, lookups, expert scores, scores."""
    session.api.llama_memory_clear(session.api.llama_get_memory(session.ctx), True)
    session._edits, session._watch = dict(edits or {}), WATCH
    layers, extra, position = {}, {}, 0
    try:
        for piece in pieces:
            session._residuals, session._extra, session._capture = {}, {}, True
            session._decode(piece, position)
            position += len(piece)
            for layer, h in session._residuals.items():
                layers.setdefault(layer, []).append(h)
            for name, h in session._extra.items():
                extra.setdefault(name, []).append(h)
    finally:
        session._capture, session._edits, session._watch = False, {}, ()
    last = max(layers)           # the last layer keeps only the final word: leave it out
    return {"h": {l: np.concatenate(v) for l, v in layers.items() if l != last},
            "lookup": np.concatenate(extra["ple_embd"]) if "ple_embd" in extra else None,
            "experts": {n: np.concatenate(v) for n, v in extra.items()
                        if n.startswith("ffn_moe_logits-") and n[15:].isdigit() and int(n[15:]) != last},
            "scores": session._last_logits()}


# ---- Comparing with the whole run ----

def difference(whole, other, first=0):
    """Size of the difference per layer and word, relative to h. first: skipped words of whole."""
    return {l: np.linalg.norm(whole["h"][l][first:] - h, axis=1)
            / np.linalg.norm(whole["h"][l][first:], axis=1) for l, h in other["h"].items()}


def other_experts(whole, other):
    """Per word: share of layers where at least one of the 8 experts differs."""
    chosen = lambda scores: np.sort(np.argpartition(-scores, EXPERTS, axis=1)[:, :EXPERTS], axis=1)
    changed = [(chosen(whole["experts"][n]) != chosen(s)).any(1) for n, s in other["experts"].items()]
    return np.mean(changed, axis=0) if changed else None


def score_shift(a, b):
    """How much the next-word scores move, in several ways."""
    log = lambda x: x - x.max() - np.log(np.exp(x - x.max()).sum())
    la, lb = log(a.astype(np.float64)), log(b.astype(np.float64))
    top = np.argsort(-a)[:100]
    return (f"largest shift {np.abs(a - b).max():.2f}, typical log-probability shift {np.std(la - lb):.3f}, "
            f"top 100 words {np.abs(la - lb)[top].mean():.3f}, KL {float((np.exp(la) * (la - lb)).sum()):.4f}, "
            f"same top word {int(a.argmax()) == int(b.argmax())}")


def zones(n, border):
    """Word groups: before the border, just after it, and further on."""
    where = np.arange(n)
    groups = {"before": where < border, "just after": (where >= border) & (where < border + REACH),
              "later": where >= border + REACH}
    return {name: mask for name, mask in groups.items() if mask.any()}


def show_split(name, whole, split, border):
    diff = difference(whole, split)
    n = len(diff[0])
    print(f"\n{name}\n  scores: {score_shift(whole['scores'], split['scores'])}")
    if whole["lookup"] is None or split["lookup"] is None:
        print("  n-gram lookup: not seen (tensor name not found), no answer")
    else:
        same = (whole["lookup"] == split["lookup"]).all(1)
        print(f"  n-gram lookup: {'EXACTLY equal' if same.all() else f'DIFFERS at words {np.where(~same)[0].tolist()}'}")
    print("  difference relative to h, median per word group" + "".join(f"{'layer ' + str(l):>10}" for l in SHOWN if l in diff))
    moved = other_experts(whole, split)
    for zone, mask in zones(n, border).items():
        cells = "".join(f"{np.median(diff[l][mask]):>10.1e}" for l in SHOWN if l in diff)
        routed = "" if moved is None else f"   other experts in {moved[mask].mean():.0%} of layers"
        print(f"  {zone:<12}({mask.sum():>3} words){'':<27}{cells}{routed}")
    return diff


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=play.MODELS, default="qwen4")
    parser.add_argument("--repack", action="store_true", help="use repacked weights (needs 9 GB)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    start = time.time()
    session = GGUFSession(play.MODELS[args.model]["gguf"], n_ctx=256, repack=args.repack)
    _, opened, asked, _ = inject_prompts(session)
    tokens, border = session.tokenize(opened), len(session.tokenize(asked))
    n = len(tokens)
    whole = run_pieces(session, [tokens])
    print(f"{n} words, repack {args.repack}, loaded and read once in {time.time() - start:.0f}s")

    # --- Four ways to cut the same prompt ---
    middle = n // 2
    first = show_split(f"cut at the reply ({border} + {n - border})", whole,
                       run_pieces(session, [tokens[:border], tokens[border:]]), border)
    show_split(f"cut in the middle ({middle} + {n - middle})", whole,
               run_pieces(session, [tokens[:middle], tokens[middle:]]), middle)
    show_split("last word alone", whole, run_pieces(session, [tokens[:-1], tokens[-1:]]), n - 1)
    show_split("last 8 words one by one, as when writing", whole,
               run_pieces(session, [tokens[:-8]] + [[t] for t in tokens[-8:]]), n - 8)

    # --- For scale: history really lost. Only layers before the first normal attention (3) count ---
    alone = difference(whole, run_pieces(session, [tokens[border:]]), first=border)
    print("\nno history on purpose, words after the reply border, against the real cut there:")
    for layer in (0, 1, 2):
        print(f"  layer {layer}: history lost {np.median(alone[layer][:REACH]):.1e}, "
              f"real cut {np.median(first[layer][border:border + REACH]):.1e}")

    # --- Is the model just this sensitive? ---
    size = max(float(np.median(first[1])), 1e-7)
    noise = np.random.default_rng(0).normal(size=(n, session.width)).astype(np.float32)
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    push = {1: lambda h, pos: h + size * np.linalg.norm(h, axis=1, keepdims=True) * noise[np.asarray(pos)]}
    pushed = run_pieces(session, [tokens], push)
    print(f"\nwhole prompt with a random push of {size:.1e} at layer 1\n"
          f"  scores: {score_shift(whole['scores'], pushed['scores'])}")
    moved = other_experts(whole, pushed)
    if moved is not None:
        print(f"  other experts in {moved.mean():.0%} of layers")
    print(f"\ntotal {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
