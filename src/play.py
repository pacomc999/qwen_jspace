"""Play with the J-space of a compressed (GGUF) model on the laptop: read, steer, swap.

Runs on llama.cpp + numpy only (no PyTorch). Needs a lens pack made once with
export_lens_pack.py. Examples (from the project root):

    python src/play.py read  "Q: How many legs does a spider have? A: A spider has"
    python src/play.py swap  "Q: How many legs does a spider have? A: A spider has" --from " spider" --to " ant"
    python src/play.py steer "Write one sentence about your morning." --word " ocean"
    python src/play.py --model qwen4 read "The capital of France is"

How it works, in plain words: laptop/README.md.

Words need their leading space (" ant", not "ant") and must be a single token.

The maths (see docs/report.md, section 2.5):
    concept vector  v_t = J_l^T (gamma * W_U[t])    the direction at layer l that the lens
                                                    reads as "about to say word t"
    steer           h <- h + strength * |h| * v_t / |v_t|
    swap            c = V^+ h,  h <- h + scale * V (swapped(c) - c),  V = [v_from, v_to]
                    (c from the unedited run, so layers cannot undo each other: swap_edits)
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from gguf_session import GGUFSession

ROOT = Path(__file__).resolve().parents[1]

# The models we can play with: model file, lens pack, and where edits work best
MODELS = {
    "4b": dict(
        gguf=ROOT / "laptop" / "models" / "Qwen3.5-4B-Q4_K_M.gguf",
        pack=ROOT / "laptop" / "lens_packs" / "qwen3.5-4b.npz",
        steer_layers="12", swap_layers="10-20"),
    "qwen4": dict(
        gguf=ROOT / "laptop" / "models" / "qwen4" / "UD-Q4_K_M" / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        pack=ROOT / "laptop" / "lens_packs" / "qwen4-35b-a3b",
        steer_layers="16", swap_layers="13-25"),   # the middle third of 40 layers
}
DEFAULT_GGUF, DEFAULT_PACK = MODELS["4b"]["gguf"], MODELS["4b"]["pack"]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class Lens:
    """A lens pack: per-layer J matrices and the readout.

    Two kinds of model:
      one stream (Qwen 3.5)   h is d wide; readout = W_U norm(x)
      four streams (Qwen 4)   h is 4 d wide; J_l maps it to the final mixer's output,
                              which is already normalised, so readout = W_U x; the
                              logit lens needs the mixer itself (mix_streams)
    """

    def __init__(self, path):
        path = Path(path)
        if path.is_dir():   # folder of .npy files: memory-mapped, read from disk on use
            pack = {f.stem: np.load(f, mmap_mode="r") for f in path.glob("*.npy")}
        else:
            pack = np.load(path)
        self.layers = [int(l) for l in pack["layers"]]
        self._jacobians = pack["jacobians"]            # float16, turned to float32 on use
        self.unembed = pack["unembed"]                 # [vocab, d] float16 (1.3 GB for 4B)
        self.eps = float(pack["eps"])
        self.gamma = pack["gamma"].astype(np.float32) if "gamma" in pack else None
        self.mixer = None
        if "mixer_norm" in pack:
            self.mixer = {k: np.asarray(pack[f"mixer_{k}"], np.float32) for k in ("norm", "down", "up")}

    def J(self, layer):
        return self._jacobians[self.layers.index(layer)].astype(np.float32)

    def mix_streams(self, h):
        """Qwen 4's final mixer, as llama.cpp runs it: rows [n, 4 d] -> [n, d].

        Normalise each stream, scale it, gate every number with a sigmoid from a
        small two-layer net, then average the 4 streams.
        """
        norm, down, up = self.mixer["norm"], self.mixer["down"], self.mixer["up"]
        streams, d = norm.shape
        x = h.reshape(len(h), streams, d)
        xn = norm * x / np.sqrt((x * x).mean(-1, keepdims=True) + self.eps)
        xn = xn.reshape(len(h), streams * d)
        low = xn @ down.T / streams
        gate = (low * sigmoid(low)) @ up.T                 # silu, then up
        gated = (xn * sigmoid(gate)).reshape(len(h), streams, d)
        return gated.mean(1)

    def to_final(self, h):
        """Residual rows h as the last step sees them (the logit lens): Qwen 4 mixes streams."""
        return self.mix_streams(h) if self.mixer else h

    def readout(self, x, chunk=32768):
        """Word scores for final rows x [rows, d]: W_U norm(x), or W_U x for Qwen 4.

        The word matrix stays float16 in memory; each slice of words is turned
        into float32 only while it is used (saves about 1.3 GB of RAM on the 4B).
        Pass many rows at once: the cost is mostly this conversion, not the rows.
        """
        if self.gamma is not None:
            x = self.gamma * x / np.sqrt((x * x).mean(-1, keepdims=True) + self.eps)
        scores = np.empty((x.shape[0], self.unembed.shape[0]), dtype=np.float32)
        for start in range(0, self.unembed.shape[0], chunk):
            words = self.unembed[start:start + chunk].astype(np.float32)
            scores[:, start:start + chunk] = x @ words.T
        return scores

    def concept(self, layer, token):
        """The J-lens vector of one word at one layer (unit length, as wide as h)."""
        word = self.unembed[token].astype(np.float32)
        if self.gamma is not None:
            word = self.gamma * word
        v = self.J(layer).T @ word
        return v / np.linalg.norm(v)


# ---- Helpers ----

def single_token(session, word):
    """The token id of a word, refusing words that split into several tokens."""
    ids = session.tokenize(word)
    if len(ids) != 1:
        sys.exit(f"{word!r} is {len(ids)} tokens {[session.piece(i) for i in ids]}; "
                 "pick a word that is one token (with its leading space)")
    return ids[0]


def top_words(session, scores, k):
    return ", ".join(repr(session.piece(int(i))) for i in np.argsort(-scores)[:k])


def parse_layers(text, lens):
    """'12' -> [12];  '8-14' -> [8, ..., 14];  'all' -> every lens layer."""
    if text == "all":
        return list(lens.layers)
    if "-" in text:
        first, last = (int(x) for x in text.split("-"))
        return [l for l in lens.layers if first <= l <= last]
    return [int(text)]


def print_answers(before, after, label):
    print(f"\nnormal answer:   {before.text!r}")
    print(f"{label + ':':<16} {after.text!r}")


# ---- The three commands ----

def cmd_read(session, lens, args):
    """Top J-lens words at every layer for one token position."""
    run = session.run(args.prompt, max_new_tokens=args.new)
    pos = args.position
    token = session.piece(run.prompt_tokens[pos])
    print(f"\nReading token {token!r} (position {pos}); model continues: {run.text!r}\n")
    print(f"{'layer':>5} | {'J-lens (workspace)':<55} | logit lens")

    # One readout for all layers at once: rows = [J h for each layer] + [logit lens rows]
    layers = lens.layers[:: args.every]
    residuals = [run.residuals[layer][pos] for layer in layers]
    rows = [lens.J(layer) @ h for layer, h in zip(layers, residuals)]
    rows += list(lens.to_final(np.stack(residuals)))
    scores = lens.readout(np.stack(rows))
    n = len(layers)
    for i, layer in enumerate(layers):
        print(f"{layer:>5} | {top_words(session, scores[i], args.top)[:55]:<55} | "
              f"{top_words(session, scores[n + i], args.top)[:55]}")


def cmd_steer(session, lens, args):
    """Push a word into the workspace and see how the answer changes."""
    token = single_token(session, args.word)
    vectors = {l: lens.concept(l, token) for l in parse_layers(args.layers, lens)}

    def make_edit(v):
        def edit(h, positions):
            size = np.linalg.norm(h, axis=-1, keepdims=True)
            return h + args.strength * size * v
        return edit

    before = session.run(args.prompt, args.new)
    after = session.run(args.prompt, args.new, edits={l: make_edit(v) for l, v in vectors.items()})
    print_answers(before, after, f"steered {args.word!r}")


def swap_edits(lens, src, dst, layers, clean, scale=1.0):
    """The edits for a swap at several layers: {layer: edit function} for session.run.

    Swapping the CURRENT amounts at every layer would undo itself: layer 11 would swap
    back what layer 10 just swapped. So each layer gets fixed target amounts instead:
      prompt words  the amounts of the normal, unedited run (clean = its residuals), exchanged
      new words     there is no normal run to look at, so exchange only while there is still
                    more of src than of dst (true before a swap, false after it)
    """
    def make_edit(layer):
        V = np.stack([lens.concept(layer, src), lens.concept(layer, dst)], axis=1)   # [d, 2]
        V_pinv = np.linalg.pinv(V)                                                   # [2, d]
        normal = clean[layer] @ V_pinv.T         # [prompt words, 2]: how much of each word
        prompt_goal = normal + scale * (normal[:, ::-1] - normal)

        def edit(h, positions):
            c = h @ V_pinv.T
            positions = np.asarray(positions)
            goal = np.where(c[:, :1] > c[:, 1:], c + scale * (c[:, ::-1] - c), c)
            # the last layer keeps only the final prompt word, so count rows from the end
            in_prompt = positions < n_prompt
            goal[in_prompt] = prompt_goal[positions[in_prompt] - n_prompt]
            return h + (goal - c) @ V.T
        return edit

    n_prompt = max(len(h) for h in clean.values())
    return {layer: make_edit(layer) for layer in layers}


def cmd_swap(session, lens, args):
    """Trade the amounts of two words in the workspace (spider <-> ant)."""
    src, dst = single_token(session, args.src), single_token(session, args.dst)
    layers = parse_layers(args.layers, lens)
    before = session.run(args.prompt, args.new)
    edits = swap_edits(lens, src, dst, layers, before.residuals, args.scale)
    after = session.run(args.prompt, args.new, edits=edits, edit_new_tokens=not args.prompt_only)
    print_answers(before, after, f"{args.src.strip()} -> {args.dst.strip()}")


# ---- Command line ----

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, default="4b",
                        help="4b = Qwen3.5-4B (fast); qwen4 = Qwen4-35B-A3B (slow, 4 streams)")
    parser.add_argument("--gguf", help="model file (default: the --model's)")
    parser.add_argument("--pack", help="lens pack, .npz file or folder (default: the --model's)")
    sub = parser.add_subparsers(dest="command", required=True)

    read = sub.add_parser("read", help="show the workspace layer by layer")
    read.add_argument("prompt")
    read.add_argument("--position", type=int, default=-1)
    read.add_argument("--top", type=int, default=5)
    read.add_argument("--every", type=int, default=1)
    read.add_argument("--new", type=int, default=8, help="words to generate after the prompt")

    steer = sub.add_parser("steer", help="push a word into the workspace")
    steer.add_argument("prompt")
    steer.add_argument("--word", required=True)
    steer.add_argument("--strength", type=float, default=0.3,
                       help="times the residual size (0.3 gentle, 1 obsessed)")
    steer.add_argument("--layers", help="e.g. 10, 8-14 or all (default: 12; Qwen 4: 16)")
    steer.add_argument("--new", type=int, default=30)

    swap = sub.add_parser("swap", help="exchange two words in the workspace")
    swap.add_argument("prompt")
    swap.add_argument("--from", dest="src", required=True)
    swap.add_argument("--to", dest="dst", required=True)
    swap.add_argument("--scale", type=float, default=1.0, help="2 = 'doubled' swap")
    swap.add_argument("--layers", help="default: 10-20; Qwen 4: 13-25")
    swap.add_argument("--prompt-only", action="store_true", help="do not edit new words")
    swap.add_argument("--new", type=int, default=12)

    args = parser.parse_args()
    preset = MODELS[args.model]
    if getattr(args, "layers", "unused") is None:     # steer / swap: the model's own default
        args.layers = preset[f"{args.command}_layers"]
    sys.stdout.reconfigure(encoding="utf-8")   # tokens include Chinese and symbols
    session = GGUFSession(args.gguf or preset["gguf"])
    lens = Lens(args.pack or preset["pack"])
    {"read": cmd_read, "steer": cmd_steer, "swap": cmd_swap}[args.command](session, lens, args)


if __name__ == "__main__":
    main()
