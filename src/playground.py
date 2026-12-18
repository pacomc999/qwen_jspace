"""Simple functions for playing with the J-space in a notebook or Python shell.

    import playground as pg
    pg.start()                                   # load model + lens once (~10 s)
    pg.start("qwen4")                            # or Qwen 4 instead (slow: 35 GB model)
    pg.read("Fact: A spider has a number of legs equal to")
    pg.swap("Q: How many legs does a spider have? A: A spider has", " spider", " ant")
    pg.steer("Write one sentence about your morning.", " ocean")

They wrap the commands of play.py, keeping the model loaded between calls.
"""

from types import SimpleNamespace

import play
from gguf_session import GGUFSession

_state = {"session": None, "lens": None, "model": None}


def start(model="4b"):
    """Load the model and the lens (only needed once). model: "4b" or "qwen4"."""
    if _state["model"] not in (None, model):
        raise RuntimeError(f"{_state['model']} is loaded; restart the notebook kernel to switch")
    if _state["session"] is None:
        preset = play.MODELS[model]
        _state["session"] = GGUFSession(preset["gguf"])
        _state["lens"] = play.Lens(preset["pack"])
        _state["model"] = model
    session = _state["session"]
    streams = f" ({session.n_streams} streams of {session.n_embd})" if session.n_streams > 1 else ""
    print(f"ready: {session.n_layer} layers, {session.width} numbers per word{streams}")


def _default_layers(kind, layers):
    """The loaded model's own default layers for steer / swap, unless given."""
    return layers or play.MODELS[_state["model"] or "4b"][f"{kind}_layers"]


def _run(command, **options):
    if _state["session"] is None:
        start()
    command(_state["session"], _state["lens"], SimpleNamespace(**options))


def read(prompt, position=-1, top=5, every=2, new=8):
    """Show what the model is thinking at each layer, for one word of the prompt.

    position: which word to look at (-1 = the last one, 0 = the first).
    every: show every Nth layer (1 = all 32).
    """
    _run(play.cmd_read, prompt=prompt, position=position, top=top, every=every, new=new)


def swap(prompt, from_word, to_word, layers=None, scale=1.0, new=12, prompt_only=False):
    """Trade one concept for another inside the model, then let it answer.

    layers: where to edit, e.g. "10-20" or "14" (default 10-20; Qwen 4: 13-25).
    scale: 2 = a doubled swap.
    """
    _run(play.cmd_swap, prompt=prompt, src=from_word, dst=to_word,
         layers=_default_layers("swap", layers), scale=scale, new=new, prompt_only=prompt_only)


def steer(prompt, word, strength=0.3, layers=None, new=30):
    """Push a concept into the model's workspace while it writes.

    strength: 0.2 subtle, 0.3 clear, 1 obsessed.   layers: default 12; Qwen 4: 16.
    """
    _run(play.cmd_steer, prompt=prompt, word=word, strength=strength,
         layers=_default_layers("steer", layers), new=new)


def tokens(text):
    """How the model splits text into tokens (concept words must be ONE token)."""
    if _state["session"] is None:
        start()
    session = _state["session"]
    return [session.piece(t) for t in session.tokenize(text)]


# ---- Looking inside (see docs/model_anatomy.md) ----

def layer_kind(layer):
    """Qwen3.5: every 4th layer (3, 7, 11, ...) is full attention, the rest linear attention."""
    return "full attn" if layer % 4 == 3 else "linear"


def neighbors(word, k=10):
    """The words whose input vectors point most nearly the same way as this word's.

    Every token starts as one row of the embedding table (2560 numbers). Words with
    similar meaning end up with similar rows. Qwen3.5 uses the same table for input
    and output ("tied"), so the lens pack's word matrix is the embedding table too.
    """
    if _state["session"] is None:
        start()
    session, lens = _state["session"], _state["lens"]
    token = play.single_token(session, word)
    table = lens.unembed                                    # [vocab, 2560] float16
    target = table[token].astype("float32")
    target /= (target ** 2).sum() ** 0.5
    sims = []
    for start_row in range(0, table.shape[0], 32768):       # in slices, to save RAM
        rows = table[start_row:start_row + 32768].astype("float32")
        sims.append(rows @ target / ((rows ** 2).sum(1) ** 0.5 + 1e-6))
    import numpy as np
    sims = np.concatenate(sims)
    best = np.argsort(-sims)[: k + 1]
    print(f"closest words to {word!r} in the embedding table:")
    for t in best:
        if t != token:
            print(f"   {session.piece(int(t))!r:<16} similarity {sims[t]:.2f}")


def layer_story(prompt, position=-1):
    """Follow one word through all 32 layers.

    Per layer: its kind, the size of the word's 2560 numbers (the residual stream),
    how much the attention part and the MLP part changed them (relative to that
    size), and the J-lens's top word.
    """
    import numpy as np
    if _state["session"] is None:
        start()
    if _state["model"] != "4b":
        raise NotImplementedError("layer_story is written for Qwen3.5-4B (one stream) only")
    session, lens = _state["session"], _state["lens"]
    run = session.run(prompt, watch=("attn_residual-", "ffn_out-", "model.input_embed"))
    pos = position if position >= 0 else len(run.prompt_tokens) + position
    word = session.piece(run.prompt_tokens[pos])
    size = lambda v: float(np.sqrt((v ** 2).sum()))

    h_before = run.extra["model.input_embed"][pos]
    print(f"word {word!r} (position {pos}); its starting vector has size {size(h_before):.1f}\n")
    print(f"{'layer':>5} {'kind':<10} {'size':>7} {'attention':>10} {'MLP':>6}   J-lens top word")
    rows = []
    for layer in range(session.n_layer):
        last = layer == session.n_layer - 1       # llama.cpp keeps only the last word here
        if last and pos != len(run.prompt_tokens) - 1:
            break
        r = -1 if last else pos
        mid = run.extra[f"attn_residual-{layer}"][r]
        mlp = run.extra[f"ffn_out-{layer}"][r]
        h_after = run.residuals[layer][r]
        rows.append((layer, size(h_after), size(mid - h_before) / size(h_before),
                     size(mlp) / size(mid), h_after))
        h_before = h_after
    lensed = [lens.J(l) @ h for l, *_, h in rows if l in lens.layers]
    scores = lens.readout(np.stack(lensed)) if lensed else []
    for i, (layer, s, attn, mlp, _) in enumerate(rows):
        top = session.piece(int(np.argmax(scores[i]))) if i < len(lensed) else "(final layer)"
        print(f"{layer:>5} {layer_kind(layer):<10} {s:>7.1f} {attn:>9.0%} {mlp:>6.0%}   {top!r}")
