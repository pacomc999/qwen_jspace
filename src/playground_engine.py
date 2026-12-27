"""The engine behind the playground page (playground_ui.py): read the J-space, edit it, answer again.

No web code here. One Playground object holds the loaded model, the lens and the last normal run.

An edit is a small dictionary, as the page sends it:
    kind       "swap"    trade the amounts of two words            tokens = [old, new]
               "remove"  take the directions of some words out     tokens = [word, spelling, ...]
               "add"     push a word in                            tokens = [word]
               "clear"   take out the top words the lens reads at each place, whatever they are
    first, last   the layers it acts on
    strength      swap: 1 = exact trade, 2 = double; add: share of the state's size; clear: how many words
    positions     prompt words it acts on (None = all). The very first token is never edited:
                  its state is huge and the lens was not fitted there.
    writing       also act on the words the model writes afterwards?
"""

import ctypes
import sys

import numpy as np

from experiment_tools import shuffled_replay, span_of_words, word_slices
from gguf_session import GGUFSession
from play import MODELS, Lens, swap_edits
from report_tests import chat

MAX_PROMPT, MAX_NEW, TOP = 200, 200, 12        # tokens, tokens, words kept per cell

# Qwen 4 is bigger than the RAM. With this limit its pages stay free for other programs to take.
MEMORY_LIMIT_GB = {"qwen4": 5, "4b": None}


class PlaygroundError(Exception):
    """Something the user can fix. The page shows the message as it is."""


class Stopped(Exception):
    """The user pressed Stop."""


def limit_memory(gigabytes):
    """Limit how much RAM this program may occupy (Windows only). None = no limit."""
    if gigabytes is None or sys.platform != "win32":
        return
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessWorkingSetSizeEx.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_ulong]
    soft_min, hard_max = 0x2, 0x4
    kernel.SetProcessWorkingSetSizeEx(kernel.GetCurrentProcess(), 64 * 1024 ** 2,
                                      int(gigabytes * 1024 ** 3), soft_min | hard_max)


# ---- Reading: the top words of every cell ----

def top_words(lens, rows, k, progress):
    """For each row: its k best word ids and how far each stands out (in standard deviations)."""
    n, vocab = len(rows), lens.unembed.shape[0]
    best_ids, best = np.zeros((n, 0), int), np.zeros((n, 0), np.float32)
    total, squares = np.zeros(n), np.zeros(n)
    for start, scores in word_slices(lens, rows, 4096):
        ids = np.argpartition(-scores, k - 1, axis=1)[:, :k] if scores.shape[1] > k else \
            np.tile(np.arange(scores.shape[1]), (n, 1))
        best = np.concatenate([best, np.take_along_axis(scores, ids, 1)], axis=1)
        best_ids = np.concatenate([best_ids, ids + start], axis=1)
        order = np.argsort(-best, axis=1)[:, :k]
        best, best_ids = np.take_along_axis(best, order, 1), np.take_along_axis(best_ids, order, 1)
        total += scores.sum(1, dtype=np.float64)
        squares += np.einsum("ij,ij->i", scores, scores, dtype=np.float64)
        progress((start + scores.shape[1]) / vocab)
    mean = total / vocab
    spread = np.sqrt(np.maximum(squares / vocab - mean ** 2, 1e-12))
    return best_ids, (best - mean[:, None]) / spread[:, None]


def best_place(lens, rows, tokens, progress):
    """Place among all words (1 = top) of the best of these spellings, for each row."""
    target = (rows @ lens.unembed[np.asarray(tokens)].astype(np.float32).T).max(1, keepdims=True)
    better = np.zeros(len(rows), int)
    for start, scores in word_slices(lens, rows, 4096):
        # the tiny margin stops rounding from ranking a word above itself
        better += (scores > target + 1e-3).sum(1)
        progress((start + scores.shape[1]) / lens.unembed.shape[0])
    return better + 1


def lens_rows(lens, states):
    """What the lens hands to the word matrix, for every cell: (rows, [(layer, position), ...]).

    The last layer only has the final prompt word: llama.cpp drops the others there.
    """
    rows, cells = [], []
    n_prompt = max(len(h) for h in states.values())
    for layer in lens.layers:
        if layer not in states:
            continue
        h = states[layer]
        rows.append(h @ lens.J(layer).T)
        cells += [(layer, p) for p in range(n_prompt - len(h), n_prompt)]
    rows = np.concatenate(rows)
    if lens.gamma is not None:             # one-stream models: the final norm comes first
        rows = lens.gamma * rows / np.sqrt((rows * rows).mean(-1, keepdims=True) + lens.eps)
    return rows, cells


# ---- Edits ----

def raw_edit(lens, edit, layer, clean, top_ids):
    """fn(h, positions) -> new h for one edit at one layer, before choosing the positions."""
    kind, tokens, strength = edit["kind"], edit["tokens"], edit["strength"]
    if kind == "swap":
        return swap_edits(lens, tokens[0], tokens[1], [layer], clean, strength)[layer]
    if kind == "add":
        direction = lens.concept(layer, tokens[0])
        return lambda h, positions: h + strength * np.linalg.norm(h, axis=-1, keepdims=True) * direction
    if kind == "remove":
        base = span_of_words((lens,), layer, tokens)
        return lambda h, positions: h - (h @ base) @ base.T

    # --- clear: every prompt word has its own list of words to take out ---
    count = int(strength)
    jacobian = lens.J(layer)
    bases = {}
    for (cell_layer, position), ids in top_ids.items():
        if cell_layer == layer and position > 0:
            words = lens.unembed[ids[:count]].astype(np.float32)
            if lens.gamma is not None:
                words = words * lens.gamma
            directions = (words @ jacobian).T
            bases[position] = np.linalg.qr(directions / np.linalg.norm(directions, axis=0))[0]

    def clear(h, positions):
        new = h.copy()
        for row, position in enumerate(positions):
            if position in bases:
                new[row] -= bases[position] @ (bases[position].T @ h[row])
        return new
    return clear


def only_at(function, positions, writing, n_prompt):
    """The same edit, but only on the chosen prompt words (and on new words if writing)."""
    chosen = set(range(1, n_prompt)) if positions is None else set(positions) - {0}

    def limited(h, where):
        mask = np.array([(p in chosen) if p < n_prompt else writing for p in where])
        if not mask.any():
            return h
        return np.where(mask[:, None], function(h, where), h).astype(np.float32)
    return limited


def build_edits(lens, edits, clean, top_ids):
    """All edits together: {layer: fn}. In one layer they act one after the other, in card order."""
    n_prompt = max(len(h) for h in clean.values())
    steps = {}
    for edit in edits:
        for layer in range(edit["first"], edit["last"] + 1):
            if layer in lens.layers and layer in clean:
                function = raw_edit(lens, edit, layer, clean, top_ids)
                writing = edit["writing"] and edit["kind"] != "clear"
                steps.setdefault(layer, []).append(only_at(function, edit["positions"], writing, n_prompt))

    def chain(functions):
        def run_all(h, positions):
            for function in functions:
                h = function(h, positions)
            return h
        return run_all
    return {layer: chain(functions) for layer, functions in steps.items()}


def remember_states(edits, before, after):
    """The same edits, but they also store the prompt's states before and after each edit."""
    def watch(layer, edit):
        def watched(h, positions):
            new = edit(h, positions)
            if layer not in after:              # the first call is the prompt
                before[layer], after[layer] = h.copy(), np.array(new)
            return new
        return watched
    return {layer: watch(layer, edit) for layer, edit in edits.items()}


def check_edits(edits, lens, n_prompt):
    """Refuse edits that make no sense, with a message for the page."""
    needed = {"swap": 2, "remove": 1, "add": 1, "clear": 0}
    for number, edit in enumerate(edits, 1):
        if edit["kind"] not in needed:
            raise PlaygroundError(f"Edit {number}: unknown kind.")
        if len(edit["tokens"]) < needed[edit["kind"]]:
            raise PlaygroundError(f"Edit {number} still needs a word.")
        if any(not 0 <= t < lens.unembed.shape[0] for t in edit["tokens"]):
            raise PlaygroundError(f"Edit {number}: this word is not in the lens.")
        if edit["kind"] == "swap" and edit["tokens"][0] == edit["tokens"][1]:
            raise PlaygroundError(f"Edit {number} swaps a word with itself.")
        if edit["kind"] == "clear" and not 1 <= edit["strength"] <= TOP:
            raise PlaygroundError(f"Edit {number}: choose 1 to {TOP} words.")
        if edit["first"] > edit["last"]:
            raise PlaygroundError(f"Edit {number}: the first layer comes after the last one.")
        if edit["positions"] is not None and not any(0 < p < n_prompt for p in edit["positions"]):
            raise PlaygroundError(f"Edit {number} has no prompt word to act on. Choose words, or all of them.")


# ---- The playground itself ----

class Playground:
    def __init__(self):
        self.model = self.session = self.lens = None
        self.forget()

    def forget(self):
        """Drop the last runs (new prompt)."""
        self.key, self.normal, self.maps, self.states = None, None, {}, {}
        self.top_ids = {}

    def load(self, model):
        """Load a model and its lens. Only once: llama.cpp crashes on a second model in one program."""
        preset = MODELS[model]
        if not preset["gguf"].exists() or not preset["pack"].exists():
            raise PlaygroundError("The files of this model are not on this computer. See laptop/README.md.")
        limit_memory(MEMORY_LIMIT_GB[model])
        self.session, self.lens = GGUFSession(preset["gguf"]), Lens(preset["pack"])
        self.model = model

    # ---- Words ----

    def find_word(self, text, token=None):
        """How the model knows a word: its main token and its other one-token spellings."""
        word = text.strip()
        if not word:
            raise PlaygroundError("Type a word first.")
        spellings = {}
        for form in (word, word.lower(), word[:1].upper() + word[1:]):
            for spelling in (" " + form, form):
                ids = self.session.tokenize(spelling)
                if len(ids) == 1:
                    spellings.setdefault(ids[0], self.session.piece(ids[0]))
        if token is not None:                   # a word clicked in the map: exactly that token
            spellings = {token: self.session.piece(token), **spellings}
        if not spellings:
            pieces = [self.session.piece(t).strip() for t in self.session.tokenize(" " + word)]
            raise PlaygroundError(f"The lens only knows words that are one piece. "
                                  f"Qwen splits this one: {' + '.join(p for p in pieces if p)}. Try another word.")
        return {"token": next(iter(spellings)), "word": word, "tokens": list(spellings),
                "spellings": list(spellings.values())}

    # ---- Runs ----

    def write(self, prompt, new, job, name, edits=None):
        """One run; the answer grows in job.texts[name] while it is written."""
        def on_token(token):
            job.check()
            tokens.append(token)
            job.texts[name] = "".join(self.session.piece(t) for t in tokens)
        tokens = []
        job.check()
        job.texts[name] = ""
        run = self.session.run(prompt, new, edits=edits, on_token=on_token)
        job.texts[name] = run.text
        return run

    def make_map(self, name, states, job, label):
        """Read every cell with the lens and keep the result in self.maps[name]."""
        job.stage = label
        rows, cells = lens_rows(self.lens, states)
        ids, stands_out = top_words(self.lens, rows, TOP, job.advance)
        job.progress = None
        self.maps[name] = [dict(layer=l, position=p,
                                words=[[int(t), self.session.piece(int(t)), round(float(s), 1)]
                                       for t, s in zip(ids[i], stands_out[i])])
                           for i, (l, p) in enumerate(cells)]
        return {cell: ids[i] for i, cell in enumerate(cells)}

    def next_words(self, runs, count=6):
        """Chances of the next word: the best of each run, side by side."""
        chances = {}
        for name, run in runs.items():
            x = run.first_logits.astype(np.float64)
            x = np.exp(x - x.max())
            chances[name] = x / x.sum()
        tokens = dict.fromkeys(int(t) for c in chances.values() for t in np.argsort(-c)[:count])
        ordered = sorted(tokens, key=lambda t: -max(c[t] for c in chances.values()))[:count + 3]
        return [dict(word=self.session.piece(t), **{n: float(c[t]) for n, c in chances.items()}) for t in ordered]

    def run(self, prompt, edits, new, control, job):
        """The normal answer and map, then the same with the edits. Unchanged parts are not repeated."""
        session = self.session
        tokens = session.tokenize(prompt)
        if len(tokens) < 2:
            raise PlaygroundError("Write a longer text first.")
        if len(tokens) > MAX_PROMPT:
            raise PlaygroundError(f"This text has {len(tokens)} word pieces. The playground takes up to {MAX_PROMPT}.")
        check_edits(edits, self.lens, len(tokens))

        # --- The normal run, unless we still have it ---
        if self.key != (tuple(tokens), new):
            self.forget()
            job.stage = "Qwen reads and answers"
            self.normal = self.write(tokens, new, job, "normal")
            self.top_ids = self.make_map("normal", self.normal.residuals, job, "The lens reads every layer")
            self.states["normal"] = self.normal.residuals
            self.key = (tuple(tokens), new)
        job.texts["normal"] = self.normal.text
        job.maps.append("normal")
        runs = {"normal": self.normal}
        job.next_words = self.next_words(runs)
        self.maps.pop("edited", None)
        self.states.pop("edited", None)
        if not edits:
            return

        # --- The same prompt with the edits ---
        job.stage = "Preparing the edits"
        functions = build_edits(self.lens, edits, self.normal.residuals, self.top_ids)
        before, after = {}, {}
        job.stage = "Qwen answers with your edits"
        runs["edited"] = edited = self.write(tokens, new, job, "edited", remember_states(functions, before, after))
        job.next_words = self.next_words(runs)
        changes = {layer: after[layer] - before[layer] for layer in after}
        # How big the change is, next to the state itself (the strongest layer; first token left out)
        job.change = max((float(np.linalg.norm(c[-len(tokens) + 1:]) / np.linalg.norm(before[l][-len(tokens) + 1:]))
                          for l, c in changes.items()), default=0.0)

        # --- A meaningless twin: the same change with its numbers shuffled ---
        if control:
            job.stage = "Qwen answers with a meaningless edit of the same size"
            twin = shuffled_replay(changes, session.n_streams, seed=0)
            runs["random"] = self.write(tokens, new, job, "random", twin)
            job.next_words = self.next_words(runs)

        self.states["edited"] = {**edited.residuals, **after}
        self.make_map("edited", self.states["edited"], job, "The lens reads every layer again")
        job.maps.append("edited")

    def trace(self, tokens, job):
        """Where is this word? Its best place among all words, for every cell of every map."""
        result = {}
        for name, states in self.states.items():
            job.stage = "Looking for the word in every layer"
            rows, cells = lens_rows(self.lens, states)
            ranks = best_place(self.lens, rows, tokens, job.advance)
            result[name] = [[l, p, int(r)] for (l, p), r in zip(cells, ranks)]
        job.ranks = result

    def pieces(self, prompt):
        """The prompt's tokens as text. llama.cpp gives chat tags as empty text, so we name them here."""
        tags = {self.session.tokenize(tag)[0]: tag for tag in ("<|im_start|>", "<|im_end|>", "<think>", "</think>")}
        return [tags.get(t) or self.session.piece(t) for t in self.session.tokenize(prompt)]


def build_prompt(text, mode, opening):
    """Plain text to continue, or a chat question (optionally with the start of the reply given)."""
    if not text.strip():
        raise PlaygroundError("Write a text first.")
    return chat([("user", text)], opening) if mode == "chat" else text
