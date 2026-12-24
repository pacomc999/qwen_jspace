"""Shared pieces of the paper tests (workspace_layers.py and friends). Numpy only.

Reading many lens rows is slow because the word matrix is huge (248,320 words). So these
helpers take ALL rows of a prompt at once and walk through the words in small slices.
"""

import re
from math import comb

import numpy as np


def word_slices(lens, rows, size=1024):
    """Yield (first word id, scores [rows, size]) for one slice of the vocabulary at a time.

    Small slices on purpose: with Qwen 4 loaded the laptop has almost no free memory.
    """
    for start in range(0, lens.unembed.shape[0], size):
        words = lens.unembed[start:start + size].astype(np.float32)
        yield start, rows @ words.T


def final_rows(lens, residuals, layers, positions):
    """What each lens hands to the word matrix, for every layer and position.

    residuals: {layer: [positions, width]} of one run.
    Returns {"J-lens": rows, "logit lens": rows}, each [layers x positions, d], layer by layer.
    """
    states = [residuals[layer][positions] for layer in layers]
    rows = {"J-lens": np.concatenate([h @ lens.J(l).T for l, h in zip(layers, states)]),
            "logit lens": np.concatenate([lens.to_final(h) for h in states])}
    if lens.gamma is not None:       # one-stream models: the final norm comes first
        rows = {name: lens.gamma * x / np.sqrt((x * x).mean(-1, keepdims=True) + lens.eps)
                for name, x in rows.items()}
    return rows


def top_words_and_kurtosis(lens, rows, k=5):
    """For each row: its k best word ids (best first) and the excess kurtosis of its scores.

    High kurtosis = a few words stick out far above all others.
    """
    n = len(rows)
    best_ids, best_scores = np.zeros((n, 0), int), np.zeros((n, 0), np.float32)
    sums = np.zeros((4, n))          # running sums of d, d^2, d^3, d^4
    shift = None
    for start, scores in word_slices(lens, rows):
        # --- Best words so far, together with the best of this slice ---
        keep = min(k, scores.shape[1])
        ids = np.argpartition(-scores, keep - 1, axis=1)[:, :keep]
        best_scores = np.concatenate([best_scores, np.take_along_axis(scores, ids, 1)], axis=1)
        best_ids = np.concatenate([best_ids, ids + start], axis=1)
        order = np.argsort(-best_scores, axis=1)[:, :k]
        best_scores = np.take_along_axis(best_scores, order, 1)
        best_ids = np.take_along_axis(best_ids, order, 1)
        # --- Running sums, measured from a point near the mean to keep the numbers small ---
        if shift is None:
            shift = scores.mean(1, keepdims=True)
        d = scores - shift
        d2 = d * d
        sums += [d.sum(1), d2.sum(1), np.einsum("ij,ij->i", d2, d), np.einsum("ij,ij->i", d2, d2)]
    m1, m2, m3, m4 = sums / lens.unembed.shape[0]
    variance = m2 - m1 ** 2
    fourth = m4 - 4 * m1 * m3 + 6 * m1 ** 2 * m2 - 3 * m1 ** 4
    return best_ids, fourth / variance ** 2 - 3


def token_ranks(lens, rows, tokens):
    """Rank of each token in each row, 1 = the lens's top word: [rows, tokens]."""
    tokens = np.asarray(tokens)
    target = rows @ lens.unembed[tokens].astype(np.float32).T
    better = np.zeros(target.shape, int)
    for _, scores in word_slices(lens, rows):
        for j in range(len(tokens)):
            # the tiny margin stops rounding from ranking a word above itself
            better[:, j] += (scores > target[:, [j]] + 1e-4).sum(1)
    return better + 1


# ---- Answers: spelling, first tokens, probability ----

NUMBERS = dict(zip("zero one two three four five six seven eight nine ten eleven twelve".split(),
                   map(str, range(13))))


def plain(text):
    """A word without its spelling details: ' Four' and '4' are the same, ' Paris' and 'paris' too."""
    word = text.strip().lower()
    return NUMBERS.get(word, word)


def answer_starts(session, answer):
    """First token of every spelling of an answer (space, capitals, digit or number word)."""
    spellings = {answer, answer.lower(), answer[:1].upper() + answer[1:]}
    for number, digit in NUMBERS.items():
        if plain(answer) == digit:
            spellings |= {number, number.capitalize(), digit}
    starts = set()
    for word in spellings:
        for form in (word, " " + word):
            # " 7" is a bare space and then "7": the space is not the answer
            starts.add(next(t for t in session.tokenize(form) if session.piece(t).strip()))
    return sorted(starts)


def log_probability(scores, tokens):
    """Log-probability that the next word is one of these tokens."""
    x = scores.astype(np.float64)
    x = x - x.max()
    return float(np.log(np.exp(x[list(tokens)]).sum()) - np.log(np.exp(x).sum()))


def run_to_answer(session, prompt, new_words):
    """The normal run, right where the answer starts: (prompt, run).

    Before digits the model first writes a bare space. Then the space joins the prompt, so
    that the next word is the answer itself.
    """
    run = session.run(prompt, new_words)
    if isinstance(prompt, str) and session.piece(int(np.argmax(run.first_logits))) == " ":
        prompt += " "
        run = session.run(prompt, new_words)
    return prompt, run


# ---- A word's direction for the logit lens on Qwen 4 ----

def logit_directions(lens, states, tokens):
    """For each token the unit direction of h that raises its logit lens score most: [tokens, width].

    Qwen 4's last mixer is not linear (it normalises and gates its four streams), so the logit lens
    has no fixed direction per word. We take the gradient at each row of states [n, width] and
    average, as the J-lens does, only without the layers in between. The steps below walk
    backwards through Lens.mix_streams.
    """
    norm, down, up = (lens.mixer[k].astype(np.float32) for k in ("norm", "down", "up"))
    n_streams, width = norm.shape
    sigmoid = lambda x: 1 / (1 + np.exp(-np.clip(x, -80, 80)))

    # --- Forwards, the same for all words: keep what the way back needs ---
    x = states.astype(np.float32).reshape(len(states), n_streams, width)
    size = np.sqrt((x * x).mean(-1, keepdims=True) + lens.eps)
    xn = norm * x / size
    low = xn.reshape(len(x), -1) @ down.T / n_streams
    gate = sigmoid((low * sigmoid(low)) @ up.T).reshape(xn.shape)
    slope = sigmoid(low) * (1 + low * (1 - sigmoid(low)))

    directions = []
    for token in tokens:
        # --- Backwards: straight through the gate, and around through the small net ---
        word = lens.unembed[token].astype(np.float32) / n_streams
        to_gate = (word * xn * gate * (1 - gate)).reshape(len(x), -1)
        to_xn = word * gate + ((to_gate @ up * slope) @ down / n_streams).reshape(xn.shape)
        to_x = norm * to_xn / size
        to_x -= x / size * ((norm * to_xn * x / size).sum(-1, keepdims=True) / (width * size))
        direction = to_x.reshape(len(x), -1).mean(0, dtype=np.float64)
        directions.append((direction / np.linalg.norm(direction)).astype(np.float32))
    return np.array(directions)


# ---- Statistics ----

def mcnemar(a, b):
    """Exact two-sided p for paired yes/no results: could the differing pairs be coin flips?"""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
    n = only_a + only_b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n)


def sign_flip_p(differences, seed=0, tries=20000):
    """Two-sided p for paired differences: how often is a mean this far from 0 with random signs?"""
    d = np.asarray(differences, float)
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], (tries, len(d)))
    as_far = np.abs(signs @ d) >= abs(d.sum()) - 1e-9
    return float((as_far.sum() + 1) / (tries + 1))


def bootstrap_interval(values, share=0.90, seed=0, tries=10000):
    """Range for the mean if we had drawn other questions like these."""
    v = np.asarray(values, float)
    means = v[np.random.default_rng(seed).integers(0, len(v), (tries, len(v)))].mean(1)
    low, high = np.quantile(means, [(1 - share) / 2, (1 + share) / 2])
    return float(low), float(high)


# ---- A neutral text in front of a question ----

# 24 to 32 tokens each, ending in a line break, so that every question token sits at position 24
# or later. The lens fit skipped the first 16 positions. No word that any question is about.
PREFIXES = ("Please take a seat by the window. We are running slightly late today, so thanks for your "
            "patience while everyone gets ready.\n",
            "This notebook was left behind at reception yesterday. If it belongs to you, please ask our "
            "staff and they will gladly return it.\n")


def add_prefix(session, prompt, number):
    """(prompt with a prefix, position where the prompt itself starts). Prefixes take turns."""
    prefix = PREFIXES[number % len(PREFIXES)]
    before, own = session.tokenize(prefix), session.tokenize(prompt)
    if session.tokenize(prefix + prompt) != before + own:
        raise RuntimeError("the prefix changed the tokens of the question")
    return prefix + prompt, len(before)


def only_from(edits, first):
    """The same edits, but words before position `first` and new words stay as they are."""
    def limit(edit):
        def limited(h, positions):
            if positions[0] != 0:
                return h
            new = np.array(edit(h, positions), dtype=np.float32)
            new[:first] = h[:first]
            return new
        return limited
    return {layer: limit(edit) for layer, edit in edits.items()}


# ---- Recording an edit, and its random twin ----

def recorded(edits, changes):
    """The same edits, but they also store what they changed on the prompt: changes[layer]."""
    def watch(layer, edit):
        def edit_and_store(h, positions):
            new = edit(h, positions)
            if layer not in changes:          # the first call is the prompt
                changes[layer] = (new - h).astype(np.float32)
            return new
        return edit_and_store
    return {layer: watch(layer, edit) for layer, edit in edits.items()}


def shuffled_replay(changes, streams, seed):
    """The random twin of an edit: add its recorded change with the numbers shuffled.

    Same length per word, layer and stream, but no meaning. One shuffle (with random signs) for
    all layers, so that pushes add up across layers as in the real edit; a new seed per question.
    Replayed, not worked out again: a random push never reaches the real edit's goal, so working
    it out again at each layer would make it stronger than the real edit.
    """
    rng = np.random.default_rng(seed)
    width = next(iter(changes.values())).shape[1] // streams
    order, signs = rng.permutation(width), rng.choice([-1.0, 1.0], width).astype(np.float32)

    def make_edit(change):
        parts = change.reshape(len(change), streams, width)[:, :, order] * signs
        twin = parts.reshape(change.shape)

        def edit(h, positions):
            # new words (not in the recording) stay as they are
            return h + twin if len(h) == len(twin) and positions[0] == 0 else h
        return edit
    return {layer: make_edit(change) for layer, change in changes.items()}


def replay(changes):
    """Add recorded changes to the prompt, as they are. New words stay as they are."""
    def make_edit(change):
        def edit(h, positions):
            return h + change if len(h) == len(change) and positions[0] == 0 else h
        return edit
    return {layer: make_edit(change) for layer, change in changes.items()}


def span_of_words(lenses, layer, tokens):
    """Everything the directions of some words can build together, as an orthonormal base [width, n].

    Spellings overlap (" Paris", "Paris"), so we need the whole space they span, not one by one.
    """
    directions = np.stack([each.concept(layer, t) for each in lenses for t in tokens], axis=1).astype(np.float64)
    base, strength, _ = np.linalg.svd(directions, full_matrices=False)
    return base[:, strength > 1e-6 * strength[0]].astype(np.float32)


def without_words(lens, changes, tokens, *more_lenses):
    """A recorded change without its part along the lens directions of some words, e.g. the answers.

    Use: swapping France for Italy also pushes "French" towards "Italian" a little, because those
    words have similar directions. If the edit still works without that part, the model really went
    on from the swapped word. We trim the recording and never work the edit out again: a later
    layer would put back what an earlier one left out. Run the result with replay().
    more_lenses: take away the words' directions in these lenses as well.
    """
    trimmed = {}
    for layer, change in changes.items():
        base = span_of_words((lens, *more_lenses), layer, tokens)
        trimmed[layer] = change - (change @ base) @ base.T
    return trimmed


MOST_REMOVED = 0.25      # above this a failure without the answer part cannot be judged


def taken_out(shorter):
    """Length of the part taken out as a share of the change, from how much shorter the change became.

    The part and the rest stand at right angles, so part^2 + rest^2 = whole^2 (Pythagoras).
    """
    return float(np.sqrt(max(0.0, 1 - (1 - shorter) ** 2)))


def shorter_text(shorter):
    """"2% shorter" alone sounds like nothing, but that part is 20% as long as the change."""
    return f"{shorter:.0%} shorter (the part taken out is {taken_out(shorter):.0%} as long as the change)"


def beats_other_targets(hits, runs, other_hits, other_chances):
    """Is the swapped-in target hit at least 3 times as often as an average other target?

    Without the old word a model may fall back on a favourite answer, which can be the target by luck.
    other_chances: how many pairs of a run and another target were checked.
    """
    own, other = hits / max(runs, 1), other_hits / max(other_chances, 1)
    return own > 0 and own >= 3 * other - 1e-9


def survival_wording(survived, successes, shorter, claim, beats_others=True):
    """What may be said after the answer part was removed from the edit.

    survived: how many of the successes still work. shorter: by how much the change shrank (0 to 1).
    beats_others: the answer of beats_other_targets().
    """
    if successes == 0:
        return "no successes, so nothing to say about the answer part"
    if survived >= successes / 2:
        return f"{claim} ({survived} of {successes} successes survive without the answer part)" + (
            "" if beats_others else ", but a favourite other answer could explain it")
    counts = f"only {survived} of {successes} successes survive without the answer part"
    if shorter > MOST_REMOVED:
        return f"whether \"{claim}\" cannot be judged ({counts}, but the change became {shorter_text(shorter)})"
    return f"mostly a direct push on the answer ({counts})"


def push_directions(lens, layers, new, old):
    """Per layer the direction of h along which the J-lens favours the new answer over the old one.

    Mean score of the new answer's first tokens minus that of the old answer's, before any softmax.
    """
    word = (lens.unembed[list(new)].astype(np.float32).mean(0)
            - lens.unembed[list(old)].astype(np.float32).mean(0))
    if lens.gamma is not None:
        word = lens.gamma * word
    return {layer: word @ lens.J(layer) for layer in layers}


def predicted_push(directions, changes):
    """What the lens alone expects of a recorded change at the LAST prompt word, per layer.

    If this explains an edit's effect, the edit may simply push the answer word itself.
    """
    return {str(layer): round(float(change[-1] @ directions[layer]), 4) for layer, change in changes.items()}


def holds_word(text, word):
    """Is this word (or these words) in the text? Capitals and '4' or 'four' make no difference."""
    split = lambda t: [plain(w) for w in re.findall(r"\w+", t)]
    found, wanted = split(text), split(word)
    return any(found[i:i + len(wanted)] == wanted for i in range(len(found) - len(wanted) + 1))


def change_sizes(changes):
    """Total length of the change per layer."""
    return {str(layer): round(float(np.linalg.norm(c)), 3) for layer, c in changes.items()}
