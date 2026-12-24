"""Shared pieces of the paper tests (workspace_layers.py and friends). Numpy only.

Reading many lens rows is slow because the word matrix is huge (248,320 words). So these
helpers take ALL rows of a prompt at once and walk through the words in small slices.
"""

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
