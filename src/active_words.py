"""Findings 27 and 28: how many words does the workspace hold at once, and how much of h are they?

    .venv/Scripts/python src/active_words.py --model qwen4

The paper: about 25 J-lens directions are active at a time, and together they explain at most 10% of
h. The rest of h is something the lens does not show. Read only, nothing is edited.

Method (pursuit): try to rebuild h from few word directions. Start with nothing; add the word whose
direction fits best to what is still missing; work out the best weights of all chosen words again,
none below zero; repeat up to 64 words. After each word we note the share of h's squared length that
is explained. Three sets of 248,320 directions, all of length one, take part:
    words            the J-lens directions of all words
    random           random directions in all 8192 dimensions
    random mixes     J-lens directions of random mixes of word vectors. Stricter: they live where the
                     word directions live, with the same mean and spread, but mean nothing
Data: 10 WikiText prompts no other test here uses, 10 positions each (16 or later), layers 5 to 35.
Everything is done twice: for h as it is (decides), and without the layer's mean state, which comes
from the other nine prompts (shown beside it).

RULE, fixed before any run (private_notes/session_log.md, findings 27 and 28):
  occupancy        the first word number at which the words add less than the control, two words in a
                   row (64 if that never happens). So 1 means nothing active
  27 REPLICATES    median occupancy 10 to 50 against random AND at least 5 against random mixes, each
                   in at least 4 of the 5 layers from 15 on
     PARTLY        only the first: more than random directions, not more than random mixes of words
     FAILED        otherwise. Layers 5 and 10 show whether it is near zero early
  28 REPLICATES    at K = median occupancy the words explain more than random does (90% bootstrap over
                   prompts above 0), by at most 10% of h, in all 5 layers from 15 on. Easy to pass, so
                   always give the number, and the one against random mixes

The model runs only for the first 2 minutes. Each of the 6 pursuits is saved when it is finished; run
again to continue, --summary to only print the totals.
"""

import argparse
import json
import sys
import time

import numpy as np

import play
from experiment_tools import bootstrap_interval, word_slices
from gguf_session import GGUFSession
from report_tests import Trials
from workspace_layers import CORPUS

LAYERS, MOST_WORDS = (5, 10, 15, 20, 25, 30, 35), 64
FIRST_PROMPT, N_PROMPTS, N_TOKENS, FIRST_POSITION, N_POSITIONS = 960, 10, 100, 16, 10
SETS, FORMS = ("words", "random", "random mixes"), ("as it is", "without mean")


# ---- The states h ----

def collect_states(session, layers):
    """h at 10 positions of 10 prompts, and each prompt's mean state: [layers, prompts, ...]."""
    states, means = [], []
    for line in CORPUS.read_text(encoding="utf-8").splitlines()[FIRST_PROMPT:FIRST_PROMPT + N_PROMPTS]:
        tokens = session.tokenize(json.loads(line)["text"])[:N_TOKENS]
        chosen = np.linspace(FIRST_POSITION, len(tokens) - 1, N_POSITIONS).astype(int)
        residuals = session.run(tokens).residuals
        states.append([residuals[l][chosen] for l in layers])
        means.append([residuals[l][FIRST_POSITION:].mean(0) for l in layers])
    return np.array(states, np.float32).swapaxes(0, 1), np.array(means, np.float32).swapaxes(0, 1)


def take_mean_away(states, means):
    """Minus the mean state of the OTHER prompts, so that no prompt defines its own baseline."""
    n = means.shape[1]
    others = (means.sum(1, keepdims=True) - means) / (n - 1)
    return states - others[:, :, None]


# ---- The three sets of directions ----

class WordSet:
    """The J-lens directions of all words (or of random mixes), for all layers at once.

    J has fewer rows than h has numbers, so these directions fill only a part of the space of h. We
    use coordinates inside that part (J^T = Q R): lengths and angles stay the same, and a word's
    direction is simply R @ word vector.
    """

    def __init__(self, lens, layers, words):
        self.words = argparse.Namespace(unembed=words)
        self.Q, self.R, self.lengths = [], [], []
        for layer in layers:
            Q, R = np.linalg.qr(lens.J(layer).T.astype(np.float64))
            self.Q.append(Q.astype(np.float32))
            self.R.append(R.astype(np.float32))
            size = np.empty(len(words), np.float32)
            for start in range(0, len(words), 4096):
                part = words[start:start + 4096].astype(np.float32)
                size[start:start + 4096] = np.linalg.norm(part @ self.R[-1].T, axis=1)
            self.lengths.append(np.maximum(size, 1e-12))

    def coordinates(self, states):
        """[layers, rows, width of h] -> [layers x rows, width of the lens]."""
        self.rows_per_layer = states.shape[1]
        return np.concatenate([h @ Q for h, Q in zip(states, self.Q)])

    def best(self, missing):
        """For each row the direction that fits best to what is missing: (ids, fit)."""
        n = self.rows_per_layer
        readout = np.concatenate([missing[i * n:(i + 1) * n] @ R for i, R in enumerate(self.R)])
        ids, fit = np.zeros(len(missing), int), np.full(len(missing), -np.inf)
        for start, scores in word_slices(self.words, readout):
            for i, lengths in enumerate(self.lengths):
                scores[i * n:(i + 1) * n] /= lengths[start:start + scores.shape[1]]
            top = scores.argmax(1)
            value = scores[np.arange(len(scores)), top]
            better = value > fit
            ids[better], fit[better] = top[better] + start, value[better]
        return ids, fit

    def directions(self, ids):
        layer = np.arange(len(ids)) // self.rows_per_layer
        return np.stack([self.R[l] @ self.words.unembed[t].astype(np.float32) / self.lengths[l][t]
                         for l, t in zip(layer, ids)])


class RandomSet:
    """As many random directions in the whole space of h, without storing them (that would be 8 GB).

    Each block is a turned coordinate system: flip random signs, take a Fourier transform, twice.
    Fitting a row to all directions of a block is then one fast transform.
    """

    def __init__(self, n_directions, width, seed=0):
        self.n, self.width = n_directions, width
        n_blocks = -(-n_directions // width)
        self.signs = np.random.default_rng(seed).choice([-1.0, 1.0], (n_blocks, 2, width))

    def forwards(self, x):
        """The Fourier transform, written as a turn with real numbers only."""
        half, c = self.width // 2, np.fft.rfft(x, axis=1) / np.sqrt(self.width)
        return np.concatenate([c[:, :1].real, np.sqrt(2) * c[:, 1:half].real, c[:, half:].real,
                               np.sqrt(2) * c[:, 1:half].imag], axis=1)

    def backwards(self, y):
        half = self.width // 2
        c = np.zeros((len(y), half + 1), complex)
        c[:, 0], c[:, half] = y[:, 0], y[:, half]
        c[:, 1:half] = (y[:, 1:half] + 1j * y[:, half + 1:]) / np.sqrt(2)
        return np.fft.irfft(c * np.sqrt(self.width), n=self.width, axis=1)

    def coordinates(self, states):
        return states.reshape(-1, self.width)

    def best(self, missing):
        ids, fit = np.zeros(len(missing), int), np.full(len(missing), -np.inf)
        for block, (first, second) in enumerate(self.signs):
            scores = self.forwards(self.forwards(missing * first) * second)[:, :self.n - block * self.width]
            top = scores.argmax(1)
            value = scores[np.arange(len(scores)), top]
            better = value > fit
            ids[better], fit[better] = top[better] + block * self.width, value[better]
        return ids, fit

    def directions(self, ids):
        block, place = np.divmod(ids, self.width)
        unit = np.zeros((len(ids), self.width))
        unit[np.arange(len(ids)), place] = 1
        turned = self.backwards(unit) * self.signs[block, 1]
        return (self.backwards(turned) * self.signs[block, 0]).astype(np.float32)


def random_mixes(words, file, seed=1):
    """As many random mixes of the word vectors, with the same mean and spread.

    The mean matters: nearly all word directions lie on the same side of it. Mixes without it would
    point the wrong way half of the time. A 1 GB file, deleted at the end.
    """
    if not file.exists():
        n, width = words.shape
        spread, mean = np.zeros((width, width)), np.zeros(width)
        for start in range(0, n, 4096):
            part = words[start:start + 4096].astype(np.float32)
            spread += part.T @ part
            mean += part.sum(0, dtype=np.float64) / n
        spread = spread / n - np.outer(mean, mean) + 1e-9 * np.trace(spread) / n / width * np.eye(width)
        root = np.linalg.cholesky(spread).astype(np.float32)
        rng, unfinished = np.random.default_rng(seed), file.with_suffix(".part.npy")
        mixes = np.lib.format.open_memmap(unfinished, "w+", np.float16, (n, width))
        for start in range(0, n, 4096):
            size = min(4096, n - start)
            mixes[start:start + size] = rng.normal(size=(size, width)).astype(np.float32) @ root.T + mean
        mixes.flush()
        del mixes
        unfinished.rename(file)
    return np.load(file, mmap_mode="r")


# ---- The pursuit ----

def best_weights(overlaps, fits, weights):
    """Best weights for the chosen directions, none below zero (Lawson and Hanson's method).

    overlaps: directions times directions. fits: directions times h. weights: a start, none below 0.
    """
    weights, used = weights.copy(), weights > 0
    tiny = 1e-7 * max(np.abs(fits).max(), 1e-12)
    for _ in range(3 * len(fits) + 10):
        wish = fits - overlaps @ weights         # which unused direction would still help most?
        wish[used] = -np.inf
        if wish.max() <= tiny:
            break
        used[wish.argmax()] = True
        while used.any():
            goal = np.zeros(len(fits))
            goal[used] = np.linalg.solve(overlaps[np.ix_(used, used)], fits[used])
            if goal[used].min() > 0:
                weights = goal
                break
            # go only as far as the first weight that would drop below zero, and drop that direction
            falling = used & (goal <= 0)
            steps = weights[falling] / np.maximum(weights[falling] - goal[falling], 1e-300)
            weights = weights + steps.min() * (goal - weights)
            used[np.where(falling)[0][steps.argmin()]] = False
            weights[~used] = 0
    return weights


def pursue(direction_set, x, total, most, show=None):
    """Rebuild every row of x step by step. Returns (explained share [rows, most], chosen ids).

    total: squared length of the whole h, of which x may be only a part.
    """
    n, width = x.shape
    chosen = np.zeros((n, most, width), np.float32)
    ids, shares = np.full((n, most), -1), np.zeros((n, most))
    overlaps, fits, weights = np.zeros((n, most, most)), np.zeros((n, most)), np.zeros((n, most))
    missing, going = x.astype(np.float32).copy(), np.ones(n, bool)
    for k in range(most):
        best, fit = direction_set.best(missing)
        new = direction_set.directions(best)
        so_far = slice(0, k + 1)
        for r in range(n):
            going[r] &= fit[r] > 1e-5 * np.sqrt(total[r]) and best[r] not in ids[r, :k]
            if not going[r]:            # nothing fits any more: the share stays
                shares[r, k] = shares[r, k - 1] if k else 0.0
                continue
            ids[r, k], chosen[r, k] = best[r], new[r]
            overlaps[r, k, so_far] = overlaps[r, so_far, k] = chosen[r, so_far].astype(float) @ new[r]
            fits[r, k] = new[r].astype(float) @ x[r]
            G, b = overlaps[r, so_far, so_far], fits[r, so_far]
            w = weights[r, so_far] = best_weights(G, b, weights[r, so_far])
            missing[r] = x[r] - w.astype(np.float32) @ chosen[r, so_far]
            shares[r, k] = (2 * b @ w - w @ G @ w) / total[r]
        if show and (k + 1) % 8 == 0:
            show(k + 1)
    return shares, ids


# ---- Running ----

def run_all(open_model, lens, args, trials):
    trials.check_settings({"model": args.model, "layers": LAYERS, "most words": args.most,
                           "first prompt": FIRST_PROMPT, "prompts": N_PROMPTS, "positions": N_POSITIONS,
                           "n_ctx": args.n_ctx, "repack": False})
    folder = trials.path.with_suffix("")
    folder.mkdir(exist_ok=True)

    # --- The model: only for the states, then it leaves the memory ---
    if not (folder / "states.npz").exists():
        session = open_model()
        states, means = collect_states(session, LAYERS)
        session.close()
        np.savez(folder / "states.npz", states=states, means=means)
        print("states saved, the model is not needed any more")
    with np.load(folder / "states.npz") as saved:
        states, means = saved["states"], saved["means"]
    if "(streams)" not in trials.done:      # does one of Qwen 4's four streams hold most of h?
        width = lens.unembed.shape[1]
        parts = states.reshape(len(LAYERS), -1, states.shape[-1] // width, width)    # one row per stream
        squared = (parts.astype(np.float64) ** 2).sum(-1)
        share = (squared / squared.sum(-1, keepdims=True)).mean(1)
        trials.add({"id": "(streams)", "share of h per stream": np.round(share, 4).tolist()})
    forms = {"as it is": states, "without mean": take_mean_away(states, means)}

    # --- Six pursuits, the deciding form of h first ---
    for form in FORMS:
        h = forms[form].reshape(len(LAYERS), -1, states.shape[-1])
        total = (h.astype(np.float64) ** 2).sum(-1).reshape(-1)
        for name in SETS:
            if f"{form}/{name}" in trials.done:
                continue
            start = time.time()
            if name == "random":        # works in the full space of h, so it takes few rows at a time
                directions, group = RandomSet(len(lens.unembed), h.shape[-1]), 100
            else:
                words = lens.unembed if name == "words" else random_mixes(lens.unembed, folder / "random_mixes.npy")
                directions, group = WordSet(lens, LAYERS, words), len(total)
            x, results = directions.coordinates(h), []
            for first in range(0, len(x), group):
                show = lambda k: print(f"  h {form}, {name}, rows from {first}: {k} of {args.most} words  "
                                       f"({time.time() - start:.0f}s)")
                results.append(pursue(directions, x[first:first + group], total[first:first + group], args.most, show))
            shares, ids = (np.concatenate(part) for part in zip(*results))
            np.savez(folder / f"{form}_{name}.npz".replace(" ", "_"), shares=shares, ids=ids)
            trials.add({"id": f"{form}/{name}", "form": form, "set": name, "seconds": round(time.time() - start, 1),
                        # [layers][prompts x positions][words]
                        "shares": np.round(shares, 5).reshape(len(LAYERS), -1, args.most).tolist()})
            del directions
    mixes = folder / "random_mixes.npy"
    if mixes.exists():
        words = None                    # let go of the file before deleting it (Windows insists)
        mixes.unlink()


# ---- Totals and the rule ----

def occupancy(ours, control):
    """First word number at which our word adds less than the control's, two words in a row."""
    added = lambda shares: np.diff(shares, prepend=0.0)
    below = added(ours) < added(control)
    both = np.where(below[:-1] & below[1:])[0]
    return int(both[0]) + 1 if len(both) else len(ours)


def compare(ours, control):
    """One layer, [positions, words] each: (median occupancy, share, excess, low, high at that K)."""
    middle = int(np.median([occupancy(a, b) for a, b in zip(ours, control)]))
    excess = ours[:, middle - 1] - control[:, middle - 1]
    low, high = bootstrap_interval(excess.reshape(N_PROMPTS, -1).mean(1))       # whole prompts are drawn
    return middle, float(ours[:, middle - 1].mean()), float(excess.mean()), low, high


def apply_rule(random, mixes):
    """random, mixes: the compare() results of the 5 layers from 15 on."""
    against_random = sum(10 <= r[0] <= 50 for r in random) >= 4
    against_mixes = sum(r[0] >= 5 for r in mixes) >= 4
    count = "FAILED"
    if against_random:
        count = "REPLICATES" if against_mixes else \
            "PARTLY: more than random directions, not more than random mixes of words"
    share = "REPLICATES" if all(r[3] > 0 and r[2] <= 0.10 for r in random) else "FAILED"
    return count, share


def summary(rows):
    streams = next((r["share of h per stream"] for r in rows if r["id"] == "(streams)"), None)
    if streams:
        print("\neach stream's share of h's squared length (mean over positions)")
        for layer, part in zip(LAYERS, streams):
            print(f"  layer {layer:>2}" + "".join(f"{s:>8.1%}" for s in part)
                  + ("   nearly all in one stream: read 'share of h' as 'share of that stream'" if max(part) > 0.9 else ""))
    shares = {(r["form"], r["set"]): np.array(r["shares"]) for r in rows if "shares" in r}
    for form in FORMS:
        if (form, "words") not in shares:
            continue
        most = shares[form, "words"].shape[-1]
        steps = [k for k in (1, 5, 10, 25, 64) if k <= most]
        for name in SETS:
            if (form, name) in shares:
                print(f"\nh {form}: mean share explained by the set '{name}' after {steps} directions")
                for layer, part in zip(LAYERS, shares[form, name]):
                    print(f"  layer {layer:>2}" + "".join(f"{part.mean(0)[k - 1]:>8.1%}" for k in steps))
        results = {}
        for control in SETS[1:]:
            if (form, control) not in shares:
                continue
            results[control] = [compare(a, b) for a, b in zip(shares[form, "words"], shares[form, control])]
            print(f"\n  against {control}\n  {'layer':>5}{'median occupancy':>18}{'share there':>13}{'excess':>9}   90% interval")
            for layer, (middle, share, excess, low, high) in zip(LAYERS, results[control]):
                shown = middle if middle < most else "not reached"
                print(f"  {layer:>5}{shown:>18}{share:>13.1%}{excess:>9.1%}   {low:.1%} to {high:.1%}")
        if len(results) == 2:
            late = [i for i, l in enumerate(LAYERS) if l >= 15]
            count, share = apply_rule(*([results[c][i] for i in late] for c in SETS[1:]))
            print(f"\n1 = nothing active; not reached = still ahead of the control after {most} words")
            title = "RULE" if form == FORMS[0] else "beside it, no verdict"
            print(f"{title}: finding 27 {count}; finding 28 {share}"
                  + ("" if most == MOST_WORDS else "  (a quick try, not a result)"))
            if count != "REPLICATES":
                found = [results["random"][i][0] for i in late]
                print(f"  median occupancy against random: under 10 in {sum(k < 10 for k in found)} of {len(late)} "
                      f"layers from 15 on, above 50 in {sum(k > 50 for k in found)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["qwen4"], default="qwen4")
    parser.add_argument("--most", type=int, default=MOST_WORDS,
                        help="most words per pursuit (3, with its own --tag, is a quick try)")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--tag", default="", help="extra name for the results file")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    if args.most != MOST_WORDS and not args.tag:
        parser.error("another --most needs its own --tag")
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials = Trials(f"active_words_{args.model}" + (f"_{args.tag}" if args.tag else ""))
    if not args.summary:
        preset = play.MODELS[args.model]
        open_model = lambda: GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
        run_all(open_model, play.Lens(preset["pack"]), args, trials)
    summary(trials.rows)


if __name__ == "__main__":
    main()
