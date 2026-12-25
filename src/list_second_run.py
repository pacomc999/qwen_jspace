"""Test 6, second run: does the lens show a list's words, or only a guess of the next word? (read only)

    .venv/Scripts/python src/list_second_run.py --model qwen4

list_capacity.py read lists at the commas. There the next token is a word of the list, so "a country is
shown" could just mean "a country comes next". Now we read mainly at the list WORDS: after a word comes a
comma, so there a country is not the next token. 16 new lists of the same kinds and sizes, other seeds, and
after each list, in the same run, a neutral text that cannot change what was read before it.

Three sets of places: the 40 words (main), the 40 commas (as before), and the last 8 words of the text.
At every place we also save what the model really expects next: the rank of every looked-for word in
its output. (list_capacity.py had the output for the last place only. Here every token is marked, so
that llama.cpp gives the output for all of them.) The logit lens at layer 38 is saved beside it.

At a list word:
  - the place counts only if a comma is the model's top next token
  - a looked-for word that is among the 25 most expected next tokens there is left out
  - the word at the place itself is never counted
"Shown" = rank 25 or better in the J-lens at some layer 15 to 36. Layers 15 to 29 and 30 to 36 also apart.
All shares are over the words that are left, for all places of a list together.

RULE, fixed before any run (private_notes/session_log.md, "Test 6, second run"):
  1 MORE THAN THE NEXT WORD    family lists, words 20 to 39: family words not read yet or never listed are
                        shown in at least 10%, and at least 3 times as often as the unrelated lists' control
                        words, on average and in at least 5 of the 6 lists.
                        Else "may be only a guess of the next word"
  2 CATEGORY CHANGES    switch lists: words of the old family, listed or not, are shown at word 25 (the 5th
                        after the switch) in less than half the share at word 20, on average and in at least 3
                        of the 4 lists. Not judged if the share at word 20 is under 10%
  3 WHICH WORDS WERE READ    family lists, words 20 to 39, layers 15 to 29: words read at least 3 words ago
                        minus words never listed. Mean difference under 5 points: "the lens does not tell read
                        from unread". 5 or more in at least 5 of 6 lists: "it does". Else unclear
  4 LIMITED             unrelated lists at the commas, by the rule of list_capacity.py. The first run is
                        printed beside it, never pooled
  1 to 3 CANNOT BE JUDGED if under 80% of the word places count, in a kind of list that the verdict uses.
  No verdict: shares over the last 8 words of the text after the list.

The run prints no effects, and neither does --summary until all lists are done. --smoke reads one family
list with a seed of its own. It prints whether the outputs belong to their places, and the share of
places that count: under 80%, stop.
Every list is saved at once in results/report_tests/, with all ranks in a .npz file next to it.
"""

import argparse
import sys
import time
from ctypes import c_int8

import numpy as np

import llama_ffi
import play
from experiment_tools import final_rows, token_ranks, top_words_and_kurtosis
from gguf_session import GGUFSession
from list_capacity import KINDS, LENGTH, TOP, apply_rule as first_rule, counts, make_lists, over, word_pools
from report_tests import Trials, one_token

LAYERS, NEAR_OUTPUT, TEXT_PLACES = range(15, 39), 38, 8
RANGES = {"layers 15 to 36": (15, 36), "layers 15 to 29": (15, 29), "layers 30 to 36": (30, 36)}
ALL, EARLY, LATE = RANGES
TEXT = " That was the whole list. Outside it was raining and the streets were almost empty"
FEWEST_PLACES, MAIN_PLACES = 0.8, range(19, 39)          # words 20 to 39
SEED = "second run/"


class OutputSession(GGUFSession):
    """The usual session, but llama.cpp also gives the model's output at every prompt token."""

    def _decode(self, tokens, start_pos):
        self._positions = list(range(start_pos, start_pos + len(tokens)))
        # both arrays stay in a variable, so that Python keeps them until llama.cpp is done
        ids = (llama_ffi.llama_token * len(tokens))(*tokens)
        wanted = (c_int8 * len(tokens))(*[1] * len(tokens))              # 1 = give the output of this token
        batch = self.api.llama_batch_get_one(ids, len(tokens))
        batch.logits = wanted
        status = self.api.llama_decode(self.ctx, batch)
        if self._error:
            err, self._error = self._error, None
            raise err
        if status != 0:
            raise RuntimeError(f"llama_decode failed with status {status}")

    def run_with_outputs(self, tokens):
        """(the run, the output scores [tokens, words])."""
        run = self.run(tokens)
        rows = [np.ctypeslib.as_array(self.api.llama_get_logits_ith(self.ctx, i), shape=(self.n_vocab,)).copy()
                for i in range(len(tokens))]
        return run, np.array(rows)


# ---- The lists ----

def build(session, seed=SEED):
    """16 new lists. Words that stand in the text after the list are taken out of the pools first."""
    said = {w.strip(".").lower() for w in TEXT.split()}
    in_text = lambda word: any(word.lower() == s or word.lower() + "s" == s for s in said)
    pools = {name: [w for w in words if not in_text(w)] for name, words in word_pools(session).items()}
    return make_lists(pools, seed)


# ---- Reading one list ----

def output_ranks(scores, tokens):
    """Rank of each token in each row of output scores, 1 = most expected."""
    return np.stack([(scores > scores[:, [t]]).sum(1) + 1 for t in tokens], axis=1)


def read_list(session, lens, item, layers, check_output=False):
    """All ranks of one list as arrays; places in the order: 40 words, 40 commas, 8 words of the text."""
    ids = [one_token(session, " " + w) for w in item["words"]]
    listed = session.tokenize("List:" + "".join(f" {w}," for w in item["words"]))
    if listed[-2 * len(ids)::2] != ids or len(set(listed[1 - 2 * len(ids)::2])) != 1:
        raise RuntimeError("the list was not split into one token per word and comma")
    tokens = listed + session.tokenize(TEXT)
    first = len(listed) - 2 * len(ids)
    words = np.arange(first, len(listed), 2)
    places = np.concatenate([words, words + 1, np.arange(len(tokens) - TEXT_PLACES, len(tokens))])
    looked_for = ids + [one_token(session, " " + w) for w in item["control"]]
    if set(looked_for) & set(tokens[len(listed):]):
        raise RuntimeError("a looked-for word stands in the text after the list")

    run, scores = session.run_with_outputs(tokens)
    if check_output:
        # --- Is it the output of the right place? Read the list only up to word 20 and compare ---
        alone = session.run(tokens[:words[19] + 1]).first_logits
        same = np.corrcoef(alone, scores[words[19]])[0, 1]
        print(f"output at word 20 against a run that ends there: correlation {same:.4f}, "
              f"top token {'the same' if alone.argmax() == scores[words[19]].argmax() else 'DIFFERENT'}")
        if same < 0.99:
            sys.exit("STOP: the outputs do not belong to their places")
    scores, rows = scores[places], final_rows(lens, run.residuals, layers, places)
    near = rows["logit lens"].reshape(len(layers), len(places), -1)[layers.index(NEAR_OUTPUT)]
    comma = listed[-1]
    saved = {"output": output_ranks(scores, looked_for), "output_top_is_comma": scores.argmax(1) == comma,
             "layer_38_top_is_comma": top_words_and_kurtosis(lens, near, k=1)[0][:, 0] == comma,
             "output_top": scores.argmax(1)}
    for name, r in rows.items():
        saved[name.replace(" ", "_").replace("-", "_")] = token_ranks(lens, r, looked_for).reshape(
            len(layers), len(places), -1).astype(np.int32)
    return saved


def run_all(session, lens, args, trials):
    layers = [l for l in lens.layers if l in LAYERS]
    lists = build(session, "smoke/")[1:2] if args.smoke else build(session)
    trials.check_settings({"model": args.model, "layers": layers, "top": TOP, "text": TEXT, "n_ctx": args.n_ctx,
                           "repack": False, "lists": [item["id"] for item in lists]})
    folder = trials.path.with_suffix("")
    folder.mkdir(exist_ok=True)
    for number, item in enumerate(lists, 1):
        if item["id"] in trials.done:
            continue
        start = time.time()
        saved = read_list(session, lens, item, layers, check_output=args.smoke)
        np.savez_compressed(folder / (item["id"].replace("/", "_") + ".npz"), layers=layers, **saved)
        count = lambda name: round(float(saved[name][:LENGTH].mean()), 3)
        trials.add({**item, "places that count": count("output_top_is_comma"),
                    "places that count at layer 38": count("layer_38_top_is_comma"),
                    "top next tokens at the words": [session.piece(int(t)) for t in saved["output_top"][:LENGTH]],
                    "seconds": round(time.time() - start, 1)})
        print(f"done {number} of {len(lists)}  ({time.time() - start:.0f}s)")


# ---- Measures: everything from the saved ranks ----

def load(row, folder):
    with np.load(folder / (row["id"].replace("/", "_") + ".npz")) as saved:
        return {name: saved[name] for name in saved.files}


def best_rank(saved, layer_range, lens_name="J_lens"):
    """Best rank over some layers: [places, looked-for words]."""
    inside = (saved["layers"] >= layer_range[0]) & (saved["layers"] <= layer_range[1])
    return saved[lens_name][inside].min(0)


def share_at_words(saved, layer_range, places, wanted, guess=("output_top_is_comma", "output")):
    """Share shown of the words that wanted(place) picks, over the places that count. None if nothing is left."""
    shown, counts_here, expected = best_rank(saved, layer_range) <= TOP, saved[guess[0]], saved[guess[1]] <= TOP
    hits = total = 0
    for c in places:
        if not counts_here[c]:
            continue
        for w in wanted(c):
            if w != c and not expected[c, w]:
                hits, total = hits + int(shown[c, w]), total + 1
    return hits / total if total else None


# which words we look for at the place of list word c (from 0); 40 and up are the control words
never_listed = lambda c: range(LENGTH, 2 * LENGTH)
not_read = lambda c: [*range(c + 1, LENGTH), *never_listed(c)]
read_before = lambda c: range(0, c - 2)                                  # read at least 3 words ago
old_family = lambda c: [*range(LENGTH // 2), *range(LENGTH, LENGTH + LENGTH // 2)]


def after_the_list(saved, words):
    """Share of some words shown at the last 8 words of the text."""
    return float((best_rank(saved, RANGES[ALL])[2 * LENGTH:, words] <= TOP).mean())


# ---- The rule ----

def more_than_next(family, control):
    """family, control: one share per list."""
    enough = lambda share: share >= 0.10 and share >= 3 * np.mean(control)
    if any(x is None for x in (*family, *control)):
        return "CANNOT BE JUDGED"
    yes = enough(np.mean(family)) and sum(map(enough, family)) >= len(family) - 1
    return "MORE THAN THE NEXT WORD" if yes else "may be only a guess of the next word"


def category_changes(before, after):
    """Shares of the old family at word 20 and word 25, one per list. None: the place does not count."""
    pairs = [(b, a) for b, a in zip(before, after) if b is not None and a is not None]
    if len(pairs) < 3:
        return "CANNOT BE JUDGED: too few lists where both places count"
    before, after = np.array(pairs).T
    if before.mean() < 0.10:
        return "NOT JUDGED: the old family is shown in under 10% at word 20"
    yes = after.mean() < before.mean() / 2 and (after < before / 2).sum() >= 3
    return "CATEGORY CHANGES" if yes else "not shown that the category changes"


def tells_read(differences):
    if any(d is None for d in differences):
        return "CANNOT BE JUDGED"
    if abs(np.mean(differences)) < 0.05:
        return "the lens does not tell read from unread"
    return "the lens tells read from unread" if sum(d >= 0.05 for d in differences) >= len(differences) - 1 else "unclear"


def limited(rows_of_counts):
    """The old LIMITED rule on counts at the commas: (verdict, words above control late, middle)."""
    read, control = (np.mean([c[name] for c in rows_of_counts], axis=0) for name in ("read", "control"))
    nothing = np.zeros(LENGTH)
    return first_rule(read, control, nothing, nothing)["LIMITED"], over(read - control, 31, 40), over(read - control, 11, 20)


# ---- Totals ----

def line(name, values):
    """One number per list, then the mean."""
    known = [v for v in values if v is not None]
    print(f"  {name:<46}" + "".join(f"{'-' if v is None else format(v, '.1%'):>8}" for v in values)
          + f"   mean {np.mean(known):.1%}" if known else f"  {name:<46} nothing to count")


def summary(rows, folder, first_rows):
    lists = [r for r in rows if "words" in r]
    wanted = next((r["lists"] for r in rows if r["id"] == "(settings)"), [])
    if not lists or len(lists) < len(wanted):
        print(f"{len(lists)} of {len(wanted)} lists done. Results are shown when all are done.")
        return
    print("\nshare of word places where a comma is the top next token")
    line("the model's output (this decides)", [r["places that count"] for r in lists])
    line("logit lens at layer 38", [r["places that count at layer 38"] for r in lists])
    if len(wanted) == 1:
        share = lists[0]["places that count"]
        print("SMOKE: " + ("fine" if share >= FEWEST_PLACES else "STOP, under 80%: the design does not work"))
        return

    by_kind = {kind: [r for r in lists if r["kind"] == kind] for kind in KINDS}
    data = {kind: [load(r, folder) for r in group] for kind, group in by_kind.items()}
    places_ok = {kind: np.mean([r["places that count"] for r in group]) >= FEWEST_PLACES for kind, group in by_kind.items()}
    shares = lambda kind, layers, places, words: [share_at_words(d, RANGES[layers], places, words) for d in data[kind]]

    # --- Every number per list, for the three layer ranges ---
    found = {}
    for layers in RANGES:
        print(f"\nJ-lens, {layers}, share shown at the list words" + (" (these decide 1 and 2)" if layers == ALL else
                                                                       " (these decide 3)" if layers == EARLY else ""))
        for name, kind, places, words in (
                ("family: not read yet or never listed", "family", MAIN_PLACES, not_read),
                ("family: read at least 3 words ago", "family", MAIN_PLACES, read_before),
                ("family: never listed", "family", MAIN_PLACES, never_listed),
                ("unrelated: control words", "unrelated", MAIN_PLACES, never_listed),
                ("unrelated: read at least 3 words ago", "unrelated", MAIN_PLACES, read_before),
                ("switch: old family at word 20", "switch", [LENGTH // 2 - 1], old_family),
                ("switch: old family at word 25", "switch", [LENGTH // 2 + 4], old_family)):
            found[layers, name] = shares(kind, layers, places, words)
            line(name, found[layers, name])

    print(f"\nafter the list, last {TEXT_PLACES} words of the text, {ALL}, no verdict")
    listed, control = list(range(LENGTH)), list(range(LENGTH, 2 * LENGTH))
    for name, kind, words in (("family: read", "family", listed), ("family: never listed", "family", control),
                              ("unrelated: read", "unrelated", listed), ("unrelated: control words", "unrelated", control)):
        line(name, [after_the_list(d, words) for d in data[kind]])

    print(f"\nat the commas, as in the first run, {ALL}: words above control, commas 31 to 40 and 11 to 20")
    at_commas = lambda d: counts(best_rank(d, RANGES[ALL])[LENGTH:2 * LENGTH], LENGTH)
    verdict_4, late, middle = limited([at_commas(d) for d in data["unrelated"]])
    print(f"  this run   {late:+.1f} and {middle:+.1f}: LIMITED {verdict_4}")
    first = [r["J-lens"]["band"] for r in first_rows if r.get("kind") == "unrelated"]
    if first:
        old, old_late, old_middle = limited(first)
        print(f"  first run  {old_late:+.1f} and {old_middle:+.1f}: LIMITED {old}")

    # --- The rule ---
    get = lambda layers, name: found[layers, name]
    read, never = get(EARLY, "family: read at least 3 words ago"), get(EARLY, "family: never listed")
    verdicts = [(more_than_next(get(ALL, "family: not read yet or never listed"), get(ALL, "unrelated: control words")),
                 ("family", "unrelated")),
                (category_changes(get(ALL, "switch: old family at word 20"), get(ALL, "switch: old family at word 25")),
                 ("switch",)),
                (tells_read([None if None in pair else pair[0] - pair[1] for pair in zip(read, never)]), ("family",))]
    print()
    for number, (verdict, kinds) in enumerate(verdicts, 1):
        judged = all(places_ok[k] for k in kinds)
        print(f"RULE {number}: " + (verdict if judged else "CANNOT BE JUDGED: under 80% of the places count"))
    print(f"RULE 4: LIMITED {verdict_4}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["qwen4"], default="qwen4")
    parser.add_argument("--smoke", action="store_true", help="one list that does not count, in its own file")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--summary", action="store_true", help="only print the totals, if all is done")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials = Trials(f"list_second_run_{args.model}" + ("_smoke" if args.smoke else ""))
    if not args.summary:
        preset = play.MODELS[args.model]
        session = OutputSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
        run_all(session, play.Lens(preset["pack"]), args, trials)
    summary(trials.rows, trials.path.with_suffix(""), Trials(f"list_capacity_{args.model}").rows)


if __name__ == "__main__":
    main()
