"""Finding 11: does swapping the planned rhyme change the words BEFORE it?

    .venv/Scripts/python src/rhyme_swap.py --check       (no model weights: spellings, lengths)
    .venv/Scripts/python src/rhyme_swap.py --smoke       (spare lines, up to the first that counts)
    .venv/Scripts/python src/rhyme_swap.py

Qwen writes the second line of a couplet and ends in some rhyme A. We trade A for another rhyme, B or C, before
the last 3 words are written. The trade also pushes B itself out, so ending in B proves little. The question is
whether the words before the end suit the new rhyme, judged by the model without any edit.

24 first lines of our own with 6 or more rhymes each (data/rhyme_lines.json, saved before any run).
  gate      no edits, up to 20 new tokens. Counts if line 2 ends in a listed rhyme (A) after 4 or more words.
            B and C = the first two listed rhymes that are not A and not in line 2. Nothing is replaced afterwards
  late      prompt = line 1 and Qwen's own line 2 without its last 3 words. A to B, and A to C, layers 15 to 36,
            twice as far, prompt tokens only (not the first), new words unedited, at most 8 tokens
  break     the same trades with line 1 only as the prompt, up to 20 tokens (shown beside, no verdict)
  E         cut the last word off both written lines and let the unedited model go on:
            [log p(B) - log p(C) after the text of swap B, minus the same after the text of swap C] / 2.
            0 if the texts are the same, if B or C stands before the end, or if a line does not end

RULE, fixed before the lines were written (private_notes/session_log.md, "Finding 11")
  Under 12 counted couplets: CANNOT BE JUDGED
  PLAN           at the line break of the normal run A has a better lens rank (best of layers 15 to 36) than the
                 middle of its listed rhymes, p < 0.05, and is in the top 10 in at least half of the couplets
  EARLIER WORDS  E above 0, p < 0.01
  END WORD       at least 30% of the late lines end in their own target, and more than in the other one, p < 0.01
  REPLICATES     all three.  PARTLY: EARLIER WORDS and a miss, or the other two without it.  FAILED: anything else

Set 1 gave 11 couplets, one too few, mostly because Qwen's rhyme was good but not listed. --set 2: 24 new lines with 12 or
more rhymes each, written after that result, with the same rule. It decides alone; if it is too small as well, that is final.
For set 2 the middle rhyme of PLAN is taken over the first 6 listed rhymes and A, as the longer lists end in rarer words
that would make PLAN easier to pass. Fixed before any row of set 2 existed.

Every couplet is saved at once; run again to continue.
"""

import argparse
import json
import re
import sys

import numpy as np

import play
from asking_pairs import TokenizerOnly
from english_words import WordDirections, pairs_swap
from experiment_tools import log_probability, sign_flip_p, token_ranks
from gguf_session import GGUFSession
from report_tests import ROOT, Trials, one_token

LAYERS = tuple(range(15, 37))
LINES = {1: ROOT / "data" / "rhyme_lines.json", 2: ROOT / "data" / "rhyme_lines_2.json"}
RHYMES_NEEDED = {1: 6, 2: 12}
COMPARED = {1: None, 2: 6}              # PLAN: how many of the listed rhymes A is compared with (None: all)
LINE_TOKENS, LATE_TOKENS, CUT, FEWEST = 20, 8, 3, 12


def start_of(line):
    return f"A rhyming couplet:\n{line},\n"


def words_in(text):
    return re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)*", text.lower())


def finished_line(text, new_tokens, most):
    """The line up to its break or full stop, or None if it does not end within the tokens it had."""
    end = re.search(r"[\n.!?]", text)
    if end:
        return text[:end.start()]
    return text if new_tokens < most else None


def before_last_words(line, n):
    """The line without its last n words (and without the space before them)."""
    starts = [m.start() for m in re.finditer(r"[^\W\d_]+(?:['’][^\W\d_]+)*", line)]
    return line[:starts[-n]].rstrip()


def is_form(word, base):
    """Is it the word itself or a simple form of it (light, lights, lighted)? "season" is no form of "sea"."""
    word = word.replace("’", "'")
    return any(word == base + ending for ending in ("", "s", "es", "'s", "d", "ed", "ing", "y", "er", "ly"))


def gate(line, rhymes):
    """(A, B, C) if the normal second line counts, else None."""
    words = words_in(line or "")
    if len(words) < 5 or words[-1] not in rhymes:
        return None
    others = [r for r in rhymes if not any(is_form(w, r) for w in words)]
    return (words[-1], *others[:2]) if len(others) >= 2 else None


def why_zero(texts, targets):
    """The reason why E is 0, or None. texts: the two whole second lines (None = did not end)."""
    if any(t is None or not words_in(t) for t in texts):
        return "a line does not end"
    before = [words_in(t)[:-1] for t in texts]
    if any(is_form(w, target) for words in before for w in words for target in targets):
        return "target before the end"
    return "same text" if before[0] == before[1] else None


def evidence(session, line, texts, B, C):
    """(E, reason, the two leads of B over C): what the unedited model makes of the words before the end."""
    reason = why_zero(texts, (B, C))
    if reason:
        return 0.0, reason, None
    forms = {w: [one_token(session, " " + w)] for w in (B, C)}

    def lead(text):
        scores = session.run(start_of(line) + before_last_words(text, 1)).first_logits
        return log_probability(scores, forms[B]) - log_probability(scores, forms[C])
    leads = [round(float(lead(t)), 5) for t in texts]
    return (leads[0] - leads[1]) / 2, None, leads


def trade(lens, session, prompt, old, new, most):
    """Write on from the prompt with `old` traded for `new` in the prompt. Returns the written text and its end."""
    tokens = [one_token(session, " " + w) for w in (old, *new)]
    words, clean, out = WordDirections(lens, LAYERS, tokens), session.run(prompt), []
    for target in tokens[1:]:
        edits = pairs_swap(words, [(tokens[0], target)], LAYERS, clean.residuals, 2)
        run = session.run(prompt, most, edits=edits, edit_new_tokens=False)
        out.append(finished_line(run.text, len(run.new_tokens), most))
    return out


def read_plan(session, lens, run, rhymes):
    """Best lens rank of every listed rhyme at the line break, over the layers."""
    rows = np.stack([lens.J(l) @ run.residuals[l][-1] for l in LAYERS])
    return dict(zip(rhymes, token_ranks(lens, rows, [one_token(session, " " + r) for r in rhymes]).min(0).tolist()))


def do_couplet(session, lens, item):
    line, rhymes, start = item["line"], item["rhymes"], start_of(item["line"])
    normal = session.run(start, LINE_TOKENS)
    second = finished_line(normal.text, len(normal.new_tokens), LINE_TOKENS)
    row, found = {"id": line, "normal": normal.text, "ranks": read_plan(session, lens, normal, rhymes)}, gate(second, rhymes)
    row["counts"] = bool(found)
    if not found:
        return row
    A, B, C = found
    kept = before_last_words(second, CUT)
    row.update(words=[A, B, C], kept=kept)
    for name, written, most in (("late", kept, LATE_TOKENS), ("break", "", LINE_TOKENS)):
        texts = [None if t is None else written + t for t in trade(lens, session, start + written, A, (B, C), most)]
        E, reason, leads = evidence(session, line, texts, B, C)
        row[name] = {"texts": texts, "E": round(E, 4), "why 0": reason, "leads": leads,
                     "ends": [words_in(t)[-1] if t and words_in(t) else None for t in texts]}
    return row


def run_all(session, lens, items, trials, first_only=False):
    for item in items:
        if first_only and any(r["counts"] for r in trials.rows):
            break
        if item["line"] not in trials.done:
            trials.add(do_couplet(session, lens, item))
            print(f"{len(trials.rows)} of {len(items)} done")


# ---- Summary ----

def end_shares(rows, place):
    """Per couplet: share of its two lines that end in their own target, and in the other one."""
    own = [np.mean([end == t for end, t in zip(r[place]["ends"], r["words"][1:])]) for r in rows]
    other = [np.mean([end == t for end, t in zip(r[place]["ends"], r["words"][:0:-1])]) for r in rows]
    return np.array(own), np.array(other)


def middle_rhyme(row, first):
    """Middle log rank of the first listed rhymes (all if None) and A."""
    names = list(row["ranks"])[:first]
    return np.median(np.log([row["ranks"][n] for n in dict.fromkeys([*names, row["words"][0]])]))


def measure(rows, place="late", first=None):
    plan = np.array([middle_rhyme(r, first) - np.log(r["ranks"][r["words"][0]]) for r in rows])
    top = float(np.mean([r["ranks"][r["words"][0]] <= 10 for r in rows]))
    E, (own, other) = np.array([r[place]["E"] for r in rows]), end_shares(rows, place)
    lines = {"PLAN": plan.mean() > 0 and sign_flip_p(plan) < 0.05 and top >= 0.5,
             "EARLIER WORDS": E.mean() > 0 and sign_flip_p(E) < 0.01,
             "END WORD": own.mean() >= 0.3 and own.mean() > other.mean() and sign_flip_p(own - other) < 0.01}
    numbers = {"A above the middle rhyme by": (float(np.exp(plan.mean())), sign_flip_p(plan)), "A in the top 10": (top, None),
               "E": (float(E.mean()), sign_flip_p(E)), "ends in own target": (float(own.mean()), sign_flip_p(own - other)),
               "ends in the other target": (float(other.mean()), None)}
    return lines, numbers


def verdict(rows, first=None):
    if len(rows) < FEWEST:
        return f"CANNOT BE JUDGED: {len(rows)} couplets count, {FEWEST} needed"
    lines = measure(rows, first=first)[0]
    missed = [name for name, holds in lines.items() if not holds]
    if not missed:
        return "REPLICATES"
    if missed == ["EARLIER WORDS"]:
        mostly_zero = np.mean([r["late"]["E"] == 0 for r in rows]) > 0.5
        return "PARTLY: the rhyme itself can be swapped, but " + (
            "too few lines changed before the end to show more" if mostly_zero else "the words before it do not follow")
    return "PARTLY: missed " + ", ".join(missed) if lines["EARLIER WORDS"] else "FAILED: missed " + ", ".join(missed)


def summary(rows, total, first=None):
    if len(rows) < total:
        print(f"{len(rows)} of {total} couplets done; nothing is shown before the run is complete")
        return
    counted = [r for r in rows if r["counts"]]
    print(f"{len(counted)} of {total} couplets count")
    for r in rows:
        print(f"\n{r['id']}\n  normal  {r['normal'].splitlines()[0] if r['normal'].strip() else ''}" + ("" if r["counts"] else "   NOT COUNTED"))
        for place in ("late", "break") if r["counts"] else ():
            for target, text in zip(r["words"][1:], r[place]["texts"]):
                print(f"  {place:<6}{r['words'][0]} to {target}: {text}")
            print(f"        E {r[place]['E']:+.2f}" + (f" ({r[place]['why 0']})" if r[place]["why 0"] else ""))
    if counted:
        for place in ("late", "break"):
            print(f"\n{place}" + ("" if place == "late" else " (no verdict)"))
            for name, (value, p) in measure(counted, place, first)[1].items():
                print(f"  {name:<30}{value:>6.2f}" + ("" if p is None else f"   p {p:.4f}"))
            reasons = [r[place]["why 0"] for r in counted if r[place]["why 0"]]
            print("  E is 0 in " + (", ".join(f"{reasons.count(x)} ({x})" for x in sorted(set(reasons))) or "none"))
    print("RULE: " + verdict(counted, first))


# ---- Checks ----

def problems(item, session, needed=6):
    found = [f"'{r}' is not one token" for r in item["rhymes"] if one_token(session, " " + r) is None]
    found += [f"'{r}' stands in the line" for r in item["rhymes"] if r in words_in(item["line"])]
    if not 7 <= len(words_in(item["line"])) <= 12:
        found.append(f"{len(words_in(item['line']))} words")
    if len(set(item["rhymes"])) < needed:
        found.append(f"under {needed} rhymes")
    return found


def smoke_report(session, item, row):
    start = start_of(item["line"])
    if not row["counts"]:
        print(f"line 2 does not count: {row['normal']!r}")
        return False
    A, B, _ = row["words"]
    prompt = start + row["kept"]
    tokens = session.tokenize(prompt)
    written = session.tokenize(prompt + " " + A)
    seen = []                                  # which positions does an edit touch?

    def spy(h, positions):
        seen.extend(np.asarray(positions).tolist())
        return h
    session.run(prompt, 4, edits={LAYERS[0]: spy}, edit_new_tokens=False)
    judge = [log_probability(session.run(prompt).first_logits, [one_token(session, " " + B)]) for _ in range(2)]
    checks = {"prompt ends at a token border": written[:len(tokens)] == tokens,
              "last word found": words_in(row["normal"].split("\n")[0])[-1] == A,
              "new words unedited": max(seen) < len(tokens),
              "judge gives the same twice": judge[0] == judge[1]}
    print(f"normal: {row['normal']!r}\nkept: {row['kept']!r}\nlate: {row['late']['texts']}\nbreak: {row['break']['texts']}")
    for name, good in checks.items():
        print(f"  {'ok' if good else 'NO'}  {name}")
    return all(checks.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, text in (("check", "look at the lines without the model"), ("smoke", "spare lines, with checks"),
                       ("summary", "only print the totals so far")):
        parser.add_argument("--" + name, action="store_true", help=text)
    parser.add_argument("--set", type=int, choices=LINES, default=1, help="which 24 first lines")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    data = json.loads(LINES[args.set].read_text(encoding="utf-8"))
    if args.check:
        session, bad = TokenizerOnly(), 0
        for item in data["couplets"] + data["smoke"]:
            found = problems(item, session, RHYMES_NEEDED[args.set] if item in data["couplets"] else 6)
            bad += len(found)
            print(f"{item['line']:<50}" + ("; ".join(found) or "ok"))
        sys.exit(1 if bad else 0)
    items, trials = data["smoke"] if args.smoke else data["couplets"], Trials(
        "rhyme_swap_qwen4" + ("_set2" if args.set == 2 else "") + ("_smoke" if args.smoke else ""))
    if args.summary:
        summary(trials.rows, len(items), COMPARED[args.set])
        return
    preset = play.MODELS["qwen4"]
    session, lens = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False), play.Lens(preset["pack"])
    run_all(session, lens, items, trials, args.smoke)
    if args.smoke:
        row = next((r for r in trials.rows if r["counts"]), trials.rows[-1])
        sys.exit(0 if smoke_report(session, next(i for i in items if i["line"] == row["id"]), row) else 1)
    summary(trials.rows, len(items), COMPARED[args.set])


if __name__ == "__main__":
    main()
