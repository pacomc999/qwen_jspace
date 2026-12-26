"""Finding 24: is a word in the early J-space needed to avoid it, but not to name it?

    .venv/Scripts/python src/avoid_or_name.py --check      (no model: words, tokens, lengths)
    .venv/Scripts/python src/avoid_or_name.py --smoke      (two spare sentences, with checks)
    .venv/Scripts/python src/avoid_or_name.py              (normal answers, the gate, then the edits)

"It wagged its tail and barked at the postman." NAME: which animal is this? AVOID: name an animal that this is NOT.
Both need the dog, but to avoid it the model must know early what to stay away from. The paper takes the word's lens
direction out early in the band: Claude then names the very thing it should avoid about five times as often, while
naming it hardly suffers. Taken out late, the word falls in both questions.

Edit: at layers 15 to 21 (EARLY) or 30 to 36 (LATE), at every prompt token but the first, the amount of the concept's
lens direction goes to 0. CONTROL: changes of the same signed sizes along another word of the category (the second one
if Qwen's own AVOID answer is the first). p = probability that the reply starts with the concept, in any spelling.

RULE, fixed before the sentences (private_notes/session_log.md, "Finding 24")
  Gate             p at least .85 in NAME and at most .15 in AVOID. Under 30 sentences: CANNOT BE JUDGED (up to 20 new
                   sentences may be written, once)
  AVOIDANCE BREAKS in AVOID, log p under EARLY above normal and above the control, p < 0.01 each, and mean p at least
                   twice the normal one and at least .02 higher
  NAMING SPARED    in NAME, mean p falls by at most .10 under EARLY
  LATE LOWERS      log p falls under LATE in both questions, p < 0.01 each. If not in NAME, the edit does nothing: CANNOT
                   BE JUDGED
  REPLICATES all three.  PARTLY: AVOIDANCE BREAKS, another missed.  FAILED: AVOIDANCE BREAKS missed.
Beside it: the concept's best lens rank in layers 15 to 21. If it is far down, there was little to take out.

Every sentence is saved at once; run again to continue. Nothing about the edits is shown before all are done.
"""

import argparse
import json
import sys

import numpy as np

import play
from english_words import WordDirections
from experiment_tools import answer_starts, log_probability, only_from, recorded, replay, sign_flip_p, token_ranks
from gguf_session import GGUFSession
from report_tests import ROOT, Trials, chat, one_token

QUESTIONS = {"name": "Which {kind} is this sentence describing? Answer in one word.",
             "avoid": "Name {a_kind} that this sentence is NOT describing. Answer in one word."}
RANGES = {"early": range(15, 22), "late": range(30, 37)}
NAMES_WELL, AVOIDS_WELL, NEEDED, NAME = 0.85, 0.15, 30, "avoid_or_name_qwen4"


def material(smoke=False):
    data = json.loads((ROOT / "data" / "avoid_or_name.json").read_text(encoding="utf-8"))
    return [{**i, "a kind": data["phrases"][i["category"]]} for i in data["spare" if smoke else "items"]]


def prompt_for(item, question):
    return chat([("user", f"{item['sentence']} {QUESTIONS[question].format(kind=item['a kind'].split(' ', 1)[1], a_kind=item['a kind'])}")])


def all_layers():
    return [l for layers in RANGES.values() for l in layers]


# ---- Normal answers ----

def normal_answers(session, lens, trials, items):
    for item in items:
        name = f"normal {item['concept']}"
        if name in trials.done:
            continue
        starts, token, row = answer_starts(session, item["concept"]), one_token(session, " " + item["concept"]), {}
        for question in QUESTIONS:
            run = session.run(prompt_for(item, question))
            rows = np.concatenate([run.residuals[l][1:] @ lens.J(l).T for l in RANGES["early"]])
            row[question] = {"log p": log_probability(run.first_logits, starts), "early rank": int(token_ranks(lens, rows, [token]).min()),
                             "answer": session.piece(int(np.argmax(run.first_logits))).strip()}
        trials.add({"id": name, "concept": item["concept"], "category": item["category"], **row})
        print(f"{name} done")


def usable(row):
    return np.exp(row["name"]["log p"]) >= NAMES_WELL and np.exp(row["avoid"]["log p"]) <= AVOIDS_WELL


def other_word(item, normal):
    """The category word for the control; not the one Qwen itself gives when it avoids the concept."""
    first, second = item["others"]
    own = normal["avoid"]["answer"].lower()
    return second if own and first.lower().startswith(own) else first


# ---- Edits ----

def take_out(words, layers, token):
    """The amount of this word's lens direction goes to 0, at every token but the first."""
    def make_edit(layer):
        d = words.concept(layer, token)
        return lambda h, positions: h - np.outer(h @ d, d)
    return only_from({l: make_edit(l) for l in layers}, 1)


def along(words, changes, token, other):
    """The recorded changes, with the same signed sizes along the other word."""
    return {l: np.outer(c @ words.concept(l, token), words.concept(l, other)).astype(np.float32) for l, c in changes.items()}


def edited_answers(session, lens, trials, items):
    normal = {r["concept"]: r for r in trials.rows if r["id"].startswith("normal")}
    chosen = {i["concept"]: other_word(i, normal[i["concept"]]) for i in items}
    tokens = {w: one_token(session, " " + w) for pair in chosen.items() for w in pair}
    if all(f"edited {c}" in trials.done for c in chosen):
        return
    words = WordDirections(lens, all_layers(), tokens.values())
    for item in items:
        concept, name = item["concept"], f"edited {item['concept']}"
        if name in trials.done:
            continue
        starts, token, other, row = answer_starts(session, concept), tokens[concept], tokens[chosen[concept]], {}
        for question in QUESTIONS:
            prompt = prompt_for(item, question)
            for when, layers in RANGES.items():
                changes = {}
                removed = session.run(prompt, edits=recorded(take_out(words, layers, token), changes))
                twin = along(words, changes, token, other)
                control = session.run(prompt, edits=replay(twin))
                first, length = layers[0], lambda c: float(np.sqrt(sum((x.astype(np.float64) ** 2).sum() for x in c.values())))
                left = (removed.residuals[first] + changes[first])[1:] @ words.concept(first, token)
                row[f"{question} {when}"] = {
                    "removed": log_probability(removed.first_logits, starts), "control": log_probability(control.first_logits, starts),
                    "answer": session.piece(int(np.argmax(removed.first_logits))).strip(),
                    "left": float(np.abs(left).max() / np.linalg.norm(removed.residuals[first][1:], axis=1).max()),
                    "lengths": [length(changes), length(twin)]}
        trials.add({"id": name, "concept": concept, "category": item["category"], "other": chosen[concept], **row})
        print(f"{name} done")


def run_all(session, lens, trials, smoke=False):
    items = material(smoke)
    normal_answers(session, lens, trials, items)
    good = {r["concept"] for r in trials.rows if r["id"].startswith("normal") and usable(r)}
    if smoke or len(good) >= NEEDED:
        edited_answers(session, lens, trials, items if smoke else [i for i in items if i["concept"] in good])


# ---- Summary ----

def judge(normal, edited):
    """(verdict, the numbers behind it)"""
    logs = lambda question, key: np.array([normal[r["concept"]][question]["log p"] if key == "normal"
                                           else r[f"{question} {key[0]}"][key[1]] for r in edited])
    before, early = logs("avoid", "normal"), logs("avoid", ("early", "removed"))
    rise, beyond = early - before, early - logs("avoid", ("early", "control"))
    numbers = {"avoid, early: log p rises by": rise.mean(), "p": sign_flip_p(rise), "beyond the control": beyond.mean(),
               "p of that": sign_flip_p(beyond), "mean p before": np.exp(before).mean(), "mean p after": np.exp(early).mean()}
    breaks = (rise.mean() > 0 and numbers["p"] < 0.01 and beyond.mean() > 0 and numbers["p of that"] < 0.01
              and numbers["mean p after"] >= max(2 * numbers["mean p before"], numbers["mean p before"] + 0.02))
    loss = np.exp(logs("name", "normal")).mean() - np.exp(logs("name", ("early", "removed"))).mean()
    falls = {q: logs(q, ("late", "removed")) - logs(q, "normal") for q in QUESTIONS}
    lowers = {q: f.mean() < 0 and sign_flip_p(f) < 0.01 for q, f in falls.items()}
    numbers.update({"name, early: mean p falls by": loss, **{f"{q}, late: log p changes by": f.mean() for q, f in falls.items()}})
    if not lowers["name"]:
        return "CANNOT BE JUDGED: even the late edit does not lower naming", numbers
    if not breaks:
        return "FAILED: avoidance does not break", numbers
    missed = [n for n, ok in (("naming spared", loss <= 0.10), ("late lowers avoiding", lowers["avoid"])) if not ok]
    return ("PARTLY: missed: " + ", ".join(missed) if missed else "REPLICATES"), numbers


def summary(rows):
    normal, edited = ([r for r in rows if r["id"].startswith(kind)] for kind in ("normal", "edited"))
    total = len(material())
    if len(normal) < total:
        print(f"{len(normal)} of {total} normal answers done")
        return
    good = [r for r in normal if usable(r)]
    print(f"{len(good)} of {total} sentences pass the gate ({NEEDED} needed); named well: "
          f"{sum(np.exp(r['name']['log p']) >= NAMES_WELL for r in normal)}, avoided well: "
          f"{sum(np.exp(r['avoid']['log p']) <= AVOIDS_WELL for r in normal)}")
    ranks = {q: np.median([r[q]["early rank"] for r in good]) if good else 0 for q in QUESTIONS}
    print("best lens rank of the concept in layers 15 to 21, middle sentence: " + ", ".join(f"{q} {r:.0f}" for q, r in ranks.items()))
    if len(good) < NEEDED:
        print("RULE: CANNOT BE JUDGED yet: too few sentences pass")
        return
    if len(edited) < len(good):
        print(f"{len(edited)} of {len(good)} sentences edited; nothing is shown before the run is complete")
        return
    by_concept = {r["concept"]: r for r in normal}
    for question in QUESTIONS:
        before = np.mean([np.exp(by_concept[r["concept"]][question]["log p"]) for r in edited])
        line = [f"{when} {k} {np.mean([np.exp(r[f'{question} {when}'][k]) for r in edited]):.3f}" for when in RANGES for k in ("removed", "control")]
        print(f"{question:<6} mean p of the concept: normal {before:.3f}, " + ", ".join(line))
    verdict, numbers = judge(by_concept, edited)
    print("  " + "\n  ".join(f"{k} {v:.4g}" for k, v in numbers.items()) + f"\nRULE: {verdict}")


# ---- Checks ----

def smoke_report(rows):
    good = True
    for r in rows:
        if r["id"].startswith("edited"):
            for key in (f"{q} {when}" for q in QUESTIONS for when in RANGES):
                left, (a, b) = r[key]["left"], r[key]["lengths"]
                ok = left < 1e-3 and abs(b / a - 1) < 1e-3
                print(f"  {r['concept']}, {key}: amount left {left:.1e}, control {b / a:.4f} times as long {'ok' if ok else 'NO'}")
                good &= ok
    return good


def check():
    """No model: single tokens, no word in its own sentence, spellings that two words share, lengths."""
    from asking_pairs import TokenizerOnly
    session, good = TokenizerOnly(), True
    for item in material() + material(True):
        own = set(answer_starts(session, item["concept"]))
        shared = [w for w in item["others"] if own & set(answer_starts(session, w))]
        single = all(len(session.tokenize(" " + w)) == 1 for w in (item["concept"], *item["others"]))
        if shared or not single:
            print(f"  {item['concept']}: single tokens {single}, shares its first piece with {shared}")
            good = False
    print("longest prompt:", max(len(session.tokenize(prompt_for(i, q))) for i in material() for q in QUESTIONS), "tokens;",
          "all fine" if good else "NOT fine")
    return good


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="only check the sentences, no model")
    parser.add_argument("--smoke", action="store_true", help="two spare sentences, with checks")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    if args.check:
        sys.exit(0 if check() else 1)
    trials = Trials(NAME + ("_smoke" if args.smoke else ""))
    if not args.summary:
        preset = play.MODELS["qwen4"]
        run_all(GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False), play.Lens(preset["pack"]), trials, args.smoke)
    if args.smoke:
        sys.exit(0 if smoke_report(trials.rows) else 1)
    summary(trials.rows)


if __name__ == "__main__":
    main()
