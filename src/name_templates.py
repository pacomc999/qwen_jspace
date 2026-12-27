"""Finding 53: can a template made from texts stand for a name of several tokens, such as "Machu Picchu"?

    .venv/Scripts/python src/name_templates.py questions      (model: which two step questions does Qwen get right?)
    .venv/Scripts/python src/name_templates.py check          (no model: the texts)
    .venv/Scripts/python src/name_templates.py read           (model: 600 short texts, the last token's state)
    .venv/Scripts/python src/name_templates.py build          (no model: the templates and the gate)
    .venv/Scripts/python src/name_templates.py swap           (model: 20 swaps, three kinds)
    .venv/Scripts/python src/name_templates.py summary

The lens gives a direction for one token. A name of several tokens has none, so the paper makes one from texts that break
off just before the name. 10 pairs of names, each name with a two step question that needs it ("The Inca city that Hiram
Bingham made famous in 1911 lies in the country of") and that Qwen gets right. 30 texts per name: a description without the
name and one of 30 endings that all names share. 25 texts make the template, 5 test it.
TEMPLATE = mean last state of the name's texts minus that of the other names, whitened: divided by the spread within
the names (all layers from 15 to 36, ridge as large as the mean variance).

RULE, fixed before the texts (private_notes/session_log.md, "53, words of several tokens", with the review of 26 Dec)
  GATE     the 5 held out texts point to their own name among all 20 in at least 80%, and to their own name rather than
           to its partner in at least 80%.  Else CANNOT BE JUDGED
  Swaps both ways at double strength, layers 15 to 36, prompt only, never the first token: with the templates, with
  the lens directions of the names' FIRST PIECES, and the TWIN of the template swap (numbers shuffled).
  PARTLY (the most it can give): the new answer is on top with templates in at least 30% of the 20 swaps, with TWIN in at most
           5%, and more often than with first pieces (exact sign flips over the 10 pairs, p < 0.05).  FAILED: else.
  A hit: the top next word starts the new answer AND the written text begins with it (" it" alone is not Italy).
Beside it: McNemar over the 20 swaps, the sizes of the changes, and how often Qwen goes on with the name after a text: its first
piece or a fixed opener ("Mount" Vesuvius, "Arthur" Schopenhauer; list in data/name_pairs.json, fixed before the run). If that is under half, "the texts bring the topic, not clearly the name".

SECOND SET (--set 2), decided after the first set missed the gate (56% among all) and before any swap; its result is final. The
first endings ("The clue points to") made Qwen write "the", so the states did not stand before the name. Same descriptions, pairs,
split, gate and rule; only the 30 endings are new. Stage "endings" tries 40 candidates (data/name_endings.json) on 5 names that the
test never uses. By share of "goes on with the name", ties in list order: 30 endings, no last token more than 4 times, at most 15
with a line break, at least 10 different last tokens, mean share at least 50%, else there is no second set. The 5 test endings are drawn
at random (fixed seed) so that their last tokens stand in no training ending.
"""

import argparse
import json
import re
import sys
import zlib

import numpy as np

import play
import report_tests
from asking_loads import exact_flip_p
from english_words import WordDirections
from experiment_tools import answer_starts, mcnemar, only_from, recorded, shuffled_replay
from gguf_session import GGUFSession
from remove_jspace import first_word_right, why_not
from report_tests import Trials, rank

DATA, LAYERS, NAME = report_tests.ROOT / "data", list(range(15, 37)), "name_templates_qwen4"
TRAIN, TEXTS, PLACES, PEOPLE = 25, 30, 6, 4
VERSIONS, NEW_WORDS = ("templates", "first pieces", "twin"), 6


FIRST_SET, SECOND_SET = NAME, NAME + "_set2"
CHOSEN = "name_endings_chosen.json"
MOST_PER_TOKEN, MOST_QUIZ, FEWEST_TOKENS, SEED = 4, 15, 10, 53


def folder():
    return report_tests.ROOT / "results" / "report_tests" / NAME


def material():
    return json.loads((DATA / "name_pairs.json").read_text(encoding="utf-8"))["pairs"]


def texts():
    """{name: its 30 texts}, each a description and an ending"""
    data = json.loads((DATA / "name_texts.json").read_text(encoding="utf-8"))
    return {name: [joined(d, e) for d, e in zip(descriptions, endings_used())] for name, descriptions in data["texts"].items()}


def joined(description, ending):
    return description + ("" if ending.startswith("\n") else " ") + ending


def endings_used():
    """The first 25 stand in the training texts, the last 5 in the held out ones."""
    file = CHOSEN if NAME == SECOND_SET else "name_texts.json"
    return json.loads((DATA / file).read_text(encoding="utf-8"))["endings"]


# ---- The endings of the second set ----

def try_endings(session, trials):
    data = json.loads((DATA / "name_endings.json").read_text(encoding="utf-8"))
    for number, ending in enumerate(data["candidates"]):
        for side in data["trial names"]:
            key = f"{number}/{side['name']}"
            if key in trials.done:
                continue
            wanted = {session.tokenize(" " + w)[0] for w in (side["name"], *side["openers"])}
            top = int(np.argmax(session.run(joined(side["description"], ending)).first_logits))
            trials.add({"id": key, "ending": number, "goes on with the name": top in wanted, "next word": session.piece(top)})


def choose_endings(shares, last_tokens, quiz):
    """Numbers of 25 training and 5 test endings, or None with the reason."""
    chosen = []
    for n in sorted(range(len(shares)), key=lambda n: (-shares[n], n)):
        same = sum(last_tokens[c] == last_tokens[n] for c in chosen)
        if len(chosen) < TEXTS and same < MOST_PER_TOKEN and not (quiz[n] and sum(quiz[c] for c in chosen) >= MOST_QUIZ):
            chosen.append(n)
    if len(chosen) < TEXTS or len({last_tokens[c] for c in chosen}) < FEWEST_TOKENS:
        return None, "the 30 endings are not varied enough"
    if np.mean([shares[c] for c in chosen]) < 0.5:
        return None, f"Qwen goes on with the name after {np.mean([shares[c] for c in chosen]):.0%} of the best 30, 50% needed"
    rng = np.random.default_rng(SEED)
    for _ in range(100000):
        test = sorted(rng.choice(chosen, TEXTS - TRAIN, replace=False).tolist())
        training = sorted(set(chosen) - set(test))
        if not {last_tokens[t] for t in test} & {last_tokens[t] for t in training}:
            return training + test, "fine"
    return None, "no draw keeps the last tokens of the test endings apart"


def report_endings(session, trials):
    candidates = json.loads((DATA / "name_endings.json").read_text(encoding="utf-8"))["candidates"]
    shares = [np.mean([r["goes on with the name"] for r in trials.rows if r["ending"] == n]) for n in range(len(candidates))]
    last = [session.tokenize(joined("A thing.", e))[-1] for e in candidates]
    order, reason = choose_endings(shares, last, [e.startswith("\n") for e in candidates])
    for n, e in enumerate(candidates):
        print(f"{shares[n]:>5.0%}  {'test ' if order and n in order[TRAIN:] else 'train' if order and n in order else '     '}  {e!r}")
    print(f"mean share of the chosen: {np.mean([shares[n] for n in order]):.0%}, {len({last[n] for n in order})} last tokens" if order else f"NO second set: {reason}")
    if order:
        text = json.dumps({"about": "Chosen by name_templates.py endings. The last 5 stand in the held out texts.", "endings": [candidates[n] for n in order]}, indent=1)
        (DATA / CHOSEN).write_text(text, encoding="utf-8", newline="\n")
    return bool(order)


# ---- Which questions work ----

def ask_questions(session, trials):
    for number, pair in enumerate(material()):
        for side in pair["names"]:
            if side["name"] in trials.done:
                continue
            wrong, _, run, _, _ = why_not(session, {"prompt": side["question"], "answer": side["answer"]})
            trials.add({"id": side["name"], "pair": number, "kind": pair["kind"], "wrong": wrong, "text": run.text})


def usable_pairs(rows):
    """Numbers of the first 6 pairs of places and 4 of people with both questions right, in the order of the file."""
    right, chosen = {r["id"] for r in rows if not r["wrong"]}, []
    for kind, wanted in (("place", PLACES), ("person", PEOPLE)):
        good = [i for i, pair in enumerate(material()) if pair["kind"] == kind and all(s["name"] in right for s in pair["names"])]
        chosen += good[:wanted]
    return chosen


# ---- The texts ----

def check(session, pairs):
    """No name, no piece of the own name, no answer of the pair in a text; the same 30 endings; 30 different descriptions."""
    good, all_texts = True, texts()
    endings = endings_used()
    names = [s["name"] for p in pairs for s in p["names"]]
    last = [session.tokenize(joined("A thing.", e))[-1] for e in endings]
    good &= len(set(endings)) == TEXTS
    if NAME == SECOND_SET:
        good &= len(set(last)) >= FEWEST_TOKENS and max(map(last.count, last)) <= MOST_PER_TOKEN and not set(last[:TRAIN]) & set(last[TRAIN:])
    firsts = [session.tokenize(" " + n)[0] for n in names]
    good &= len(set(firsts)) == len(names)
    for pair in pairs:
        answers = [s["answer"] for s in pair["names"]]
        starts = [set(answer_starts(session, a)) for a in answers]
        good &= not starts[0] & starts[1]
        for side in pair["names"]:
            own = all_texts.get(side["name"], [])
            # words that begin like an answer or a relative of it; names, their pieces and the questions' titles as whole words
            begins, whole = [*answers, *pair["relatives"]], [*names, *side["name"].split(), *pair["titles"]]
            named = [(w, x) for x in own for w in begins if re.search(rf"\b{re.escape(w)}", x, re.I)]
            named += [(w, x) for x in own for w in whole if re.search(rf"\b{re.escape(w)}\b", x, re.I)]
            if len(set(own)) != TEXTS or named:
                print(f"  {side['name']}: {len(set(own))} different texts, named: {named[:3]}")
                good = False
    longest = max(len(session.tokenize(x)) for n in names for x in all_texts.get(n, [""]))
    print(f"{len(names)} names, {len(set(endings))} endings with {len(set(last))} last tokens, longest text {longest} tokens: {'all fine' if good else 'NOT fine'}")
    return good


def read(session, trials, pairs):
    """The last token's state of every text: one file per name, [texts, layers, width]"""
    folder().mkdir(parents=True, exist_ok=True)
    all_texts = texts()
    for side in (s for p in pairs for s in p["names"]):
        name = side["name"]
        if name in trials.done:
            continue
        states, ranks, tops, first = [], [], [], session.tokenize(" " + name)[0]
        # an opener may itself be cut into pieces: its first piece counts
        openers = {first} | {session.tokenize(" " + o)[0] for o in side["openers"]}
        for text in all_texts[name]:
            run = session.run(text)
            ranks.append(int(rank(run.first_logits, first)))
            tops.append(int(np.argmax(run.first_logits)))
            states.append(np.stack([run.residuals[l][-1] for l in LAYERS]))
        np.save(folder() / f"{name}.npy", np.stack(states).astype(np.float32))
        trials.add({"id": name, "texts": len(states), "ranks of the first piece": ranks,
                    "next words": [session.piece(t) for t in tops], "goes on with the name": [t in openers for t in tops]})
        print(f"{name} read")


# ---- Templates ----

def whitened(differences, residue):
    """(C + ridge)^-1 applied to every row of differences. C: covariance of residue [samples, width]. ridge: mean variance."""
    n, width = residue.shape
    ridge = (residue ** 2).sum() / n / width
    small = residue @ residue.T / n + ridge * np.eye(n)          # [samples, samples] instead of [width, width]
    return (differences - (np.linalg.solve(small, residue @ differences.T) / n).T @ residue) / ridge


def templates_of(states):
    """states: [names, texts, width] at one layer. Returns unit templates [names, width]."""
    train = states[:, :TRAIN].astype(np.float64)
    means = train.mean(1)
    others = (means.sum(0) - means) / (len(means) - 1)
    found = whitened(means - others, (train - means[:, None]).reshape(-1, train.shape[-1]))
    return (found / np.linalg.norm(found, axis=1, keepdims=True)).astype(np.float32)


def pointing(states, templates):
    """[names, held out texts, names]: how far each held out text lies along each template, against the training texts."""
    train, test = (part.astype(np.float64) @ templates.T for part in (states[:, :TRAIN], states[:, TRAIN:]))
    flat = train.reshape(-1, train.shape[-1])
    return (test - flat.mean(0)) / flat.std(0)


def build(names, trials):
    if "(gate)" in trials.done:
        return
    files = [np.load(folder() / f"{n}.npy", mmap_mode="r") for n in names]
    out, points = [], 0
    for i, layer in enumerate(LAYERS):
        states = np.stack([f[:, i] for f in files])
        out.append(templates_of(states))
        points = points + pointing(states, out[-1])
        print(f"layer {layer} built")
    np.save(folder() / "templates.npy", np.stack(out))
    own = np.arange(len(names))
    partner = own ^ 1                                             # the names stand in pairs: 0 and 1, 2 and 3
    among_all = points.argmax(-1) == own[:, None]
    over_partner = points[own, :, own] > points[own, :, partner]
    trials.add({"id": "(gate)", "names": names, "among all": float(among_all.mean()), "over the partner": float(over_partner.mean()),
                "by name": dict(zip(names, among_all.mean(1).round(2).tolist()))})


def gate_passes(row):
    return row["among all"] >= 0.8 and row["over the partner"] >= 0.8


# ---- Swaps ----

class Templates:
    """The templates in the shape that swap_edits expects: concept(layer, number of the name)"""

    def __init__(self):
        self.table = np.load(folder() / "templates.npy")

    def concept(self, layer, number):
        return self.table[LAYERS.index(layer), number]


def swaps(session, lens, trials, pairs):
    names, templates = [s["name"] for p in pairs for s in p["names"]], Templates()
    first = [session.tokenize(" " + n)[0] for n in names]
    pieces = WordDirections(lens, LAYERS, first)
    for pair in pairs:
        for side, other in (pair["names"], pair["names"][::-1]):
            if side["name"] in trials.done:
                continue
            a, b = names.index(side["name"]), names.index(other["name"])
            wrong, prompt, clean, _, _ = why_not(session, {"prompt": side["question"], "answer": side["answer"]})
            wanted, row, changes = answer_starts(session, other["answer"]), {}, {}
            edits = {"templates": lambda: play.swap_edits(templates, a, b, LAYERS, clean.residuals, 2),
                     "first pieces": lambda: play.swap_edits(pieces, first[a], first[b], LAYERS, clean.residuals, 2)}
            for version in VERSIONS:
                edit = (shuffled_replay(changes["templates"], session.n_streams, zlib.crc32(side["name"].encode())) if version == "twin"
                        else only_from(edits[version](), 1))
                changes[version] = {}
                run = session.run(prompt, NEW_WORDS, edits=recorded(edit, changes[version]), edit_new_tokens=False)
                hit = int(np.argmax(run.first_logits)) in wanted and first_word_right(run.text, other["answer"], len(run.new_tokens) == NEW_WORDS)
                row[version] = {"new answer on top": bool(hit), "text": run.text,
                                "size": float(np.sqrt(sum((c.astype(np.float64) ** 2).sum() for c in changes[version].values())))}
            trials.add({"id": side["name"], "to": other["name"], "wrong without an edit": wrong, **row})
            print(f"{side['name']} done")


def summary(gate, rows, texts_read=(), total=20):
    if gate is None:
        print("the templates are not built yet")
        return
    print(f"held out texts point to their own name: {gate['among all']:.0%} among all 20, {gate['over the partner']:.0%} against the partner")
    if texts_read:
        # " the" opens the Taj Mahal, but also nearly everything else
        on_top = np.mean([x and w.strip() != "the" for r in texts_read for x, w in zip(r["goes on with the name"], r["next words"])])
        with_the = np.mean([x for r in texts_read for x in r["goes on with the name"]])
        print(f"Qwen goes on with the name after {on_top:.0%} of the texts ({with_the:.0%} with \"the\" for the Taj Mahal)"
              + ("" if on_top >= 0.5 else ": the texts bring the topic, not clearly the name"))
    if not gate_passes(gate):
        print("RULE: CANNOT BE JUDGED: the templates do not recognise their names")
        return
    if len(rows) < total:
        print(f"{len(rows)} of {total} swaps done; nothing is shown before all are")
        return
    hits = {v: np.array([r[v]["new answer on top"] for r in rows]) for v in VERSIONS}
    print("new answer on top: " + ", ".join(f"{v} {h.sum()} of {len(h)}" for v, h in hits.items()))
    print("middle size of the change: " + ", ".join(f"{v} {np.median([r[v]['size'] for r in rows]):.1f}" for v in VERSIONS))
    better = hits["templates"].astype(float) - hits["first pieces"]
    p = exact_flip_p(better.reshape(-1, 2).sum(1))                 # the two directions of a pair stand next to each other
    good = (hits["templates"].mean() >= 0.3 and hits["twin"].mean() <= 0.05 and p < 0.05
            and hits["templates"].sum() > hits["first pieces"].sum())
    print(f"templates against first pieces: p {p:.4f} by pair (McNemar {mcnemar(hits['templates'], hits['first pieces']):.4f})\nRULE: " + ("PARTLY: templates carry names of several tokens" if good else "FAILED"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("questions", "endings", "check", "read", "build", "swap", "summary"))
    parser.add_argument("--n-ctx", type=int, default=128, help="most tokens the model can hold")
    parser.add_argument("--set", type=int, default=1, choices=(1, 2), help="2: the second set of endings")
    args = parser.parse_args()
    if args.set == 2:
        global NAME
        NAME = SECOND_SET
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    questions = Trials(FIRST_SET + "_questions")
    reading, gate, results = (Trials(NAME + x) for x in ("_texts", "_gate", ""))
    preset = play.MODELS["qwen4"]
    if args.stage in ("questions", "endings", "read", "swap"):
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
    if args.stage == "endings":
        endings = Trials(FIRST_SET + "_endings")
        try_endings(session, endings)
        sys.exit(0 if report_endings(session, endings) else 1)
    if args.stage == "questions":
        ask_questions(session, questions)
        for r in questions.rows:
            print(f"{r['id']:<16}{'right' if not r['wrong'] else 'WRONG'}  {r['text']!r}")
        print("usable pairs:", usable_pairs(questions.rows))
        return
    chosen = usable_pairs(questions.rows)
    if len(chosen) < PLACES + PEOPLE:
        sys.exit(f"only {len(chosen)} usable pairs")
    pairs = [material()[i] for i in chosen]
    if args.stage == "check":
        from asking_pairs import TokenizerOnly
        sys.exit(0 if check(TokenizerOnly(), pairs) else 1)
    if args.stage == "read":
        read(session, reading, pairs)
        return
    if args.stage == "build":
        build([s["name"] for p in pairs for s in p["names"]], gate)
    if args.stage == "swap":
        if not gate.rows or not gate_passes(gate.rows[0]):
            sys.exit("the gate is not passed")
        swaps(session, play.Lens(preset["pack"]), results, pairs)
    summary(gate.rows[0] if gate.rows else None, results.rows, reading.rows)


if __name__ == "__main__":
    main()
