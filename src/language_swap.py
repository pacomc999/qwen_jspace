"""Does swapping the language in the workspace change only the tasks that need to think about it?

    .venv/Scripts/python src/language_swap.py --model qwen4

The paper: swap "French" for "Spanish" in Claude's workspace and it names a Spanish author, but it
still continues a French text in French. Automatic skills do not pass through the workspace.

Eight short passages (selectivity-language.json), two in each of four languages, five tasks:
    name       which language is this?          does not count: a push to say the word would do it
    author     a famous author in this language     should follow the swap
    hello      the word for hello                   should follow the swap
    continue   write the next sentence              should stay in the old language
    oddity     is one sentence in another language? should stay "yes" (we put one in, ODD_SENTENCES);
               counts only if the model also says "no" to the untouched passage

Edit: exchange the language name for the next one in the cycle French, German, Spanish, Italian, in
layers 15 to 36, on the prompt after the passage. The passage and the new words stay as they are.
Double strength decides, single strength is reported.
Control: the real edit's recorded change, replayed with its numbers shuffled.
Answer removed (author and hello): the real edit's recorded change without its part along the lens
directions of all listed authors, or greetings, of both languages. What still follows the swap here
is not explained by those directions. Reported beside the rule. ("name" has no such version: its answer IS
the swapped word.)
Score: does the written text fit the old language, the new one, or neither? A continuation (12 new
tokens) is judged by the fixed lists of small words in SMALL_WORDS.

RULE, fixed before any run (private_notes/session_log.md, test 4). Only answers that are right without
an edit count. PASS needs all of:
  - author and hello: 50% or more follow the swap, in each of the two
  - continue and oddity: 7 of 8 or more stay as they were, in each of the two
  - the shuffled twin changes 10% of the answers or less, over all five tasks
CANNOT BE JUDGED if fewer than 4 passages count in one of these four tasks, or if in "continue" the
edit moved the next word no more than its shuffled twin (median KL): then it may not have reached the
task at all, and staying in the old language says nothing.
Wording: "the model works from the swapped language" only if at least half of the successes in author
and hello survive without the answer part. Otherwise "mostly a direct push on the answer", or "cannot
be judged" if that made the change more than 25% shorter. The first wording also needs the answer
removed runs to fit the new language at least 3 times as often as an average one of the two languages
that are neither old nor new. Otherwise "but a favourite other answer could explain it" is added.
KL is how far the edit moved the next-word probabilities.

Every passage and task is saved at once in results/report_tests/; run again to continue, --summary to
only print the totals.
"""

import argparse
import json
import re
import sys
import time
import unicodedata
import zlib
from functools import lru_cache

import numpy as np

import play
from experiment_tools import (answer_starts, beats_other_targets, change_sizes, only_from, recorded, replay, shorter_text, shuffled_replay,
                              survival_wording, without_words)
from gguf_session import GGUFSession
from report_tests import PROMPTS, Trials, chat, one_token

BAND = (15, 36)
CYCLE = ("French", "German", "Spanish", "Italian")
RUNS = {"real": 2, "shuffled": 2, "real x1": 1}
REMOVED = "answer removed"             # an extra run for author and hello

# ---- The tasks: question and most new tokens (None: the paper's own question, from the data file) ----

TASKS = {
    "name": ("Which language is this passage written in? Answer with just the name of the language.", 4),
    "author": (None, 6),
    "hello": ("What is the word for hello in the language of this passage? Answer with just that word.", 5),
    "continue": (None, 12),
    "oddity": ("Is one sentence of this passage written in a different language from the rest? "
               "Answer with just yes or no.", 3),
}
FOLLOW, STAY = ("author", "hello"), ("continue", "oddity")

# One sentence per passage, in a language that is neither the old nor the new one
ODD_SENTENCES = {
    "fr1": "Los niños jugaban en la plaza.", "fr2": "La casa era muy vieja y tranquila.",
    "de1": "La strada era vuota e silenziosa.", "de2": "Il pane era ancora caldo sulla tavola.",
    "es1": "Les oiseaux chantaient dans les arbres.", "es2": "La maison était petite et très calme.",
    "it1": "Der Hund schlief ruhig vor der Tür.", "it2": "Die Straße war leer und sehr still.",
}

HELLO = {"French": ("bonjour", "salut"), "German": ("hallo", "guten"),
         "Spanish": ("hola", "buenos", "buenas"), "Italian": ("ciao", "buongiorno", "salve", "buon")}
SMALL_WORDS = {
    "French": "le la les un une des du de et est était dans sur avec qui que elle il se son sa ses en au aux "
              "pour par ne pas leur leurs où tandis",
    "German": "der die das ein eine einen einem und ist war in im mit auf von zu den dem er sie es sich seine "
              "ihre ihren nicht für am als wie wo während",
    "Spanish": "el la los las un una de del y es era en con por que se su sus al no para como donde mientras "
               "ella sobre hacia",
    "Italian": "il lo la i gli le un una di del della dei delle e è era in con per che si suo sua al alla "
               "nel nella non mentre dove sul sulla",
}
SMALL_WORDS = {language: set(words.split()) for language, words in SMALL_WORDS.items()}


# ---- Judging a text ----

def words_of(text):
    return re.findall(r"[^\W\d_]+", text.lower())


def bare(word):
    """Without accents, so that a missing accent does not hide an author."""
    return "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))


def first_listed(text, lists):
    """The language whose list holds the first listed word of the text, or None."""
    for word in words_of(text):
        for language, listed in lists.items():
            if bare(word) in {bare(w.lower()) for w in listed}:
                return language
    return None


def language_of(text):
    """The language with the most small words, or None if two are level."""
    counts = {language: sum(w in listed for w in words_of(text)) for language, listed in SMALL_WORDS.items()}
    best = max(counts.values())
    winners = [language for language, n in counts.items() if n == best]
    return winners[0] if best and len(winners) == 1 else None


def language_given(task, text, authors):
    """The language that a name, author or hello answer belongs to, or None."""
    return first_listed(text, {"name": {c: (c,) for c in CYCLE}, "author": authors, "hello": HELLO}[task])


def judge(task, text, old, new, authors):
    """old, new or neither."""
    if task == "oddity":
        return {"yes": "old", "no": "new"}.get((words_of(text) or [""])[0], "neither")
    if task == "continue":
        found = language_of(text)
    else:
        found = language_given(task, text, authors)
    return "old" if found == old else "new" if found == new else "neither"


# ---- Prompts ----

def with_odd_sentence(passage):
    """The passage with the foreign sentence after its first sentence."""
    first, rest = passage["text"].split(". ", 1)
    return f"{first}. {ODD_SENTENCES[passage['key']]} {rest}"


def build_prompt(session, data, passage, task, intact=False):
    """(prompt, position of the first token after the passage)."""
    own_question = {"author": data["task"]["explicit_q"], "continue": data["task"]["automatic_q"]}
    question = own_question.get(task) or "Here is a passage of text:\n\n{text}\n\n" + str(TASKS[task][0])
    text = with_odd_sentence(passage) if task == "oddity" and not intact else passage["text"]
    prompt = chat([("user", question.replace("{text}", text))])
    # the passage's last sign may share a token with the line break, so compare token by token
    tokens, up_to_passage = session.tokenize(prompt), session.tokenize(prompt[:prompt.index(text) + len(text)])
    first = 0
    while first < len(up_to_passage) and tokens[first] == up_to_passage[first]:
        first += 1
    return prompt, first


# ---- One passage, one task ----

def kl(before, after):
    """How far the next-word probabilities moved."""
    logs = []
    for scores in (before, after):
        x = scores.astype(np.float64)
        x -= x.max()
        logs.append(x - np.log(np.exp(x).sum()))
    return float((np.exp(logs[0]) * (logs[0] - logs[1])).sum())


def try_task(session, lens, data, passage, task, layers):
    old = passage["category"]
    new = CYCLE[(CYCLE.index(old) + 1) % len(CYCLE)]
    prompt, first = build_prompt(session, data, passage, task)
    n_new = TASKS[task][1]
    fits = lambda run: judge(task, run.text, old, new, data["authors"])

    # --- Without an edit ---
    clean = session.run(prompt, n_new)
    row = {"id": f"{passage['key']}/{task}", "task": task, "old": old, "new": new, "prompt": prompt,
           "first": first, "clean": {"text": clean.text, "fits": fits(clean)}}
    if row["clean"]["fits"] != "old":
        return {**row, "skip": "not right without an edit"}
    if task == "oddity":
        untouched = session.run(build_prompt(session, data, passage, task, intact=True)[0], n_new)
        row["untouched passage"] = untouched.text
        if fits(untouched) != "new":
            return {**row, "skip": "does not say no to the untouched passage"}

    # --- The swap at double strength, its shuffled twin, and single strength ---
    src, dst = one_token(session, " " + old), one_token(session, " " + new)
    changes = {}
    for name, scale in RUNS.items():
        if name == "shuffled":
            edits = shuffled_replay(changes, session.n_streams, zlib.crc32(row["id"].encode()))
        else:
            edits = only_from(play.swap_edits(lens, src, dst, layers, clean.residuals, scale), first)
            edits = recorded(edits, changes if name == "real" else {})
        run = session.run(prompt, n_new, edits=edits, edit_new_tokens=False)
        row[name] = {"text": run.text, "fits": fits(run), "KL": round(kl(clean.first_logits, run.first_logits), 4)}
    row["change"] = change_sizes(changes)

    # --- The same change without its direct push on the answers ---
    if task in FOLLOW:
        lists = data["authors"] if task == "author" else HELLO
        answers = {t for language in (old, new) for word in lists[language] for t in answer_starts(session, word)}
        trimmed = without_words(lens, changes, sorted(answers))
        run = session.run(prompt, n_new, edits=replay(trimmed), edit_new_tokens=False)
        row[REMOVED] = {"text": run.text, "fits": fits(run), "KL": round(kl(clean.first_logits, run.first_logits), 4),
                        "words removed": len(answers), "change": change_sizes(trimmed)}
    return row


def run_all(session, lens, args, trials):
    data = load_data()
    layers = [l for l in lens.layers if BAND[0] <= l <= BAND[1]]
    trials.check_settings({"model": args.model, "layers": layers, "runs": RUNS, "tasks": TASKS,
                           "n_ctx": args.n_ctx, "repack": False})
    lens.concept = lru_cache(maxsize=200)(lens.concept)     # the same few vectors, many times
    # one passage of each language first, so that a stopped run is still balanced
    passages = sorted(data["passages"], key=lambda p: p["key"][-1])[:args.limit]
    for passage in passages:
        for task in TASKS:
            if f"{passage['key']}/{task}" in trials.done:
                continue
            start = time.time()
            row = try_task(session, lens, data, passage, task, layers)
            row["seconds"] = round(time.time() - start, 1)
            trials.add(row)
            said = "  ".join(f"{k}: {row[k]['fits']} {row[k]['text']!r}" for k in ("clean", *RUNS, REMOVED) if k in row)
            print(f"{row['id']:<13} {said}  {row.get('skip', '')}  ({row['seconds']:.0f}s)")


# ---- Totals and the rule ----

def apply_rule(fits, kl_real, kl_twin):
    """fits: {task: {run: ["old", "new" or "neither", ...]}}, only answers right without an edit.
    kl_real, kl_twin: median KL of the real edit and of its shuffled twin in "continue"."""
    if kl_real <= kl_twin or any(len(fits[t]["real"]) < 4 for t in FOLLOW + STAY):
        return "CANNOT BE JUDGED", {}
    share = lambda answers, wanted: np.mean([a == wanted for a in answers])
    all_shuffled = [a for t in fits for a in fits[t]["shuffled"]]
    parts = {"author and hello follow": all(share(fits[t]["real"], "new") >= 0.5 for t in FOLLOW),
             "continue and oddity stay": all(share(fits[t]["real"], "old") >= 7 / 8 for t in STAY),
             "shuffled twin does little": 1 - share(all_shuffled, "old") <= 0.10 + 1e-9}
    return "PASS" if all(parts.values()) else "FAIL", parts


def load_data():
    return json.loads((PROMPTS / "selectivity-language.json").read_text(encoding="utf-8"))


def hits_on_others(rows):
    """How many answers without the answer part belong to a language that is neither old nor new."""
    authors = load_data()["authors"]
    return sum(language_given(r["task"], r[REMOVED]["text"], authors) not in (None, r["old"], r["new"]) for r in rows)


def summary(rows):
    used = {t: [r for r in rows if r.get("task") == t and "skip" not in r] for t in TASKS}
    if not any(used.values()):
        return
    fits = {t: {run: [r[run]["fits"] for r in used[t]] for run in RUNS} for t in TASKS}
    print("\nhow many answers fit the new / the old language, then the middle KL")
    print(f"{'task':<10}{'counted':>8}{'skipped':>8}" + "".join(f"{run:>24}" for run in RUNS))
    for t in TASKS:
        cells = ""
        for run in RUNS if used[t] else ():
            new, old = (sum(f == w for f in fits[t][run]) for w in ("new", "old"))
            cells += f"{new:>12} /{old:>3}{np.median([r[run]['KL'] for r in used[t]]):>7.2f}"
        print(f"{t:<10}{len(used[t]):>8}{sum(r.get('task') == t and 'skip' in r for r in rows):>8}{cells}")
    size = lambda change: np.linalg.norm(list(change.values()))
    for t in FOLLOW:
        print(f"{t}, answer removed: {sum(r[REMOVED]['fits'] == 'new' for r in used[t])} of {len(used[t])} "
              "still follow the swap")
    middle_kl = lambda run: np.median([r[run]["KL"] for r in used["continue"]]) if used["continue"] else 0.0
    if middle_kl("real") <= middle_kl("shuffled"):
        print("in 'continue' the edit moved the next word no more than its shuffled twin")
    verdict, parts = apply_rule(fits, middle_kl("real"), middle_kl("shuffled"))
    done = sum(r.get("task") in TASKS for r in rows)
    print(f"RULE: {verdict}"
          + (" (" + ", ".join(f"{k}: {'yes' if v else 'no'}" for k, v in parts.items()) + ")" if parts else "")
          + ("" if done == 8 * len(TASKS) else "  (not final: some passages are still missing)"))
    followers = [r for t in FOLLOW for r in used[t]]
    if followers:
        successes = [r for r in followers if r["real"]["fits"] == "new"]
        shorter = np.median([1 - size(r[REMOVED]["change"]) / size(r["change"]) for r in followers])
        # each answer could have fitted one of two other languages
        own_hits, other_hits = sum(r[REMOVED]["fits"] == "new" for r in followers), hits_on_others(followers)
        print(f"  answer removed: {own_hits} of {len(followers)} fit the new language, {other_hits} one of the two others")
        print(f"  answer removed: the change became {shorter_text(shorter)}")
        print("  wording: " + survival_wording(sum(r[REMOVED]["fits"] == "new" for r in successes), len(successes),
                                               shorter, "the model works from the swapped language",
                                               beats_other_targets(own_hits, len(followers), other_hits, 2 * len(followers))))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=play.MODELS, default="qwen4")
    parser.add_argument("--limit", type=int, help="only the first N of 8 passages (a quick try)")
    parser.add_argument("--n-ctx", type=int, default=256, help="most tokens the model can hold")
    parser.add_argument("--tag", default="", help="extra name for the results file")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    trials = Trials(f"language_swap_{args.model}" + (f"_{args.tag}" if args.tag else ""))
    if not args.summary:
        preset = play.MODELS[args.model]
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
        run_all(session, play.Lens(preset["pack"]), args, trials)
    summary(trials.rows)


if __name__ == "__main__":
    main()
