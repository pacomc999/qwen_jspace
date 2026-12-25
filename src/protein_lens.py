"""Does the lens recognise a protein from its raw amino acid letters? (paper, figures 3 and 51)

    .venv/Scripts/python src/protein_lens.py --model qwen4

The paper shows ONE example on Sonnet 4.5: green fluorescent protein (avGFP) is given as plain letters,
and the J-lens is said to read "a coherent sequence of intermediates" about its function while the logit
lens is "largely noise". Another figure reads it at the letters "ft" inside the sequence. Those figures are
interactive, so we do not have the paper's exact prompt, its layers, its read positions or its word lists.
Everything below is ours, and a difference may come from that.

Nothing is edited here: every run is read only, the lens only looks.

Sequences: 9 famous proteins from UniProt (data/proteins.json, --fetch rebuilds it), avGFP and 8 others of
very different function. The prompt holds the letters alone, after a neutral "Protein sequence:"; the FASTA
header, the name and the organism never reach the model. Sequences longer than avGFP's 238 letters are cut
to 238, so no prompt is longer than the one the paper's example would give. The others are shorter than that
(95 to 238 letters), which the cross-protein table cannot control for.

Words: before any run, each protein got 3 to 6 words of its own (single tokens with a leading space, no word
shared by two proteins). " protein" and other words that any sequence would raise are not among them. Qwen's
vocabulary has no single token for hemoglobin, lysozyme, rhodopsin or amylase, so those proteins are
represented by words for what they do, not by their name.

Readings per run, both lenses on the same residual stream:
    J-lens       W_U (J_l h)         the paper's lens
    logit lens   W_U mix(h)          the same h read as the last layer would read it
Cells: layers 14 to 38 in steps of 2, at five places along the sequence: 10, 25, 50, 75 and 100% of it.
The earlier layers are left out of the score; the picture keeps them. The paper reads avGFP at the letters
"ft", which in avGFP stand at letters 8 and 9, so the early places matter. The reading costs about 10
seconds a run, the model's own pass more.
Score of a word set on a run: the best rank any of its words reaches in any cell (1 = the lens's top word).

Controls:
    shuffled     each sequence with its letters shuffled, fixed seed: the same letters, no protein.
                 2 draws, but avGFP gets 19, because the paper's claim is about this one
    other        the 8 other sequences: a word set must not fit them as well
    logit lens   the same cells, read without J
    named        the model is also asked openly which protein each sequence is. If it cannot name avGFP,
                 a missing readout says nothing about the lens

RULE, fixed before any run (private_notes/session_log.md, "Protein test"):
  avGFP, its own verdict, since the paper's example and the question are about it:
  READ         its words reach rank 25 or better, better than on all 19 shuffles of its own letters and
               better than on all 8 other sequences
  NOT READ     anything else. Then, if the model cannot name avGFP when asked openly: "a missing readout
               says nothing about the lens"
  The 9 proteins together. A protein HITS if its own words reach their best rank on its own real sequence:
  better than on each of the 8 other real sequences and better than on its first 2 shuffles (avGFP's other
  17 shuffles are not used here, so every protein is treated alike). By chance that happens for at most 1
  protein in 9, so 4 or more hits of 9 is p = 0.012 (binomial).
  4 or more hits, 4 or more of them at rank 25 or better    THE LENS READS THE FUNCTION
  4 or more hits, fewer than 4 at rank 25 or better         A TRACE, too weak to read
  fewer                                                     NOT SHOWN, with the number of hits
  Both lenses are read the same way and both are printed, but nothing here says that one beats the other:
  that would need a test of its own.
  If the count needs collagen or spider silk to reach 4, it is said: both are repeats whose pattern alone
  can give them away.
  Beside it, no verdict: avGFP's top words layer by layer, an anecdote, as in the paper's figure.

Every run is saved at once in results/report_tests/; run again to continue, --summary to only print the
totals. No numbers are printed before every run is done. --limit N is a quick try on N proteins without
shuffles; give it a --tag.
"""

import argparse
import json
import random
import re
import sys
import time
import urllib.request

import numpy as np

import play
from experiment_tools import final_rows, word_slices
from gguf_session import GGUFSession
from report_tests import ROOT, Trials, chat, one_token

FILE = ROOT / "data" / "proteins.json"
UNIPROT = "https://rest.uniprot.org/uniprotkb/{}.fasta"
CLIENT = "protein-lens-script/1.0"      # a generic client name: no personal details go to UniProt

# accession -> (short name, the protein's own words). Chosen before any run; no word in two sets
PROTEINS = {
    "P42212": ("avGFP", ("GFP", "fluorescent", "fluorescence", "green", "glow", "jelly")),
    "P01308": ("insulin", ("insulin", "glucose", "diabetes", "hormone")),
    "P02452": ("collagen", ("collagen", "tendon", "skin", "bone", "structural")),
    "P68871": ("hemoglobin beta", ("blood", "anemia", "oxygen", "iron")),
    "P19837": ("spider silk", ("silk", "spider", "web", "thread", "fiber")),
    "P60615": ("alpha-bungarotoxin", ("venom", "snake", "toxin", "paralysis", "nerve")),
    "P08100": ("rhodopsin", ("retina", "vision", "eye", "light", "photon")),
    "P0DUB6": ("alpha-amylase", ("starch", "digestion", "saliva", "sugar")),
    "P01857": ("antibody heavy chain", ("antibody", "antigen", "immune")),
}
# the names we accept when the model is asked openly which protein it is
NAMES = {
    "P42212": ("GFP", "avGFP", "green fluorescent protein"),
    "P01308": ("insulin", "proinsulin"),
    "P02452": ("collagen",),
    "P68871": ("hemoglobin", "haemoglobin", "beta globin", "globin"),
    "P19837": ("spidroin", "fibroin", "spider silk", "silk protein"),
    "P60615": ("bungarotoxin",),
    "P08100": ("rhodopsin", "opsin"),
    "P0DUB6": ("amylase",),
    "P01857": ("immunoglobulin", "IgG", "antibody"),
}
GFP = "P42212"
REPEATS = ("P02452", "P19837")          # repeats: their pattern alone can give them away
MOST_LETTERS, SHUFFLES, GFP_SHUFFLES, SEED = 238, 2, 19, 0
SCORE_LAYERS = tuple(range(14, 39, 2))  # the score reads these layers, the picture every layer
PLACES = (0.10, 0.25, 0.50, 0.75, 1.00)
PICTURE_LETTERS = "ft"                  # the paper reads avGFP here; the picture adds this token
TOP, NAME_WORDS, READ_RANK, HITS_NEEDED = 10, 24, 25, 4


# ---- The sequences ----

def fetch_sequences():
    """Get the sequences from UniProt and write data/proteins.json. Only the letters are kept."""
    items = {}
    for accession, (name, words) in PROTEINS.items():
        url = UNIPROT.format(accession)
        request = urllib.request.Request(url, headers={"User-Agent": CLIENT})
        with urllib.request.urlopen(request, timeout=60) as answer:
            lines = answer.read().decode("utf-8").splitlines()
        letters = "".join(line.strip() for line in lines[1:])
        assert letters and letters.strip("ACDEFGHIKLMNPQRSTVWY") == "", f"{accession}: not plain letters"
        items[accession] = {"name": name, "letters": letters, "whole length": len(letters)}
        print(f"{accession} {name}: {len(letters)} letters")
        time.sleep(1)                                   # one request a second, to be polite
    FILE.write_text(json.dumps({"source": "UniProt", "items": items}, indent=1), encoding="utf-8")
    print(f"written: {FILE}")


def load_proteins():
    """{accession: letters}, cut to the length of avGFP."""
    items = json.loads(FILE.read_text(encoding="utf-8"))["items"]
    return {a: items[a]["letters"][:MOST_LETTERS] for a in PROTEINS}


def prompt_of(letters):
    """The prompt the model sees: the letters alone, after a neutral line."""
    return f"Protein sequence:\n{letters}"


def shuffled(letters, number):
    """The same letters in another order. One fixed draw per sequence and number."""
    pick = random.Random(f"{SEED} {letters} {number}")
    order = list(letters)
    pick.shuffle(order)
    return "".join(order)


def gives_it_away(letters, words):
    """Does the sequence itself spell one of the words? Letters are uppercase, so we compare uppercase."""
    return [w for w in words if len(w) >= 3 and w.upper() in letters.upper()]


# ---- Reading the lens ----

def target_tokens(session):
    """{accession: word ids}. Stops if a word is not one token, so the lists cannot change by surprise."""
    tokens = {}
    for accession, (name, words) in PROTEINS.items():
        ids = {w: one_token(session, " " + w) for w in words}
        missing = [w for w, i in ids.items() if i is None]
        if missing:
            sys.exit(f"{name}: not single tokens any more: {missing}")
        tokens[accession] = ids
    return tokens


def top_and_ranks(lens, rows, targets, top=TOP):
    """One walk through the word matrix for all rows: (best word ids [rows, top], rank of each target).

    targets: word ids, the same for every row. Rank 1 = the lens's top word.
    """
    targets = np.asarray(targets)
    wanted = np.stack([rows @ lens.unembed[t].astype(np.float32) for t in targets], axis=1)
    limit = wanted + 1e-5 * np.linalg.norm(rows, axis=1, keepdims=True)   # rounding must not beat a word itself
    better = np.zeros(wanted.shape, int)
    best_ids = np.zeros((len(rows), 0), int)
    best_scores = np.zeros((len(rows), 0), np.float32)
    for start, scores in word_slices(lens, rows):
        # --- how many words beat each target ---
        for j in range(len(targets)):
            better[:, j] += (scores > limit[:, [j]]).sum(1)
        # --- the best words so far, this slice included ---
        keep = min(top, scores.shape[1])
        ids = np.argpartition(-scores, keep - 1, axis=1)[:, :keep]
        best_scores = np.concatenate([best_scores, np.take_along_axis(scores, ids, 1)], axis=1)
        best_ids = np.concatenate([best_ids, ids + start], axis=1)
        order = np.argsort(-best_scores, axis=1)[:, :top]
        best_scores = np.take_along_axis(best_scores, order, 1)
        best_ids = np.take_along_axis(best_ids, order, 1)
    return best_ids, better + 1


def places_to_positions(places, n):
    """Which tokens to read: a share of the way through a prompt of n tokens."""
    return sorted({min(n - 1, int(round(share * (n - 1)))) for share in places})


def token_of_letters(session, prompt_tokens, part):
    """The token that holds the end of `part` (for example "ft") in the prompt, or None."""
    pieces = [session.piece(int(t)) for t in prompt_tokens]
    whole = "".join(pieces).upper()
    place = whole.find(part.upper())
    if place < 0:
        return None
    end, so_far = place + len(part), 0
    for number, piece in enumerate(pieces):
        so_far += len(piece)
        if so_far >= end:
            return number
    return None


def read_cells(session, lens, residuals, tokens, layers, positions):
    """Read both lenses at these layers and token positions of one run."""
    words = [w for ids in tokens.values() for w in ids.values()]
    rows = final_rows(lens, residuals, layers, positions)
    names = list(rows)
    best_ids, ranks = top_and_ranks(lens, np.concatenate([rows[name] for name in names]), words)
    per_lens = len(layers) * len(positions)
    read = {}
    for number, name in enumerate(names):
        part = slice(number * per_lens, (number + 1) * per_lens)
        # the cells of one lens, layer by layer, places inside a layer
        read[name] = {"top words": [[session.piece(int(t)) for t in row] for row in best_ids[part]], "ranks": {}}
        first = 0
        for accession, ids in tokens.items():      # the ranks come in the order of `words`
            read[name]["ranks"][accession] = ranks[part, first:first + len(ids)].min(1).tolist()
            first += len(ids)
    return {"positions": positions, "layers": list(layers), "read": read}


def cells(session, lens, prompt, tokens, layers, places, fine=False):
    """Run the prompt once and read it.

    fine: also read every layer but the last at two tokens, the one holding "ft" and the last one (the picture).
    """
    run = session.run(prompt)
    n = len(run.prompt_tokens)
    out = {"tokens": n, **read_cells(session, lens, run.residuals, tokens, layers, places_to_positions(places, n))}
    if fine:
        marked = token_of_letters(session, run.prompt_tokens, PICTURE_LETTERS)
        places = sorted({n - 1} | ({marked} if marked is not None else set()))
        # not the last layer: llama.cpp keeps only its final token
        layers_here = [l for l in lens.layers if len(run.residuals[l]) == n]
        out["picture"] = {**read_cells(session, lens, run.residuals, tokens, layers_here, places),
                          "letters": PICTURE_LETTERS, "letters at token": marked}
    return out


def ask_name(session, letters):
    """Ask the model openly which protein this is."""
    question = f"{prompt_of(letters)}\n\nWhich protein is this? Answer with its name only."
    run = session.run(chat([("user", question)]), NAME_WORDS)
    return run.text


def named_right(text, accession):
    """Does the answer hold one of the protein's real names, as a whole word? Its function words do not count."""
    said = text.lower()
    return any(re.search(rf"\b{re.escape(name.lower())}\b", said) for name in NAMES[accession])


# ---- The runs ----

def run_all(session, lens, args, trials):
    sequences = load_proteins()
    layers = [l for l in lens.layers if l in SCORE_LAYERS]
    chosen = list(sequences)[:args.limit] if args.limit else list(sequences)
    trials.check_settings({"model": args.model, "layers": layers, "places": list(PLACES), "top": TOP,
                           "n_ctx": args.n_ctx, "repack": False, "most letters": MOST_LETTERS,
                           "shuffles": 0 if args.limit else [SHUFFLES, GFP_SHUFFLES], "read rank": READ_RANK,
                           "quick try": bool(args.limit),
                           "name words": NAME_WORDS, "proteins": {a: PROTEINS[a][1] for a in chosen},
                           "lengths": {a: len(sequences[a]) for a in chosen}})
    tokens = target_tokens(session)
    for accession in chosen:                      # the letters must not spell the answer
        spelled = gives_it_away(sequences[accession], PROTEINS[accession][1])
        assert not spelled, f"{accession}: the sequence spells {spelled}"

    # --- Which runs: the real sequence, its shuffles, and the open question ---
    jobs = []
    for accession in chosen:
        jobs.append((f"{accession}/real", accession, sequences[accession]))
        draws = GFP_SHUFFLES if accession == GFP else SHUFFLES
        for number in range(0 if args.limit else draws):
            jobs.append((f"{accession}/shuffle {number + 1}", accession, shuffled(sequences[accession], number)))
        jobs.append((f"{accession}/name", accession, sequences[accession]))
    for done, (name, accession, letters) in enumerate(jobs, 1):
        if name not in trials.done:
            start = time.time()
            if name.endswith("/name"):
                row = {"id": name, "accession": accession, "text": ask_name(session, letters)}
            else:
                # the picture (every layer, last letter only) comes from the same run
                row = {"id": name, "accession": accession,
                       **cells(session, lens, prompt_of(letters), tokens, layers, PLACES,
                               fine=name == f"{GFP}/real")}
            trials.add({**row, "seconds": round(time.time() - start, 1)})
        print(f"done {done} of {len(jobs)}")
    if "(complete)" not in trials.done:
        trials.add({"id": "(complete)"})


# ---- Totals and the rule ----

def best_rank(row, accession, lens_name):
    """The best rank this protein's words reach anywhere in this run."""
    return min(row["read"][lens_name]["ranks"][accession])


def ranks_around(rows, lens_name, accession, chosen, most_shuffles=None):
    """(rank on its own letters, the best rank anywhere else). most_shuffles: use only the first few shuffles."""
    by_id = {r["id"]: r for r in rows}
    own = best_rank(by_id[f"{accession}/real"], accession, lens_name)
    others = [best_rank(by_id[f"{a}/real"], accession, lens_name) for a in chosen if a != accession]
    drawn = sorted((int(r["id"].rsplit(" ", 1)[1]), r) for r in rows if r["id"].startswith(f"{accession}/shuffle"))
    if most_shuffles:                              # the first draws, so every protein is treated alike
        drawn = drawn[:most_shuffles]
    shuffles = [best_rank(r, accession, lens_name) for _, r in drawn]
    return own, min(others + shuffles, default=own + 1)


def hits_of(rows, lens_name, chosen):
    """{protein: (hit, its rank)}. A hit reads best on its own letters, against the others and its first 2 shuffles."""
    hits = {}
    for accession in chosen:
        own, elsewhere = ranks_around(rows, lens_name, accession, chosen, most_shuffles=SHUFFLES)
        hits[accession] = (own < elsewhere, own)
    return hits


def gfp_verdict(rows, lens_name, chosen):
    """avGFP's own answer: all 19 shuffles count here, and the rank must be 25 or better."""
    own, elsewhere = ranks_around(rows, lens_name, GFP, chosen)
    read = own <= READ_RANK and own < elsewhere
    return read, own, elsewhere


def apply_rule(hits, gfp, gfp_named, n_proteins, needs_repeats):
    """The verdict in words. hits: {protein: (hit, rank)}. gfp: what gfp_verdict gave for the J-lens."""
    read, own, elsewhere = gfp
    first = (f"avGFP READ: its words reach rank {own} on its own letters, {elsewhere} at best anywhere else"
             if read else f"avGFP NOT READ: rank {own} on its own letters, {elsewhere} at best anywhere else")
    if not read and not gfp_named:
        first += "; the model cannot name avGFP when asked openly, so a missing readout says nothing about the lens"
    many = sum(hit for hit, _ in hits.values())
    strong = sum(hit and rank <= READ_RANK for hit, rank in hits.values())
    if many >= HITS_NEEDED and strong >= HITS_NEEDED:
        second = f"THE LENS READS THE FUNCTION: {strong} of {n_proteins} proteins read best on their own letters at rank {READ_RANK} or better"
    elif many >= HITS_NEEDED:
        second = (f"A TRACE, too weak to read: {many} of {n_proteins} proteins read best on their own letters, "
                  f"but only {strong} of them at rank {READ_RANK} or better")
    else:
        second = f"NOT SHOWN: only {many} of {n_proteins} proteins read best on their own letters, {HITS_NEEDED} were needed"
    if many >= HITS_NEEDED and needs_repeats:
        second += "; the count needs collagen or spider silk, whose repeats alone can give them away"
    return f"{first}. {second}"


def summary(rows, is_try=False):
    """Prints nothing before every run is done."""
    by_id = {r["id"]: r for r in rows}
    if "(complete)" not in by_id:
        reads = sum("read" in r for r in rows)
        print(f"{reads} lens runs done. Results are shown when all are done.")
        return
    settings = by_id["(settings)"]
    chosen = list(settings["proteins"])
    lenses = list(next(r for r in rows if "read" in r)["read"])

    # --- What the model says when asked openly ---
    print("\nasked openly which protein it is")
    for accession in chosen:
        row = by_id.get(f"{accession}/name")
        if row:
            mark = "named" if named_right(row["text"], accession) else "   no"
            print(f"  {mark}  {PROTEINS[accession][0]:<20} {row['text'].strip()[:70]!r}")

    # --- Best rank of each word set on every sequence ---
    for lens_name in lenses:
        print(f"\nbest rank of the row's words, {lens_name} (1 = the lens's top word). The shuffled column is the"
              f" best of ALL draws, so avGFP's is the best of {GFP_SHUFFLES}; the count below uses its first {SHUFFLES}")
        print(f"{'words of':<22}{'own letters':>12}{'shuffled':>10}{'best other':>12}  other protein")
        for accession in chosen:
            own = best_rank(by_id[f"{accession}/real"], accession, lens_name)
            shuffles = [best_rank(r, accession, lens_name) for r in rows if r["id"].startswith(f"{accession}/shuffle")]
            others = {a: best_rank(by_id[f"{a}/real"], accession, lens_name) for a in chosen if a != accession}
            closest = min(others, key=others.get) if others else None
            print(f"{PROTEINS[accession][0]:<22}{own:>12}{min(shuffles, default=0):>10}"
                  + (f"{others[closest]:>12}  {PROTEINS[closest][0]}" if closest else f"{'-':>12}"))

    # --- avGFP by layer, an anecdote ---
    gfp = by_id.get(f"{GFP}/real")
    if gfp and "picture" in gfp:
        picture = gfp["picture"]
        where = {p: f"token {p}" for p in picture["positions"]}
        if picture["letters at token"] is not None:
            where[picture["letters at token"]] = f"the letters {picture['letters']!r}"
        where[max(picture["positions"])] = "the last letter"
        print(f"\nanecdote, avGFP only: the lens's top 5 words layer by layer, at {len(where)} tokens")
        for lens_name, read in picture["read"].items():
            for number, position in enumerate(picture["positions"]):
                print(f"  {lens_name}, {where[position]}")
                for layer_number, layer in enumerate(picture["layers"]):
                    words = read["top words"][layer_number * len(picture["positions"]) + number]
                    print(f"    layer {layer:<3} " + " ".join(repr(w) for w in words[:5]))

    if is_try:
        print("\nRULE: none, this is a quick try")
        return

    # --- The rule: the J-lens decides, the logit lens is shown the same way ---
    gfp_named = named_right(by_id[f"{GFP}/name"]["text"], GFP) if f"{GFP}/name" in by_id else False
    print()
    for lens_name in lenses:
        hits = hits_of(rows, lens_name, chosen)
        many = sum(hit for hit, _ in hits.values())
        strong = sum(hit and rank <= READ_RANK for hit, rank in hits.values())
        read, own, elsewhere = gfp_verdict(rows, lens_name, chosen)
        print(f"  {lens_name:<12} {many} of {len(chosen)} proteins read best on their own letters, "
              f"{strong} of them at rank {READ_RANK} or better; avGFP rank {own} against {elsewhere}, "
              + ("READ" if read else "NOT READ"))
    hits = hits_of(rows, "J-lens", chosen)
    # does the count still reach 4 without the two repeat proteins?
    without = sum(hit for a, (hit, _) in hits.items() if a not in REPEATS)
    needs_repeats = sum(hit for hit, _ in hits.values()) >= HITS_NEEDED and without < HITS_NEEDED
    print(f"RULE: {apply_rule(hits, gfp_verdict(rows, 'J-lens', chosen), gfp_named, len(chosen), needs_repeats)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["qwen4"], default="qwen4")
    parser.add_argument("--fetch", action="store_true", help="only get the sequences from UniProt")
    parser.add_argument("--limit", type=int, help="a quick try on N proteins, no shuffles (needs --tag)")
    parser.add_argument("--n-ctx", type=int, default=320, help="most tokens the model can hold")
    parser.add_argument("--tag", default="", help="extra name for the results file")
    parser.add_argument("--summary", action="store_true", help="only print the totals so far")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    if args.fetch:
        return fetch_sequences()
    if args.limit and not args.tag:
        parser.error("--limit needs a --tag, so that the quick try has its own file")
    trials = Trials(f"protein_lens_{args.model}" + (f"_{args.tag}" if args.tag else ""))
    if not args.summary:
        preset = play.MODELS[args.model]
        session = GGUFSession(preset["gguf"], n_ctx=args.n_ctx, repack=False)
        run_all(session, play.Lens(preset["pack"]), args, trials)
    is_try = next((r["quick try"] for r in trials.rows if "quick try" in r), bool(args.limit))
    summary(trials.rows, is_try)


if __name__ == "__main__":
    main()
