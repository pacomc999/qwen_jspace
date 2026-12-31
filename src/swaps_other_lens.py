"""Do two-step swaps work better with another Qwen 4 lens than with ours (report 6.8)?

Repeats questions of two_step_swaps.py with a second lens: same words, same layers (15 to 36), same double
strength. Only the lens differs, so every question is compared with its own row from the run with our lens.

    pack      build a lens pack from the other lens file (needs PyTorch), e.g. KonoeIntelligence/jlens
    run       --part 1 or 2: every 6th question that counts, starting at the 1st or the 4th
    summary   the paired comparison

Rules, each fixed before its run:
part 1  the lens MATTERS if the mean push (whole or without the answer part) differs by more than 20%
part 2  CONFIRMED if the other lens gives more new answers on these fresh questions too, paired p < 0.05
"""

import argparse
import shutil
import sys
import time

import numpy as np

import play
from report_tests import Trials

OUR_PACK = play.MODELS["qwen4"]["pack"]
FIRST_QUESTION = {1: 0, 2: 3}
FILES = {1: "two_step_swaps_qwen4_konoe", 2: "two_step_swaps_qwen4_konoe_second"}


def build_pack(lens_file, folder):
    """Our pack with only the big matrices replaced (the word table and the mixer belong to the model)."""
    import torch    # only here: PyTorch and llama.cpp clash in one process

    jacobians = torch.load(lens_file, map_location="cpu", weights_only=True, mmap=True)["J"]
    folder.mkdir(parents=True, exist_ok=True)
    for file in OUR_PACK.glob("*.npy"):
        if file.stem != "jacobians":
            shutil.copy(file, folder / file.name)
    ours = np.load(OUR_PACK / "jacobians.npy", mmap_mode="r")
    new = np.lib.format.open_memmap(folder / "jacobians.npy", "w+", dtype=ours.dtype, shape=ours.shape)
    for row, layer in enumerate(np.load(OUR_PACK / "layers.npy")):
        new[row] = jacobians[int(layer)].numpy()
    new.flush()


def run(folder, part):
    """The chosen questions with the other lens. Every question is saved at once; run again to continue."""
    import two_step_swaps
    from gguf_session import GGUFSession
    from list_capacity import word_pools

    normal = {r["id"]: r for r in Trials("two_step_normal_qwen4").rows}
    items = {i["name"]: i for i in two_step_swaps.load_items()}
    names = normal["(counted)"]["names"][FIRST_QUESTION[part]::6]
    trials = Trials(FILES[part])
    trials.check_settings({"lens": "Konoe en 668", "band": two_step_swaps.BAND, "scale": two_step_swaps.SCALE,
                           "questions": names})
    lens = play.Lens(folder)
    session = GGUFSession(play.MODELS["qwen4"]["gguf"], n_ctx=128, repack=False)
    pool = word_pools(session)["concepts"]
    for number, name in enumerate(names, 1):
        if name in trials.done:
            continue
        start = time.time()
        trials.add(two_step_swaps.ask(session, lens, items[name], normal[name]["prompt"], pool))
        print(f"done {number} of {len(names)}  ({time.time() - start:.0f}s)", flush=True)


def new_answers(row, kind):
    """Share of the two swaps after which the model gives the whole new answer."""
    return np.mean([row["versions"][f"swap {side}{kind}"]["gives"] == side for side in "12"])


def push(row, kind):
    """Push towards the right new answer: the measure D of two_step_swaps.py."""
    lead = [row["versions"][f"swap {side}{kind}"]["log p"] for side in "12"]
    return ((lead[0]["1"] - lead[0]["2"]) - (lead[1]["1"] - lead[1]["2"])) / 2


def paired_p(difference, n=20000):
    """Two sided p: how often random signs give a mean at least this large."""
    signs = np.random.default_rng(1).choice([-1, 1], (n, len(difference)))
    return (abs((signs * difference).mean(1)) >= abs(difference.mean()) - 1e-12).mean()


def summary():
    ours = {r["id"]: r for r in Trials("two_step_swaps_qwen4").rows}
    parts = {part: [r for r in Trials(file).rows if "versions" in r] for part, file in FILES.items()}
    for title, rows in (("part 1", parts[1]), ("part 2", parts[2]), ("both", parts[1] + parts[2])):
        if not rows:
            continue
        print(f"\n{title}: {len(rows)} questions, same runs without a swap: "
              f"{all(r['clean']['log p'] == ours[r['id']]['clean']['log p'] for r in rows)}")
        for kind, label in (("", "whole swap"), (", trimmed", "without the answer part")):
            for measure, unit in ((new_answers, "new answer"), (push, "push")):
                a = np.array([measure(ours[r["id"]], kind) for r in rows])
                b = np.array([measure(r, kind) for r in rows])
                print(f"  {label:<24}{unit:<11} ours {a.mean():.3f}  other {b.mean():.3f}  ratio {b.mean() / a.mean():.2f}"
                      f"  p {paired_p(b - a):.4f}  better on {(b > a).sum()}, worse on {(b < a).sum()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("pack", "run", "summary"))
    parser.add_argument("--lens-file", help="pack: the .pt file of the other lens")
    parser.add_argument("--folder", type=play.Path, default=play.ROOT / "laptop" / "lens_packs" / "qwen4-konoe")
    parser.add_argument("--part", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    if args.stage == "pack":
        build_pack(args.lens_file, args.folder)
    elif args.stage == "run":
        run(args.folder, args.part)
    else:
        summary()


if __name__ == "__main__":
    main()
