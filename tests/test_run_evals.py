"""Check src/run_evals.py against independent computations.

Mode "tiny" (laptop, about a minute): a random shrunk Qwen3.5 and a lens fitted on it.
    1. ranks equal the replication's argsort code; words map to the right tokens;
       poetry reads at the newline after line 1
    2. probing ranks equal ones computed with Anthropic's JacobianLens.apply
       (Jacobian lens and logit lens)
    3. truncation hits equal the replication's rule applied to JacobianLens.apply
    4. ablation: removing a direction leaves no trace of it (per stream when
       narrower), log p(answer) with nothing removed equals the model's own
       output, hooks are gone afterwards
    5. the command line writes evals.json
Mode "real" (laptop, ~15 min): real Qwen3.5-0.8B and the published lens; 2 and 4
on a real model, then probing on 15 items per set: the paper says the
Jacobian lens beats the logit lens.
Mode "qwen4": 2, 4 and an in-process run on a tiny random Qwen 4.

Run:
    python tests/test_run_evals.py tiny | real | qwen4
"""

import json
import os
import subprocess
import sys
import tempfile

import torch

TESTS = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(TESTS, "..", "src")
sys.path.insert(0, SRC)
sys.path.insert(0, TESTS)
import run_evals  # noqa: E402
from test_eval_lens import nested_lenses, tiny_model  # noqa: E402

SEQ_LEN = 128


def check(condition, message):
    """Print and stop on the first failure."""
    print(("ok    " if condition else "FAIL  ") + message, flush=True)
    if not condition:
        sys.exit(1)


# ---------------------------------------------------------------------------
# 1. Small pieces
# ---------------------------------------------------------------------------

def replication_best_rank(logits, token_ids):
    """The replication's ranking code (argsort), copied."""
    order = logits.argsort(descending=True)
    rank_lookup = torch.empty_like(order)
    rank_lookup[order] = torch.arange(order.numel())
    return int(rank_lookup[torch.tensor(token_ids)].min()) + 1


def check_pieces(tokenizer):
    torch.manual_seed(3)
    ok = all(run_evals.best_rank(row, ids) == replication_best_rank(row, ids)
             for row in torch.randn(50, 1000)
             for ids in ([5], [7, 900, 3], list(range(0, 1000, 97))))
    check(ok, "best_rank equals the replication's argsort rank (50 random rows)")

    ids = run_evals.single_tokens(tokenizer, "Brazil")
    words = {tokenizer.decode([i]).strip() for i in ids}
    check(ids and words <= {"Brazil", "brazil"}, f"'Brazil' -> single tokens {sorted(words)}")
    check(run_evals.single_tokens(tokenizer, "antidisestablishmentarianism") == [],
          "a long word has no single-token form")
    check("five" in run_evals.synonyms("5", "order-ops") and "*" in run_evals.synonyms("multiplication", "order-ops"),
          "order-ops synonyms: 5 -> five, multiplication -> *")

    item = run_evals.load_eval("poetry")[0]
    ids = tokenizer(item["prompt"], return_tensors="pt").input_ids
    pos = run_evals.readout_position(tokenizer, ids, "poetry")
    after = tokenizer.decode(ids[0, pos + 1:])
    check("\n" in tokenizer.decode([int(ids[0, pos])]) and "\n" not in after,
          f"poetry readout at the last newline (then {after[:30]!r}...)")


# ---------------------------------------------------------------------------
# 2. Probing against JacobianLens.apply
# ---------------------------------------------------------------------------

def check_probing(model, lens, with_logit_lens=True, n_items=3):
    for name in ["multihop", "poetry", "order-ops"]:
        for item in run_evals.load_eval(name)[:n_items]:
            ours = run_evals.probe_item(model, {"j": lens}, item, name, SEQ_LEN)
            ids = model.encode(item["prompt"], max_length=SEQ_LEN)
            pos = run_evals.readout_position(model.tokenizer, ids, name)
            for method, use_j in [("j", True), ("logit lens", False)][: 2 if with_logit_lens else 1]:
                logits, _, _ = lens.apply(model, item["prompt"], positions=[pos],
                                          max_seq_len=SEQ_LEN, use_jacobian=use_j)
                for word, rank in ours[method].items():
                    cands = run_evals.candidates(model.tokenizer, word, name)
                    ref = min(replication_best_rank(l[0].float(), cands) for l in logits.values())
                    if rank != ref:
                        check(False, f"{name} {item['name']} {method} {word}: {rank} vs apply {ref}")
    check(True, f"probing ranks equal JacobianLens.apply + replication ranking ({n_items} items x 3 sets)")


# ---------------------------------------------------------------------------
# 3. Truncation against JacobianLens.apply
# ---------------------------------------------------------------------------

def check_truncation(model, lens):
    for probe in run_evals.TRUNCATION_PROBES:
        ours = run_evals.hit_layers(model, {"j": lens}, probe["full"], probe["target"], -2)
        logits, _, _ = lens.apply(model, probe["full"], positions=[-2])
        ref = [l for l, x in logits.items()
               if any(probe["target"] in model.tokenizer.decode([t]).strip().lower()
                      for t in x[0].topk(5).indices.tolist())]
        check(ours.get("j", []) == ref, f"truncation hits for {probe['target']} equal the replication's rule: {ref}")


# ---------------------------------------------------------------------------
# 4. Ablation
# ---------------------------------------------------------------------------

def check_remove_direction():
    torch.manual_seed(4)
    h, d = torch.randn(5, 4 * 32), torch.randn(32)
    out = run_evals.remove_direction(h, d).unflatten(-1, (4, 32))
    check(float((out @ (d / d.norm())).abs().max()) < 1e-5, "narrow direction removed from each of 4 streams")
    h, d = torch.randn(5, 64), torch.randn(64)
    out = run_evals.remove_direction(h, d)
    check(float((out @ (d / d.norm())).abs().max()) < 1e-5, "full-width direction removed")
    check(torch.allclose(out + (h @ (d / d.norm()))[:, None] * d / d.norm(), h, atol=1e-5),
          "nothing else changed")


def check_answer_logprob(model, hf_model, lens):
    item = run_evals.load_eval("multihop")[0]
    ids = model.encode(item["prompt"], max_length=SEQ_LEN)
    target = run_evals.single_tokens(model.tokenizer, item["target"])
    with torch.no_grad():
        own = torch.log_softmax(hf_model(input_ids=ids, use_cache=False).logits[0, -1].float(), -1)
    base = run_evals.answer_logprob(model, ids, target)
    check(abs(base - float(own[target].max())) < 1e-3, f"log p(answer) = model's own ({base:.4f})")
    band = lens.source_layers[len(lens.source_layers) // 3:][:2]
    u = run_evals.output_matrix(model)[target[0]].detach().float()
    changed = run_evals.answer_logprob(model, ids, target, {l: u for l in band})
    check(abs(changed - base) > 1e-6, f"removing the answer's direction changes it ({changed - base:+.4f})")
    check(run_evals.answer_logprob(model, ids, target) == base, "hooks are removed afterwards")


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def run_tiny(kind):
    model, hf_model, tokenizer = tiny_model(kind)
    with tempfile.TemporaryDirectory() as folder:
        lenses, paths = nested_lenses(model, os.path.join(folder, "fit"), [2])
        lens = lenses["n2"]
        print("\n--- 1. pieces")
        check_pieces(model.tokenizer)
        print("\n--- 2. probing")
        check_probing(model, lens, with_logit_lens=kind != "qwen4")
        if kind != "qwen4":
            print("\n--- 3. truncation")
            check_truncation(model, lens)
        print("\n--- 4. ablation")
        check_remove_direction()
        check_answer_logprob(model, hf_model, lens)
        if kind == "qwen4":
            print("\n--- in-process run of all three tests (2 items per set)")
            run_evals.print_probing(run_evals.run_probing(model, {"n2": lens}, SEQ_LEN, limit=2))
            run_evals.print_truncation(run_evals.run_truncation(model, {"n2": lens}), ["logit lens", "n2"])
            run_evals.print_ablation(run_evals.run_ablation(model, {"n2": lens}, SEQ_LEN, limit=2))
            check(True, "all three tests run on Qwen 4")
            return
        print("\n--- 5. command line")
        model_dir = os.path.join(folder, "model")
        hf_model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)
        out = os.path.join(folder, "evals")
        result = subprocess.run([sys.executable, os.path.join(SRC, "run_evals.py"), "tiny", "--model-dir", model_dir,
                                 "--lens", f"n2={paths['n2']}", "--limit", "2", "--out", out],
                                capture_output=True, text=True)
        print(result.stdout[-3000:], result.stderr[-1500:], sep="\n")
        check(result.returncode == 0, "command line run finished")
        with open(os.path.join(out, "evals.json"), encoding="utf-8") as f:
            saved = json.load(f)
        check({"probing", "truncation", "ablation"} <= set(saved), "evals.json has all three tests")


def run_real():
    import common

    model, _ = common.load_model("qwen3.5-0.8b")
    lens = common.load_lens("qwen3.5-0.8b")
    print("\n--- 2. probing on a real model")
    check_probing(model, lens)
    print("\n--- 3. truncation on a real model")
    check_truncation(model, lens)
    print("\n--- 4. ablation on a real model")
    check_answer_logprob(model, model._hf_model, lens)
    print("\n--- paper's claim: the Jacobian lens beats the logit lens on probing")
    results = run_evals.run_probing(model, {"published": lens}, SEQ_LEN, limit=15)
    run_evals.print_probing(results)
    wins = sum(r["summary"]["published"]["MRR"] > r["summary"]["logit lens"]["MRR"] for r in results.values())
    check(wins >= 4, f"published lens has the higher MRR on {wins} of 6 sets")
    run_evals.print_truncation(run_evals.run_truncation(model, {"published": lens}), ["logit lens", "published"])


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "tiny"
    run_real() if mode == "real" else run_tiny(mode)
    print(f"\nPASS ({mode})")
