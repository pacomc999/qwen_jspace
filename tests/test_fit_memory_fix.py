"""Check the memory fix in rect_fit.fit (rows added straight into the running sums).

Compares the new fit with the old one (a saved copy of rect_fit.py from before
the fix) and demands BIT-IDENTICAL results, not just close ones.

Mode "tiny" (seconds): a randomly built, shrunk Qwen3.5 (same code path),
all scenarios:
    1. same prompts, old vs new code: identical sums and identical lens
    2. resume across versions (the real cluster case): old code fits some
       prompts and saves a checkpoint, new code resumes -> identical to 1
    3. crash in the middle of a prompt: the run must stop with an error, the
       checkpoint on disk must be unchanged, and resuming must give 1 again
    4. the checkpoint file keeps its format (loads with weights_only, same keys)
    5. the file-cache step (fsync + posix_fadvise) fails in every way: the fit
       must still save good checkpoints and give the result of 1
Mode "real" (about 40 min on the laptop): real Qwen3.5-0.8B, scenario 1 only.

Run:
    python tests/test_fit_memory_fix.py tiny tests/reference/rect_fit_before_memfix.py
    python tests/test_fit_memory_fix.py real tests/reference/rect_fit_before_memfix.py
"""

import importlib.util
import json
import os
import shutil
import sys
import tempfile

import torch
import transformers

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
sys.path.insert(0, SRC)
import common  # noqa: E402
import jlens  # noqa: E402
import rect_fit  # noqa: E402

CORPUS = os.path.join(SRC, "..", "data", "wikitext_prompts.jsonl")
SMALL_MODEL = "Qwen/Qwen3.5-0.8B"

# Settings per mode: source layers, prompt length, Jacobian rows per pass
SETTINGS = {
    "tiny": {"layers": [0, 1, 2], "seq_len": 24, "dim_batch": 16},  # 64 / 16 = 4 passes
    "real": {"layers": [2, 9, 16], "seq_len": 18, "dim_batch": 128},  # 1024 / 128 = 8 passes
}


def load_old_module(path):
    """Import the saved pre-fix rect_fit.py under the name rect_fit_old."""
    spec = importlib.util.spec_from_file_location("rect_fit_old", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tiny_qwen35():
    """Real Qwen3.5 config, shrunk to width 64 and 4 layers, random weights."""
    config = transformers.AutoConfig.from_pretrained(SMALL_MODEL)
    config = getattr(config, "text_config", config)
    shrink = {
        "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "linear_key_head_dim": 16, "linear_value_head_dim": 16,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    }
    for key, value in shrink.items():
        if hasattr(config, key):
            setattr(config, key, value)
    torch.manual_seed(0)
    hf_model = transformers.AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    tokenizer = transformers.AutoTokenizer.from_pretrained(SMALL_MODEL)
    return jlens.from_hf(hf_model, tokenizer)


def test_prompts(n_real):
    """Real corpus prompts with a too-short one third (must be skipped)."""
    with open(CORPUS, encoding="utf-8") as f:
        texts = [json.loads(next(f))["text"] for _ in range(n_real)]
    return texts[:2] + ["Hi"] + texts[2:]


def run_fit(module, model, prompts, out_dir, s):
    return module.fit(model, prompts, out_dir, source_layers=s["layers"],
                      dim_batch=s["dim_batch"], max_seq_len=s["seq_len"])


def load_checkpoint(out_dir):
    return torch.load(os.path.join(out_dir, "checkpoint.pt"), weights_only=True)


def assert_identical(state_a, state_b, label):
    """Same counters and bit-identical sums for every layer."""
    for key in ("n_done", "next_idx", "source_layers"):
        assert state_a[key] == state_b[key], f"{label}: {key} differs"
    assert sorted(state_a["sums"]) == sorted(state_b["sums"]), f"{label}: layers differ"
    for layer in state_a["sums"]:
        assert torch.equal(state_a["sums"][layer], state_b["sums"][layer]), \
            f"{label}: sums differ at layer {layer}"
    print(f"PASS {label}: n_done={state_a['n_done']}, sums bit-identical", flush=True)


def assert_lens_identical(lens_a, lens_b, label):
    assert lens_a.n_prompts == lens_b.n_prompts, f"{label}: n_prompts differs"
    for layer in lens_a.jacobians:
        assert torch.equal(lens_a.jacobians[layer], lens_b.jacobians[layer]), \
            f"{label}: lens differs at layer {layer}"
    print(f"PASS {label}: lens bit-identical ({lens_a.n_prompts} prompts)", flush=True)


def crash_on_call(n):
    """A stand-in for torch.autograd.grad whose n-th call raises (a fake crash)."""
    real_grad = torch.autograd.grad
    calls = {"count": 0}

    def fake_grad(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == n:
            raise ValueError("fake crash in the middle of a prompt")
        return real_grad(*args, **kwargs)

    return real_grad, fake_grad


def scenario_same_prompts(old, model, prompts, folder, s, n_valid):
    """1. Old vs new code on the same prompts."""
    lens_old = run_fit(old, model, prompts, folder["old"], s)
    lens_new = run_fit(rect_fit, model, prompts, folder["new"], s)
    reference = load_checkpoint(folder["old"])
    assert reference["n_done"] == n_valid, "the too-short prompt should be skipped"
    assert_identical(reference, load_checkpoint(folder["new"]), "1 old vs new")
    assert_lens_identical(lens_old, lens_new, "1 old vs new")
    return reference, lens_old


def scenario_resume(old, model, prompts, folder, s, reference, lens_old):
    """2. Old code fits 2 prompts + the short one, new code resumes (the cluster case)."""
    run_fit(old, model, prompts[:3], folder["resume"], s)
    lens_resumed = run_fit(rect_fit, model, prompts, folder["resume"], s)
    assert_identical(reference, load_checkpoint(folder["resume"]), "2 resume old -> new")
    assert_lens_identical(lens_old, lens_resumed, "2 resume old -> new")


def scenario_crash(model, prompts, folder, s, reference, lens_old):
    """3. Crash on the 3rd backward pass of the 4th prompt (rows already added)."""
    run_fit(rect_fit, model, prompts[:3], folder["crash"], s)
    before = load_checkpoint(folder["crash"])
    real_grad, fake_grad = crash_on_call(3)
    torch.autograd.grad = fake_grad
    try:
        run_fit(rect_fit, model, prompts, folder["crash"], s)
        raise AssertionError("3: the crash was swallowed; it must stop the run")
    except rect_fit.SumsPartlyUpdated:
        print("PASS 3a: crash mid-prompt stops the run with SumsPartlyUpdated", flush=True)
    finally:
        torch.autograd.grad = real_grad
    assert_identical(before, load_checkpoint(folder["crash"]), "3b checkpoint unchanged by crash")
    lens_after = run_fit(rect_fit, model, prompts, folder["crash"], s)
    assert_identical(reference, load_checkpoint(folder["crash"]), "3c resume after crash")
    assert_lens_identical(lens_old, lens_after, "3c resume after crash")
    assert not os.path.exists(os.path.join(folder["crash"], "checkpoint.pt.tmp"))


def scenario_cache_step_fails(model, prompts, folder, s, reference, lens_old):
    """5. The file-cache step fails in every possible way: the fit must not care.

    Simulates Linux's posix_fadvise (absent on Windows) failing, and opening or
    fsyncing the file failing. Each run must still save good checkpoints and
    give the reference result.
    """
    failures = {
        "fadvise fails": ("posix_fadvise", None),
        "fadvise works": ("posix_fadvise", "ok"),
        "open fails": ("open", None),
        "fsync fails": ("fsync", None),
    }
    for label, (name, behaviour) in failures.items():
        out = os.path.join(folder["cache"], label.replace(" ", "_"))
        os.makedirs(out)
        had_attr = hasattr(os, name)
        original = getattr(os, name, None)

        def broken(*args, **kwargs):
            raise OSError("simulated failure")

        calls = {"count": 0}

        def working(*args, **kwargs):
            calls["count"] += 1

        setattr(os, name, working if behaviour == "ok" else broken)
        # On Windows the Linux constant is missing too: supply it so the call really runs
        added_constant = name == "posix_fadvise" and not hasattr(os, "POSIX_FADV_DONTNEED")
        if added_constant:
            os.POSIX_FADV_DONTNEED = 4
        try:
            lens = run_fit(rect_fit, model, prompts, out, s)
        finally:
            if had_attr:
                setattr(os, name, original)
            else:
                delattr(os, name)
            if added_constant:
                del os.POSIX_FADV_DONTNEED
        if behaviour == "ok":
            assert calls["count"] == 4, f"5 {label}: fadvise should run once per saved prompt"
        assert_identical(reference, load_checkpoint(out), f"5 {label}")
        assert_lens_identical(lens_old, lens, f"5 {label}")


def main(mode, old_path):
    common.set_threads()
    s = SETTINGS[mode]
    old = load_old_module(old_path)
    if mode == "tiny":
        model, prompts, n_valid = tiny_qwen35(), test_prompts(4), 4
    else:
        model, _ = common.load_model("qwen3.5-0.8b")
        prompts, n_valid = test_prompts(2), 2
    work = tempfile.mkdtemp(prefix=f"fitfix_{mode}_")
    folder = {name: os.path.join(work, name) for name in ("old", "new", "resume", "crash", "cache")}
    for path in folder.values():
        os.makedirs(path)

    reference, lens_old = scenario_same_prompts(old, model, prompts, folder, s, n_valid)
    if mode == "tiny":
        scenario_resume(old, model, prompts, folder, s, reference, lens_old)
        scenario_crash(model, prompts, folder, s, reference, lens_old)
        # 4. Format: same keys as the old code's checkpoint (weights_only load done above)
        assert set(reference) == set(load_checkpoint(folder["new"])), "4: checkpoint keys changed"
        print("PASS 4: checkpoint format unchanged", flush=True)
        scenario_cache_step_fails(model, prompts, folder, s, reference, lens_old)

    shutil.rmtree(work)
    print(f"ALL PASS ({mode})", flush=True)


if __name__ == "__main__":
    torch.manual_seed(0)
    main(sys.argv[1], sys.argv[2])
