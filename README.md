# qwen_jspace

Find the "J-space" of Qwen models, the words a model is getting ready to say
at each layer, and play with it. Built on Anthropic's
[Jacobian lens](https://github.com/anthropics/jacobian-lens) (2026).

The full plan, the theory, the status and the results so far are in
[docs/report.md](docs/report.md). What other people have done (replications, critiques,
lenses for mixture-of-experts and multi-stream models, the J++ lens), and what it means for
us: [docs/related_work.md](docs/related_work.md).

## Quick start (laptop)

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
git clone --depth 1 https://github.com/anthropics/jacobian-lens
.venv/Scripts/python -m pip install -e ./jacobian-lens datasets

# Read the J-space of a small Qwen with its published lens
.venv/Scripts/python src/read_workspace.py qwen3.5-0.8b "Fact: The number of legs that a spider has is"
```

## Play on the laptop: read, steer, swap (llama.cpp)

Runs Qwen3.5-4B (compressed GGUF) through llama.cpp and edits its middle layers while it
answers, like Anthropic's experiments. How it works and setup: [laptop/README.md](laptop/README.md).

```bash
P="Q: How many legs does a spider have? A: A spider has"
.venv/Scripts/python src/play.py swap  "$P" --from " spider" --to " ant"   # eight -> 6 legs
.venv/Scripts/python src/play.py steer "Write one sentence about your morning." --word " ocean"
```

Start here: `docs/model_anatomy.md` (what the layers are, with real numbers) and
`notebooks/anatomy.ipynb`; then `notebooks/playground.ipynb` for swaps and steering
(open in VS Code, kernel .venv).

## Files

| Path | Purpose |
|---|---|
| `src/common.py` | load models and lenses |
| `src/read_workspace.py` | print the J-lens and logit lens per layer |
| `src/make_corpus.py` | build the WikiText prompt corpus |
| `src/fit_lens.py` | fit a lens (resumable) |
| `src/rect_fit.py` | the fitting maths, allowing different layer widths |
| `src/qwen4_lens_model.py` | adapter for Qwen 4's 4-stream residual |
| `src/compare_lenses.py` | compare our lens with a published one |
| `src/eval_lens.py` | test a lens without a reference: has it settled, does it beat the logit lens on held-out prompts |
| `src/run_evals.py` | Anthropic's evaluation sets and the jlens-replication tests: probing, truncation, ablation |
| `src/llama_ffi.py` | Python bridge to llama.cpp's Windows DLLs (struct layouts of build b13146) |
| `src/gguf_session.py` | run a GGUF model, catch every layer, edit layers mid-run |
| `src/export_lens_pack.py` | save a lens + readout as numpy (PyTorch and llama.cpp cannot share a process) |
| `src/play.py` | read / steer / swap on the laptop |
| `tests/test_gguf_session.py` | llama.cpp layers equal PyTorch's (laptop) |
| `tests/test_rect_fit.py` | our fit equals Anthropic's on a normal model (laptop) |
| `tests/test_qwen4_tiny.py` | Qwen 4 adapter on a tiny random Qwen 4 (needs Python 3.11) |
| `tests/test_fit_memory_fix.py` | the memory-saving fit gives bit-identical lenses to the old code in `tests/reference/` (laptop) |
| `tests/test_eval_lens.py` | `eval_lens.py` agrees with Anthropic's code; modes tiny, real and qwen4 |
| `tests/test_run_evals.py` | `run_evals.py` agrees with Anthropic's code and the replication's ranking |
| `tests/test_shuffle_tokens.py` | the scrambled-text option only reorders tokens and resumes identically (laptop) |
| `docs/report.md` | plan, theory, status, results |
| `docs/related_work.md` | other people's work and what it means for us |
| `docs/model_anatomy.md` | what the layers of a model are, with real numbers |
