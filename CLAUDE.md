# CLAUDE.md

Finding and playing with the "J-space" (Anthropic's Jacobian lens, 2026) in
open Qwen models. Small models run on the laptop; heavy lens fitting runs as
batch jobs on a cluster. Plan and theory: `docs/report.md`. Other people's
work (replications, critiques, MoE and multi-stream lenses, J++): `docs/related_work.md`;
add new finds there, with what they mean for us.

## Folders
- `src/` Python scripts. `common.py` loads models and lenses; `fit_lens.py` fits a lens
  (uses `rect_fit.py`, which also handles Qwen 4's 4-stream residual via
  `qwen4_lens_model.py`); `read_workspace.py` reads the J-space; `compare_lenses.py` checks a fit against a published lens;
  `eval_lens.py` tests a lens with no reference: settling between snapshots and readout on held-out
  prompts 900+ against the logit lens.
  `run_evals.py`: Anthropic's 6 evaluation sets plus the tests of jlens-replication (probing,
  truncation, ablation). `prompt_end_check.py` (laptop, Qwen 4) repeats the probing at two places of the prompt and with a second lens. `swaps_other_lens.py` repeats two-step swaps with Konoe's lens. `length_test.py` (laptop) shows why ours is weaker: fit with 128 tokens, not 64. `fit_lens.py --shuffle-tokens` fits the scrambled-text
  control lens (32 prompts, compare with the real n32 snapshot).
  `swap_eval.py` (two-step questions) and `report_tests.py` ("think of a sport", injected thoughts)
  test swaps on the laptop, `--model 4b` or `qwen4`; they save every trial and continue when rerun.
  Paper tests on Qwen 4 (report 6.7 to 6.15): one script per test, shared pieces in `experiment_tools.py`, which script
  belongs to which section is listed in the README. Each has `--summary` (prints the fixed rule's verdict) and saves rows
  in `results/report_tests/`. Rule first, small trial, full run, then an independent recount. One model run at a time.
- `laptop/` llama.cpp build, Qwen3.5-4B and Qwen 4 (`--model qwen4`, 35 GB) GGUFs and their lens packs for `src/play.py` (read/steer/swap);
  not committed, how to refetch is in `laptop/README.md`. PyTorch and llama.cpp clash in one
  process (OpenMP), so play code is numpy-only and reads lens packs from `export_lens_pack.py`.
  `src/playground_ui.py` is the no-code page (server; the work is in `playground_engine.py`, the page in `playground_page/`,
  vanilla JS); start it with `laptop/start_playground.cmd`, check it with `tests/test_playground.py` (no model, seconds).
- `data/` the 1000-prompt WikiText corpus (built by `src/make_corpus.py`).
- `tests/` `test_rect_fit.py` (laptop): our fit equals Anthropic's; `test_qwen4_tiny.py` (Python 3.11): Qwen 4 adapter on a tiny random model. `test_gguf_session.py` (laptop, add `qwen4` for Qwen 4): the llama.cpp play chain. `test_fit_memory_fix.py` (laptop): the fit adds rows straight into the running sums; checks bit-identical results vs the pre-fix code in `tests/reference/rect_fit_before_memfix.py`, resume across versions, crash mid-prompt, file-cache failures. `test_eval_lens.py`: modes tiny, real (laptop) and qwen4; checks eval_lens
  against Anthropic's `JacobianLens.apply`. `test_run_evals.py` (same modes): run_evals against `apply` and
  the replication's ranking code. `test_shuffle_tokens.py` (laptop): scrambling only reorders, resumes identically. `test_paper_tests.py` (laptop, slow, run single `check_...` functions): the paper tests on made-up models. `test_swap.py` (laptop, no model): a swap over many layers does not undo itself.
- `jacobian-lens/` Anthropic's reference code, cloned, not committed. `results/` local outputs, not committed.

## How we work
- Laptop: `.venv` (Python 3.10, CPU torch). Run scripts from the project root.
- Qwen 4 needs transformers from GitHub main.
