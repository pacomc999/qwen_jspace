# qwen_jspace

Find the "J-space" of Qwen models, the words a model is getting ready to say
at each layer, and play with it. Built on Anthropic's
[Jacobian lens](https://github.com/anthropics/jacobian-lens) (2026).

The full plan, the theory, the status and the results so far are in
[docs/report.md](docs/report.md). What other people have done (replications, critiques,
lenses for mixture-of-experts and multi-stream models, the J++ lens), and what it means for
us: [docs/related_work.md](docs/related_work.md).

## Download the Qwen 4 lens

A lens is one matrix per layer. Ours is for
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and covers all 40 layers, fitted on
100 WikiText prompts of 64 tokens. One file, 1.34 GB:

**[qwen4-35b-a3b_jacobian_lens.pt](https://github.com/pacomc999/qwen_jspace/releases/download/qwen4-lens-v1/qwen4-35b-a3b_jacobian_lens.pt)**
(sha256 `c67bfadd178522c963730f6d428e54e7bbf104f6c88df5b66bf3f6c2a271a1d7`)

Or from the command line, saved where the commands below expect it:

```bash
git clone https://github.com/pacomc999/qwen_jspace
cd qwen_jspace
mkdir -p results/qwen4_lens
curl -L -o results/qwen4_lens/lens.pt https://github.com/pacomc999/qwen_jspace/releases/download/qwen4-lens-v1/qwen4-35b-a3b_jacobian_lens.pt
```

It is a normal `jlens` file (do the Quick start below first):

```python
import jlens
lens = jlens.JacobianLens.load("results/qwen4_lens/lens.pt")
lens.source_layers        # 0 to 39
lens.jacobians[20].shape  # (2048, 8192)
```

**What the shape means.** Qwen 4 carries 4 parallel streams of 2048 numbers between layers, so
each matrix is 2048 x 8192, not square. For the output `h` of layer `l` (the 4 streams one after
the other, 8192 numbers), `J_l @ h` is an estimate of what comes out of the model's final mixer.
Multiply that by the output word matrix (`lm_head`) for word scores. No extra norm is needed.

**Ways to use it:**

| You have | Use | What you can do |
|---|---|---|
| a Windows PC, about 16 GB of RAM, 40 GB of free disk | the 4-bit model in llama.cpp, see [laptop/README.md](laptop/README.md) | read and steer |
| about 128 GB of RAM, Python 3.11 | the full model in PyTorch, command below | read |

```bash
# full model: needs the development version of transformers
pip install git+https://github.com/huggingface/transformers
python src/read_workspace.py qwen4-35b-a3b "Fact: A spider has a number of legs equal to" \
    --lens results/qwen4_lens/lens.pt --dtype bfloat16 --every 4
```

**How good is it?** On text it never saw, in the middle layers (13 to 25), its top word is the
model's next word 8.4% of the time, against 2.1% for the plain logit lens. In the last layers the
logit lens is better. It beats a control lens fitted on scrambled text on 5 of 6 test sets, and
loses clearly on the sixth (typos), where [another Qwen 4 lens](https://huggingface.co/KonoeIntelligence/jlens),
published three days before ours, does better. Two-step swaps also work better with that lens (38% against 26% of 86
questions), so use it if you want the strongest edits. Swapping concepts works part of the time on Qwen 4, and only at
double strength: at best 5 of 15 two-step questions, and 14 of 18 "think of a sport" style swaps. The small
Qwen3.5-4B does better. Details: [docs/report.md](docs/report.md), section 6.

**Does Anthropic's paper replicate on Qwen 4?** Of 56 findings: 5 replicated, 17 partly, 12 failed, 3 could
not be judged, 19 not possible here. The list is in section 6.7 of the report.

## Quick start (laptop)

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
git clone --depth 1 https://github.com/anthropics/jacobian-lens
.venv/Scripts/python -m pip install -e ./jacobian-lens datasets gguf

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
| `src/prompt_end_check.py` | does a space at the end of the prompt change the evaluation results? Also compares two lenses (report 6.4) |
| `src/length_test.py` | do short prompts make a weaker lens? Tested on Qwen3.5-0.8B (report 6.16) |
| `src/swaps_other_lens.py` | the two-step swaps with a second Qwen 4 lens (report 6.8) |
| `src/run_evals.py` | Anthropic's evaluation sets and the jlens-replication tests: probing, truncation, ablation |
| `src/llama_ffi.py` | Python bridge to llama.cpp's Windows DLLs (struct layouts of build b13146) |
| `src/gguf_session.py` | run a GGUF model, catch every layer, edit layers mid-run |
| `src/export_lens_pack.py` | save a lens + readout as numpy (PyTorch and llama.cpp cannot share a process) |
| `src/play.py` | read / steer / swap on the laptop |
| `src/playground_ui.py`, `playground_engine.py`, `playground_page/` | the same without code: a page in the browser with a map of all layers (start: `laptop/start_playground.cmd`) |
| `src/swap_eval.py` | Anthropic's two-step questions: does swapping the hidden word change the answer? |
| `src/report_tests.py` | can the model report its J-space? "Think of a sport" and injected thoughts |
| `src/experiment_tools.py` | shared pieces of the paper tests below: controls, recorded changes, statistics |
| `src/two_step_swaps.py`, `asked_or_not.py`, `many_functions.py`, `swap_layer_scan.py`, `where_it_acts.py`, `trim_control.py` | swap tests on two-step and other questions (report 6.8) |
| `src/j_against_logit.py`, `logit_large_set.py` | J-lens against logit lens directions (6.8) |
| `src/one_layer_swap.py` | swap at one layer: does the old word come back? (6.8) |
| `src/english_words.py`, `language_swap.py` | language tests (6.9) |
| `src/workspace_layers.py`, `active_words.py`, `remove_jspace.py`, `four_streams.py` | shape of the workspace (6.10) |
| `src/think_about.py`, `two_tasks.py`, `list_capacity.py`, `list_second_run.py` | holding and controlling thoughts (6.11) |
| `src/asking_loads.py`, `asking_pairs.py`, `imagine_property.py`, `avoid_or_name.py` | asking for, imagining and avoiding something (6.11) |
| `src/concept_parts.py`, `middle_step_parts.py` | which part of a thought does the work? (6.12) |
| `src/middle_before_answer.py`, `rhyme_swap.py`, `repeat_switch.py`, `strategy_from_other.py`, `ignition.py`, `small_tasks.py` | planning, choosing, mixed input, small tasks (6.13) |
| `src/search_results.py`, `scenario_reading.py` | does it notice a trap? (6.14) |
| `src/arithmetic_order.py`, `line_length.py`, `name_templates.py` | three tests that could not be judged (6.15) |
| `tests/test_paper_tests.py` | the paper tests on made-up models (slow; its checks can be run one by one) |
| `tests/test_swap.py` | the swap and the planted thought, on made-up numbers (no model needed) |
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

## Licence

[Apache License 2.0](LICENSE), Copyright 2026 Francisco Martinez Checa. This covers the code, the
docs and the Qwen 4 lens file. A few parts come from others and some have their own terms, most
of all the WikiText prompts: see [THIRD_PARTY.md](THIRD_PARTY.md).
