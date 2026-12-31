# Third party parts

Everything in this repository is under the [Apache License 2.0](LICENSE), except where this
file says otherwise.

| Part | From | Terms |
|---|---|---|
| `src/rect_fit.py`, `tests/reference/rect_fit_before_memfix.py` | adapted from `jlens/fitting.py` in [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens), Copyright 2026 Anthropic PBC. Changed: layers may have different widths, checkpoints, lower memory use | Apache 2.0 |
| `laptop/qwen4_chat_no_tools.jinja` | the chat template of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). Changed: ignores tools | Apache 2.0 |
| `src/llama_ffi.py` (struct layouts) | `llama.h` and `ggml.h` in [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT, text below |
| `data/wikitext_prompts.jsonl` | excerpts of [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext), text by Wikipedia contributors | CC BY-SA 3.0 and GFDL, **not** Apache 2.0 |
| `data/blackmail_twin.json` | the blackmail text in [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens) (`jlens/data/blackmail.json`). Changed: without the affair and without the shutdown | Apache 2.0 |
| `data/proteins.json` | protein sequences from [UniProt](https://www.uniprot.org) | CC BY 4.0 |
| `replication_best_rank` in `tests/test_run_evals.py`, and the three truncation probes in `src/run_evals.py` | [amaljithkuttamath/jlens-replication](https://github.com/amaljithkuttamath/jlens-replication) | Apache 2.0 according to its README (it has no licence file) |

The models are not in this repository. Each has its own licence on its download page.

## llama.cpp licence

    MIT License

    Copyright (c) 2023-2026 The ggml authors

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
