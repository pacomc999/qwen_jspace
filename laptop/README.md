# Playing with the J-space on the laptop

Read what Qwen3.5-4B is "getting ready to say" in its middle layers, change it while
it runs, and see how its answer changes. Everything runs offline on the laptop.

```bash
# from the qwen_jspace folder
P="Q: How many legs does a spider have? A: A spider has"
.venv/Scripts/python src/play.py read  "Fact: A spider has a number of legs equal to"   # look inside
.venv/Scripts/python src/play.py swap  "$P" --from " spider" --to " ant"  # eight -> 6 legs
.venv/Scripts/python src/play.py steer "Write one sentence about your morning." --word " ocean"
```

Words need their leading space (`" ant"`) and must be a single token (the program says
if not). Useful options: `--layers 10-20` (where to edit), `--strength 0.3` (steer:
0.2 subtle, 1 obsessed), `--scale 2` (a doubled swap), `--new 30` (words to write).

## Without code: the playground page

Double click `start_playground.cmd`. The page opens in the browser; close the black window to stop.
Do not run it next to another Qwen window: the laptop has room for one.

1. Write a text (or choose an example) and press **Look inside**. The map shows the words the lens
   reads: one row per layer, one column per word. **Find a word** shows its place in every cell.
2. Click a cell and choose **Remove**, **Swap** or **Add** next to a word, or use the buttons on the right.
   Drag over the layer numbers and click the words above the map to say where the edit acts.
3. **Run with my edits** writes both answers side by side. "Only what changed" shows how the edit
   spreads. The meaningless edit of the same size tells you if any push would have done the same.

On Qwen 4 a short text takes about 20 s to read and 20 s per edited run. Words must be one token.

## How it works

```
 your prompt                                                      the answer
     |                                                                ^
     v                                                                |
 [layer 0] -> [layer 1] -> ... -> [layer 12] -> ... -> [layer 31] -> words
                                       |   ^
                     1. copy out h     |   |  3. write back h' (only for steer / swap)
                                       v   |
                                  2. Python: lens + edit
```

1. **Run the model with llama.cpp.** The same engine LM Studio uses, from its official
   Windows build. `src/llama_ffi.py` lets Python call it directly.
2. **Catch every layer.** llama.cpp can call a Python function each time it finishes a
   step. When a layer finishes, `src/gguf_session.py` copies out its numbers, the
   "residual stream" `h`: one list of 2560 numbers per word of the prompt.
3. **Read with the lens** (`read`). The lens has one matrix `J` per layer, fitted by
   Anthropic's method and published for this model. `J h` turns a middle layer into
   the language of the last layer, and the model's own final step turns that into word
   scores. Middle layers show what the model is thinking about ("spider", "eight"),
   not only the next word. The "logit lens" column skips `J`, for comparison: it is
   mostly noise in the middle.
4. **Turn a word into a direction.** Running the lens backwards gives, for each word and
   layer, the direction in `h` that the lens reads as that word: the concept vector.
5. **Edit, then keep going.** Before the next layer uses `h`, the program changes it and
   writes it back, and the model simply carries on:
   - **steer** adds some "ocean" direction: the model drifts to the ocean.
   - **swap** measures how much "spider" and how much "ant" `h` holds and trades the
     two amounts, leaving the rest alone: the model now reasons about an ant. The amounts come
     from a normal run first, so that each layer does not swap back what the one before swapped.
   Then it writes its answer with the edit in place.

The edit changes only the numbers flowing through the model, never the model file.

## Files

| Path | What |
|---|---|
| `src/play.py` | the three commands; the lens maths (`Lens` class) |
| `src/playground_ui.py`, `src/playground_engine.py`, `src/playground_page/` | the playground page: server, edits, page |
| `src/gguf_session.py` | runs the model, catches and edits layers |
| `src/llama_ffi.py` | Python bridge to llama.cpp |
| `src/export_lens_pack.py` | one-time: lens + readout as numpy files |
| `tests/test_gguf_session.py` | checks the whole chain (under a minute) |

PyTorch and llama.cpp each bring their own OpenMP library and Windows refuses both
in one program. So the lens is converted once by `export_lens_pack.py` (with PyTorch),
and the play program uses only llama.cpp and numpy.

## Downloads in this folder (not committed, fetch again if missing)

| Folder | What | How to get it |
|---|---|---|
| `llama_cpp/bin/` | llama.cpp Windows CPU build **b13146** | unzip `llama-b13146-bin-win-cpu-x64.zip` from github.com/ggml-org/llama.cpp/releases |
| `llama_cpp/llama.h`, `ggml.h` | that build's C headers | raw.githubusercontent.com/ggml-org/llama.cpp/b13146/include/llama.h and ggml/include/ggml.h |
| `models/Qwen3.5-4B-Q4_K_M.gguf` | the model, 4-bit, 2.7 GB | `hf_hub_download("unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf", local_dir="laptop/models")` |
| `lens_packs/qwen3.5-4b.npz` | lens + readout, 1.7 GB | `.venv/Scripts/python src/export_lens_pack.py qwen3.5-4b laptop/models/Qwen3.5-4B-Q4_K_M.gguf` |

Changing the llama.cpp build: `src/llama_ffi.py` copies the struct layouts of b13146 by
hand. Compare them with the new headers first, then rerun the test.

## Results (swaps rechecked 2026-12-19)

Qwen3.5-4B, Q4_K_M, swaps at layers 10-20:
- spider -> ant: "eight legs" -> "6 legs" (Anthropic's own example). At layers 18-26 it fails.
- France -> China: capital Paris -> Beijing, language French -> Chinese, currency Euro -> Yuan.
- Other words, spider -> X (layers 10-20 and 12-29): dog 4, horse 4, bird 2 (meaning carried);
  table 6 (no meaning); snake 8 (no effect).
- Anthropic's two-step questions: 13 of 22 at best (59%). Details in `docs/report.md`, section 6.5.
- steer " ocean", layer 12, strength 0.2 to 0.4: "My morning begins with the gentle hum of
  the ocean...". Strength 1 or more makes the model obsessed.
- Whole run (load, read, readout of all layers) about 11 s; RAM use about 5 GB.

## Qwen 4 on the laptop (2026-12-14)

The same commands work on Qwen4-35B-A3B with our own lens: add `--model qwen4`, or
`pg.start("qwen4")` in the notebook (restart the kernel to switch models).

```bash
.venv/Scripts/python src/play.py --model qwen4 read "Fact: A spider has a number of legs equal to" --every 4
.venv/Scripts/python src/play.py --model qwen4 steer "Write one sentence about your morning." --word " ocean"
.venv/Scripts/python tests/test_gguf_session.py qwen4     # checks, about 1 minute
```

What is different inside:
- Each layer output holds **4 streams × 2048 = 8192 numbers** per word (llama.cpp's `l_last-<n>`);
  reads and edits use all 8192, in the same stream order as our lens.
- The lens maps those 8192 numbers to the output of Qwen 4's final **mixer**, which already
  normalises, so the readout has no extra norm. The "logit lens" column runs the mixer itself,
  rebuilt in numpy (`Lens.mix_streams` in `src/play.py`); the test checks it gives llama.cpp's
  own word scores (cosine 0.99995).
- Default edit layers are the middle third, 13 to 25 (steer: 16).

Downloads (35 GB model, 2.4 GB lens pack). Get the lens file itself first, see "Download the Qwen 4
lens" in the main [README](../README.md):

| Folder | What | How to get it |
|---|---|---|
| `models/qwen4/UD-Q4_K_M/` | Qwen4-35B-A3B, 4-bit, 2 files (23.7 + 11.5 GB; the second is the n-gram table) | `HF_HUB_DISABLE_XET=1 hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_M/*" --local-dir laptop/models/qwen4` (use 5 GHz WiFi: 78 MB/s vs ~1 MB/s) |
| `lens_packs/qwen4-35b-a3b/` | lens, word matrix and mixer as `.npy` files, memory-mapped | `.venv/Scripts/python src/export_lens_pack.py qwen4-35b-a3b laptop/models/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --lens results/qwen4_lens/lens.pt` |

The model is bigger than the laptop's 15 GB of RAM; llama.cpp reads it from the SSD as needed.
Measured: load 21 s, read a 15-token prompt 16 s, a steer run (two answers of 25 words) about 30 s.

First results:
- **read** works. "A spider has a number of legs equal to": number words from layer 20, " eight"
  on top from layer 28; the logit lens is noise until layer 32. "The capital of the country where
  the Eiffel Tower stands is": the model writes "the most visited city in the", but the J-lens
  shows " Paris" from layer 28: it thinks of Paris while writing around it.
- **steer** works: " ocean" at layer 16, strength 0.2 gives "Every morning, I wake up to the gentle
  sound of waves crashing against the shore"; 0.4 is obsessed ("I love the sound of the ocean").
- **swap** works part of the time, with `--scale 2 --layers 15-36` (the defaults are weaker).
  France to China turns Paris into Beijing, but spider to ant still answers "eight legs" at every
  setting we tried. On Anthropic's two-step questions it works for 4 of 15; on "think of a sport"
  style questions for 14 of 18. Details in `docs/report.md`, sections 6.5 and 6.6.

Earlier, on Qwen3.5-0.8B (since removed): llama.cpp's layers equal PyTorch's (cosine 0.997
or more on all 24 layers), and Q4 compression did not hurt the swaps.

## Just chat with Qwen 4 (no lens)

Double click a launcher; the llama.cpp chat page opens in the browser. Close the black window to stop.

| Launcher | Model |
|---|---|
| `start_qwen4_chat.cmd` | the standard model above |
| `start_abliterated_qwen4_chat.cmd` | huihui-ai's abliterated version, in `models/qwen4_huihui/UD-Q4_K_M/` (from `huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF`, folder `unsloth/UD-Q4_K_M`; its second file is identical to the standard one) |

Thinking and the page's tools are off (`qwen4_chat_no_tools.jinja`), and small batches keep it usable with 15 GB of RAM.
