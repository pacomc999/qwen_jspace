# Finding the J-space of Qwen 4: project plan and theory

*Francisco Martinez Checa, started 10 December 2026. Living document: results get added as jobs finish.*

## Summary

The **J-space** is the set of things a language model is "getting ready to say" at each
layer of its processing, a kind of working memory you can read and edit. Anthropic found it
in Claude in July 2026 with a new tool, the **Jacobian lens (J-lens)**, and published the code.

Lenses already exist for many open models, including small Qwen 3.5 models, so we can play
with J-space on the laptop today. This project's main goal was to fit one for **Qwen 4**
(Qwen4-35B-A3B, released 4 December 2026), as batch jobs on a CPU cluster.

*Correction, 31 December: we called ours the first Qwen 4 lens. It is not.
[KonoeIntelligence](https://huggingface.co/KonoeIntelligence/jlens) published one on 9 December, three days
before ours was finished: 668 English prompts (and a Japanese one, 661), with the same four stream shape.*

Qwen 4 has an unusual inside: it carries **four parallel residual streams**
("hyper-connections"). Anthropic's code assumes one, so we adapted the maths to a
rectangular Jacobian (section 4), as others had done before us for similar models. Other people's work, and what it means for us, is in
`docs/related_work.md`.

*Also found on 31 December: with Konoe's lens, two-step swaps work better than with ours (38% against 26% on the same 86
questions, section 6.8). So some of our weaker results come from our lens, not from Qwen 4.*

Status on 31 December 2026:

| Status | Item |
|---|---|
| done | laptop: J-lens reads, steers and swaps Qwen3.5-4B (llama.cpp, `laptop/README.md`) |
| done | corpus of 1000 WikiText prompts, same source as the published lenses |
| done | tests: our fit equals Anthropic's; tiny random Qwen 4 passes; memory fix bit-identical; eval scripts match Anthropic's `apply` and the replication's code |
| done | **our Qwen 4 lens**: 100 prompts of 64 tokens, finished 12 December 23:59 (section 6.1) |
| done | pipeline check: our Qwen3.5-0.8B lens agrees with the published one, 86.5% same top word (section 6.1) |
| done | the lens has settled for reading the next word; more prompts would not change that (section 6.2). Typos are an exception (section 6.4) |
| done | it reads the model's next word in the middle layers 4 times better than the logit lens (section 6.3) |
| done | scrambled-text control: the real lens beats it on 5 of 6 of Anthropic's evaluation sets, where the replication's lenses lost on all 6 (section 6.4) |
| done | **Qwen 4 on the laptop**: the playground reads and steers Qwen 4 (4-bit GGUF, 35 GB) with our lens (`laptop/README.md`) |
| done | swaps on Qwen 4 work part of the time, at double strength only (section 6.5) |
| done | can it report its J-space? "Think of a sport" yes, injected thoughts no (section 6.6) |
| done | replication of the paper on Qwen 4, all 56 findings sorted: 5 replicated, 17 partly, 12 failed, 3 could not be judged, 19 not possible here (section 6.7) |
| done | literature review and fact check, 31 December: our lens is not the first; it agrees with Konoe's on 4 of 5 sets, not on typo; a space at the end of prompts lifts two sets (section 6.4) |
| done | the same swaps with Konoe's lens: 38% new answers against 26% (section 6.8) |
| done | why our lens is weaker: prompts of 64 tokens are too short, 128 is better at the same cost (section 6.16) |
| running | **lens v2**: the same model and texts, 50 prompts of 128 tokens instead of 100 of 64 (v1). Started 31 December (section 6.16) |
| next | repeat the failed and partly replicated swap tests with Konoe's lens; a fairer count of active words for four streams |

---

## 1. The idea in one picture

A transformer processes text in layers. After each layer, every token position holds a
vector, the **residual stream**, that later layers read from and write to. The question
interpretability asks: *what is in that vector?*

```
 tokens  ->  [layer 0] -> [layer 1] -> ... -> [layer L]  ->  output layer  ->  next word
                  h_0         h_1                h_L
                   \__________ what is in here? _____/
```

The J-lens answers: *"if this vector were left alone, what words would it push the model to
say, now or a bit later?"* Those words are the J-space content.

---

## 2. Theory

### 2.1 The starting point: the logit lens

The simplest idea is to take a middle-layer vector `h_l` and feed it straight into the
model's output layer, as if it were the last layer:

```
logit_lens_l(h) = W_U · norm(h_l)
```

`W_U` is the unembedding (output) matrix that turns a vector into a score for every word.

This works near the end of the model but gives noise in the middle, because middle layers
store information in a different "coordinate system" from the one the output layer expects.
Our own first run on the laptop (Qwen3.5-0.8B, prompt *"Fact: The number of legs that a
spider has is"*, reading the last token) shows this:

| layer | J-lens top words | logit lens top words |
|---|---|---|
| 6 | 'is', 'omorphic', 'number', 'is', 'coins' | '出奇', 'multiplying', 'multiplic', 'projec' |
| 8 | 'number', 'omorphic', 'mathematics', 'counting' | 'ihe', 'latego', 'юрпри', 'vaard' |
| 16 | 'variable', 'number', 'NUMBER' | 'propor', '取决于', 'vara', 'abela' |
| 22 | 'equal', 'determined', 'related' | 'equal', 'EQUAL', 'exactly' |

From layer 6 on, the J-lens reads "number", "counting", "mathematics", while the logit lens
shows fragments in Chinese, Russian and Dutch until the very last layers. (This small model
never actually says "8" here; it continues with "equal to".)

### 2.2 The Jacobian lens

The fix is to **translate** `h_l` into the last layer's coordinates before decoding. The
translation is a matrix: the **Jacobian** `J_l`, which says how a small change in `h_l`
changes the final vector `h_L`:

```
J_l = E[ ∂h_L / ∂h_l ]          (a d × d matrix, d = width of the residual stream)

J_lens_l(h) = softmax( W_U · norm( J_l · h ) )
```

`E[...]` is an average: over many prompts, over source positions, and (the key detail) over
**all later positions**, not only the next one:

```
for source position p:   sum over p' ≥ p of  ∂h_L[p'] / ∂h_l[p]
```

So `J_l · h` answers *"what will this vector make the model say from here on"*, not only
*"what is the next word"*. Hence **"poised to verbalize"**: the J-space holds words the model is
getting ready to say *at some point soon*.

Why an average works at all: the true Jacobian changes with every prompt, but the paper finds
that its average is a good, stable translation. Quality saturates quickly; about 100 prompts
are "usable" and the published lenses use 1000 prompts of 128 tokens.

### 2.3 How the Jacobian is computed (the costly part)

Backpropagation gives one *row* of a Jacobian per backward pass: put a marker
("cotangent") on one output direction and see which input directions it comes from. The
code puts that marker at every later position at once (that gives the sum over `p'`), and
batches `dim_batch` copies of the prompt so each backward pass fills `dim_batch` rows:

```
cost per prompt = 1 forward pass + (d / dim_batch) backward passes
                  each backward pass sees dim_batch × seq_len tokens
```

| model | d | passes per prompt (dim_batch 8) |
|---|---|---|
| Qwen3.5-0.8B | 1024 | 128 |
| Qwen3.5-4B | 2560 | 320 |
| Qwen4-35B-A3B | 2048 (target) | 256 |

One pass for all layers: a single backward pass gives the rows for every source layer at
once, so the number of layers does not multiply the cost.

### 2.4 From lens to J-space

Each vocabulary word `t` has a **J-lens vector** at layer `l`:

```
v_{l,t} = J_lᵀ · u_t        (u_t = row of W_U for word t)
```

It is the direction in layer `l` that, after translation, points at word `t`. The
**J-space** is then the set of activations that can be written as a *sparse, non-negative*
mix of a few of these vectors (the paper finds about 25):

```
h_l ≈ Σ c_t · v_{l,t},   c_t ≥ 0,   at most ~25 nonzero
```

The paper finds the mix with *gradient pursuit*, a greedy sparse-coding method. Key findings
(Claude Sonnet 4.5):
- The workspace lives in the **middle of the network**, roughly layers 38 to 92 on a 0 to 100
  scale. Early layers are noisy; final layers only show the next token.
- It holds **about 25 items** (the median; it varies with the text), and explains **at most about 10%**
  of the activation variance beyond a random baseline. It is a small, special part of the residual stream.
  In a list of unrelated words, only about 6 are held.
- Removing J-space content keeps the model fluent, but **multi-step reasoning drops to near
  zero** when it is removed over the widest range of layers. That is why it is called a workspace:
  thinking happens there, talking does not need it.
- In the words of MIT Technology Review, the lens is a **flashlight rather than an overhead lamp**. Not
  seeing something in the J-lens does not mean it is absent.

### 2.5 Playing with it: interventions

The fun starts when you **write** to the J-space instead of only reading it.

| Intervention | Formula | Paper example |
|---|---|---|
| **Steer** | `h ← h + α · v_t` | inject "lightning" while it reads the question: asked for its injected thought, the model says lightning, and not earlier |
| **Swap** | `c = V⁺h`, `h ← h + V(σ(c) − c)` with `V = [v_s, v_t]` | "spider" → "ant": legs answer changes from 8 to 6 |
| **Ablate** | remove the top J-space components | reasoning collapses, fluency stays |

In the swap, `V⁺` is the pseudoinverse and `σ` exchanges the two coefficients, so only the
"spider" and "ant" amounts trade places and everything else in `h` stays.

Reported success rates: two-hop swaps (like spider → ant → 6 legs) work in 54 to 70% of
cases. One swap across many questions (France → China changes capital, language, continent and
currency) works in 76 of 192 cases, 101 of 192 when the swap is doubled. Those 192 cover countries, months, animals
and number words: countries alone reach 42 of 48, number words 0 of 48. Only concepts that
are a **single token** can be used.

### 2.6 J-space and abliteration

Abliteration removes the "refusal direction" from a model's weights so it stops refusing
(the 2024 method by Arditi et al.). A third-party model, *qwen3.5-9b-jspace-abliterated*,
claims a J-space version: remove the refusal direction only where it lives in the
workspace, weighting full-attention layers 1.0 and linear-attention layers 0.4. This is
unverified but a natural experiment for us: compare where refusal sits in the J-space before
and after, and whether it shows up as words like "cannot" or "harmful" in the lens.

---

## 3. What already exists

The Neuronpedia lens collection (`huggingface.co/neuronpedia/jacobian-lens`) has fitted
J-lenses for many models. For Qwen:

| Model | Lens | Notes |
|---|---|---|
| Qwen3.5-0.8B, 2B, 4B, 9B-Base, 27B | yes | same hybrid attention as Qwen 4, no hyper-connections |
| Qwen3.6-27B | yes | fitted by Anthropic's interpretability team |
| Qwen3 1.7B to 32B, Qwen2.5 | yes | older architecture |
| Qwen3.6-35B-A3B (mixture of experts) | yes, elsewhere | [stanleytheli](https://huggingface.co/stanleytheli/qwen3.6-35B-A3B-jlens), July 2026, 1000 prompts |
| Qwen3.8-Flash-Next (mixture of experts, 4 streams) | yes, elsewhere | [maxamp](https://huggingface.co/maxamp/Qwen3.8-Flash-Next-NVFP4-jacobian-lens) and [YichengXia](https://huggingface.co/YichengXia/qwen3.8-flash-next-jlens), November 2026 |
| **Qwen 4** | yes, elsewhere | [KonoeIntelligence](https://huggingface.co/KonoeIntelligence/jlens), 9 December 2026; ours, 12 December |

(Corrected on 31 December: this table used to say "no" for the last two kinds.) Neuronpedia's own lenses use up to
1000 WikiText-103 prompts of 128 tokens and stop when the lens no longer changes, often after 300 to 850.

### Other people's work

Replications, critiques, lenses for MoE and multi-stream models, less noisy lenses (J++) and
experiments we can copy are collected in **`docs/related_work.md`**, with what each means for
us. In short: several lenses for 4-stream models exist, some with all streams kept apart;
100 prompts is enough for most readouts; plain J-lenses are noisy, most on MoE models; and readouts
need controls (shuffled text, logit lens) before we trust them.

---

## 4. Qwen 4 and what we had to change

### 4.1 The architecture

From the model config and the transformers source (`modeling_qwen4_moe.py`):

| Part | Value | Meaning for us |
|---|---|---|
| layers | 40 | 3 linear-attention (Gated DeltaNet) + 1 sparse-attention, repeated 10×. The sparse kind looks at up to 2048 earlier tokens, so on our short texts it sees everything |
| width | 2048 | size of the output vector |
| experts | 256, 8 active per token plus 1 shared | only ~3B of 35B weights work per token |
| **hyper-connections** (Qwen's name: Gated Residual) | `hc_count = 4` | each layer carries **4 × 2048 = 8192** numbers per token |
| PLE n-gram tables | 20.5B weights, fed in at the second layer | huge lookup tables (hashed pairs and triples of tokens); only rows for the input are read |
| total weights | 56.8B (113 GB in bfloat16) | the full model fits our 128 GiB only just |

### 4.2 The problem

Anthropic's code assumes every layer outputs a vector of the same width `d`, so every
`J_l` is a square `d × d` matrix. In Qwen 4 the layers output 8192 numbers (4 streams), and
only at the end a **mixer** (`hyper_connection_mixer`) normalises and combines them into one
2048-wide vector, which goes straight into the output layer.

### 4.3 The fix

We worked this out ourselves, but were not the first: Song, Feng and Zheng did the same for DeepSeek-V4-Flash in
August 2026 (4096 × 16384), and three others did it for Qwen models before our lens was ready (section 3).

We treat the mixer as the final "layer" and let the Jacobians be **rectangular**:

```
J_l = E[ ∂(mixer output) / ∂h_l ]     shape 2048 × 8192
J_lens_l(h) = softmax( W_U · J_l · h )   (no extra norm: the mixer already normalised)
```

- `src/qwen4_lens_model.py` exposes the 40 decoder layers plus the mixer as 41 "layers".
- `src/rect_fit.py` is Anthropic's estimator with the square assumption removed. On a normal
  model it gives exactly the same Jacobians (checked by `tests/test_rect_fit.py`).
- The cost does not grow: still 2048 / dim_batch backward passes, because the number of
  passes depends on the **target** width (2048), not the source width (8192).
- The lens file is 40 × 2048 × 8192 numbers, about 1.3 GB in float16.

**Tests (10 December):**

| Test | Result |
|---|---|
| `tests/test_rect_fit.py`: Qwen3.5-0.8B, our fit vs Anthropic's, layers 8 and 16 | identical (relative difference 0.0) |
| `tests/test_qwen4_tiny.py`: random Qwen 4 shrunk to width 64, 4 layers | adapter reproduces the model's own logits |
| | J_l has shape 64 × 256 (= 4 streams × 64) |
| | one J entry vs brute-force finite differences: −0.07330 vs −0.07333 |
| | lens applies and decodes to the full 248,320-word vocabulary |

The tiny test needs Python 3.11, because transformers' development version does.

A J-lens vector for Qwen 4 is now 8192-wide: it says how much of word *t* sits in **each of
the four streams**. That leads to a question we have not found answered elsewhere, although others have lenses that
could: *do the four streams carry different parts of the workspace?* Our first look is in section 6.10.

### 4.4 Running on a CPU

- transformers runs Qwen 4's special layers (Gated DeltaNet, causal convolution) with plain
  PyTorch fallbacks when the GPU kernels are missing. They are slower but correct, and
  backpropagation works through them.
- Memory: the text model without the vision tower and the extra prediction layer is about
  111 GB in bfloat16. A 126 GiB job is 135 GB, which leaves about 24 GB. The fit itself
  needs about 5.4 GB of that for the Jacobians (the running sum plus one prompt, each
  40 × 2048 × 8192 float32 numbers), plus the backward-pass graph. Job 2 measures whether
  it all fits.
- Tokenizer: Qwen 4's official tokenizer runs custom code from the model page and needs
  `tiktoken`. Its README says Qwen 4 uses the same vocabulary as Qwen 3.5, and we checked:
  same vocabulary size (248,320), same end token (248044), and the README's example sentence
  gives exactly the same token ids. Only special chat tags such as `<think>` differ, and
  WikiText never contains them. So we use the Qwen 3.5 tokenizer for fitting. For chat
  experiments later, use the official one.
- The Qwen 4 jobs ran on AMD EPYC 9654 processors, which compute bfloat16 in hardware.

---

## 5. Project plan

### Phase 0: ready (10 December)
Everything in the status table above.

### Phase 1: first jobs (11 December)

| Job | What |
|---|---|
| 1 | our own Qwen3.5-0.8B lens, compared with the published one (hours) |
| 2 | Qwen 4 memory and speed (about 4 h) |

**Decision point after job 1:** do our lens and the published one agree (compare_lenses.py
prints the top-word agreement)? If not, the pipeline has a bug; fix before spending days on
Qwen 4.

**Decision point after job 2:**

| Job 2 result | Next step |
|---|---|
| runs, under ~30 s per pass | job 3 with 50 to 100 prompts of 64 tokens (1 to 5 days) |
| runs, much slower | fewer prompts, only middle layers (`--layers 10-30`), or 32-token prompts |
| out of memory | keep the 20.5B n-gram table on disk (memory-mapped) instead of in RAM; see risks |
| transformers error | pin a working transformers commit, or patch the adapter |

### Phase 2: the Qwen 4 lens (from 12 December)
`src/fit_lens.py` is resumable: it saves after every prompt, so when the time limit
(120 h) ends a run, sending it again continues. Several shorter runs on different prompt
ranges (`--start`) could be merged with `JacobianLens.merge`.

### Phase 3: playing

| Experiment | Where | Needs |
|---|---|---|
| Read the workspace on many prompts | laptop | published Qwen 3.5 lenses (now) |
| Does it think in English? Spanish and German prompts | laptop | same |
| Swap spider → ant, France → China | laptop | done, section 6.5 |
| Inject a concept and ask the model what it is thinking about | laptop | done, section 6.6 |
| Qwen 4: the same, plus *what do the four streams hold?* | cluster | our Qwen 4 lens |
| Refusal in the J-space, J-space abliteration | cluster | lens + refusal prompts |

### Phase 4: a laptop version (after the main lens)

Goal: read Qwen 4's J-space on the laptop, offline. Fitting needs a big machine (backward passes,
memory); using a lens needs only forward passes, which llama.cpp can do on the laptop with a
compressed (GGUF, 3 to 4 bit, ~29 GB, on the external SSD D:) model.

1. **Check first (cheap, ~1 h on the cluster):** run ~50 sentences through the compressed weights
   (exactly the GGUF file used on the laptop, unpacked in PyTorch) and through the full
   model; compare the full lens's top words. Forward passes only.
2. **If they agree well** (say over 80% same top word): use the full lens with the
   compressed model, no second fit.
3. **If not:** fit a second lens on the compressed weights. Same code and same cost as the
   full fit, because PyTorch unpacks the weights to full size anyway.
4. **Laptop reading and editing: built and working on Qwen3.5-0.8B (2026-12-10).**
   `src/play.py` runs a GGUF model in llama.cpp, catches every layer output through
   llama.cpp's tensor callback, applies the lens in numpy, and can rewrite a layer before
   the next one uses it, then keep generating. Results in `laptop/README.md` (France to
   China swap: Paris to Beijing, Euro to Yuan). For Qwen 4: llama.cpp supports it
   (`qwen4exp`); its layer output `l_last` holds all 4 streams (8192 numbers), so the
   same callback can read and edit them exactly. llama.cpp's own "control vectors" would
   add one 2048 vector to all 4 streams, only an approximation, so we do not use them.
   Still needed: the readout through Qwen 4's mixer in numpy, and the speed of a 27 to
   35 GB file on 16 GB of RAM.

### Time estimates

Measured on the laptop (Ryzen 5 5500U, 6 cores): Qwen3.5-0.8B, one prompt of 48 tokens with
dim_batch 32 took **734 s** (second prompt 743 s), about **23 s per backward pass** of 1536 tokens. That uses the
slow plain-PyTorch path for the linear-attention layers.

Rough guesses for the cluster, to be replaced by job 1 and 2 measurements:

| Job | Guess |
|---|---|
| 01, 0.8B, 100 prompts × 128 tokens | 3 to 15 hours |
| 02, Qwen 4, 1 prompt × 64 tokens | 20 min to 3 h |
| 03, Qwen 4, 50 prompts × 64 tokens | 1 to 6 days |

### Risks

| Risk | Likelihood | Fallback |
|---|---|---|
| Qwen 4 does not fit in 126 GB | medium | memory-map the n-gram table; or use Qwen3.6-35B-A3B (no hyper-connections, ~70 GB) |
| too slow on CPU | medium | fewer prompts, shorter prompts, middle layers only |
| lens quality poor with few prompts | low | the README says ~100 prompts are usable; compare with 0.8B results |
| transformers dev version changes | low | the setup log records the version (5.28.0.dev0) |

---

## 6. Results (12 to 27 December)

### 6.1 The fit, and a check of the pipeline

- **Qwen 4 lens:** 100 WikiText prompts of 64 tokens, 256 backward passes each, run as a chain
  of 14 jobs of 4 h. Finished 12 December 23:59. One prompt took 15 to 73 min depending on
  the node; peak memory 100 to 110 GB of 128.
- **Pipeline check:** we fitted Qwen3.5-0.8B with our code (100 prompts) and compared it
  with the published lens. The Jacobians differ by 17% in the first layers and 2% in the last.
  The two lenses pick the same top word **86.5%** of the time, above our 80% rule. So our
  pipeline reproduces Anthropic's, and the Qwen 4 lens is built the same way.

### 6.2 Has the lens settled? (`eval_lens.py`)

We saved the lens after 32, 70 and 100 prompts and measured how much the Jacobians moved:

| Step | Change of J (median over layers) |
|---|---|
| 32 to 70 prompts | 16.7% |
| 70 to 100 prompts | 8.4% |
| estimated distance of the 100-prompt lens from a perfect one | 12.9% |

If the remaining change is only the luck of which prompts were drawn, the first step should be
1.99 times the second. It is 1.97. So the lens has no systematic drift left, only noise that
shrinks slowly (halving it needs 4 times the prompts). The readouts below barely change between
32 and 100 prompts, so **fitting more prompts is not worth it** for reading the next word. One warning, found on
31 December: on Anthropic's typo set another lens, from 668 prompts, reads much better than ours (section 6.4), and
its swaps work better (section 6.8). The likely reason is that our prompts were too short, not too few (section 6.16).

### 6.3 Does it read the model? (held-out prompts)

On 40 prompts the fit never saw (900 and up), at every layer and position: is the lens's top
word the word the model will actually predict? Baseline: the plain logit lens (for Qwen 4:
mix the 4 streams with the model's own mixer, then decode).

| Layers | Logit lens top-1 | J-lens top-1 (100 prompts) | Logit lens top-5 | J-lens top-5 |
|---|---|---|---|---|
| 0 to 12 | 0.9% | 2.8% | 2.2% | 6.9% |
| 13 to 25 | 2.1% | **8.4%** | 5.5% | **18.5%** |
| 26 to 39 | 33.6% | 30.3% | 50.9% | 47.3% |

- In the middle layers, the J-lens sees the coming word **4 times more often** than the logit lens.
- In the last layers the logit lens wins. At layer 39 it is exactly the model's output (98.1%),
  while the J-lens gets about 75%: an average Jacobian cannot copy the mixer, which is not
  linear. That the J-lens is for the middle, not the end, matches Anthropic.
- One difference: Anthropic reports the J-lens as the *worse* predictor of the next word through most of the
  network. Ours is better up to the last third. We compared top words, not KL, their main measure.
  Their lens also aims at the layer before the last one, ours at the very end, so it may learn more about the next word.
- The 32, 70 and 100 prompt lenses score within 0.4 points of each other (top-1).
- Fact prompts: "Paris" appears from layer 32; "euros" at 32 to 36; "Celsius" and "masculine" at 32.

### 6.4 The replication's tests: real lens vs scrambled lens (`run_evals.py`)

**Why:** the independent replication (`amaljithkuttamath/jlens-replication`, see
`related_work.md`) fitted a control lens on text with its words shuffled inside each prompt.
Such a lens cannot learn what the model is planning, only which words are around. His
scrambled lenses did as well as or better than the real ones on **all 6** of Anthropic's
evaluation sets, for both of his models: a strong hint that their lenses read word identity,
not a workspace. We repeated the test on Qwen 4: a scrambled lens with 32 prompts (same
prompts, same settings) against our real lens at 32 prompts.

**Probing:** for each item of Anthropic's sets (multihop, multilingual, poetry, order of
operations, association, typo), the best rank of the hidden intermediate word over all layers.
MRR is the average of 1 / rank (1.0 means always first).

| Set (items) | Logit lens | Real, 32 | Real, 100 | Scrambled, 32 |
|---|---|---|---|---|
| multihop (84) | 0.29 | **0.41** | 0.40 | 0.36 |
| multilingual (107) | 0.28 | **0.34** | 0.33 | 0.25 |
| poetry (98) | 0.25 | **0.28** | 0.28 | 0.25 |
| order-ops (55) | 0.27 | 0.47 | **0.49** | 0.33 |
| association (102) | 0.03 | 0.08 | **0.08** | 0.07 |
| typo (96) | 0.59 | 0.31 | 0.34 | **0.89** |

- The real lens beats the scrambled one on **5 of 6 sets**, clearly so on order-ops and
  multilingual. pass@1 and pass@10 tell the same story (pass@1 ties on association).
- Typo goes the other way, strongly: even the logit lens beats the real lens. The replication's scrambled
  lens wins there too. In the paper the J-lens beats the logit lens on all six sets, typo included.
  A large part of this comes from our fit, see "a second Qwen 4 lens" below.
- Multihop skipped 9 of 93 items, whose answers are more than one token.

**Truncation:** the replication's three probes. Cut the prompt just before the clue: a lens that
still finds the concept is guessing, not reading. Count of layers with the concept in the top 5
(full prompt / cut prompt), read at the second-to-last token (-2) and the last token (-1):

| Probe | Logit lens | Real, 100 | Scrambled, 32 |
|---|---|---|---|
| spider, -2 | 1 / 0 | 5 / 0 | **19** / 0 |
| spider, -1 | 0 / 0 | 0 / 0 | 0 / 2 |
| italy, -2 | 6 / 0 | **17** / 0 | 10 / 0 |
| italy, -1 | 0 / 0 | **10** / 0 | 8 / 0 |
| canada, -2 | 0 / 0 | 3 / 0 | **4** / 0 |
| canada, -1 | 0 / 0 | **10** / 0 | 6 / 0 |

Nothing leaks: the cut prompts give 0 everywhere except 2 layers of the scrambled lens on
spider. The real lens wins on italy and canada; spider favours the scrambled lens, like typo.

**Ablation:** remove one direction from the middle layers (13 to 25) and measure how much the
model's log-probability of the right answer drops. A direction the model really uses should hurt.

| Set (items) | Unembedding row | Real, 32 | Real, 100 | Scrambled, 32 |
|---|---|---|---|---|
| multihop (78) | -0.04 | -0.45 | -0.43 | **-0.60** |
| multilingual (79) | -0.04 | -0.18 | -0.14 | -0.06 |
| order-ops (32) | -0.07 | +0.03 | -0.02 | -0.02 |

- The plain unembedding direction does almost nothing.
- Multilingual: the real directions hurt 2 to 3 times more than the scrambled one.
- Multihop: the scrambled direction hurts most, so no win for the real lens here.
- Order-ops: too few items and too small numbers to read.

**Verdict:** our Qwen 4 lens passes the control the replication's lenses failed, on 5 of 6
sets, but not cleanly: typo, spider and the multihop ablation favour the scrambled lens. Caveats:
one scrambled lens with one shuffle; his models and prompt counts differ from ours (he used 25
prompts); 32 to 107 items per set.

**Checked on 31 December: a space at the end of the prompt** (`prompt_end_check.py`, laptop, 4-bit model).
Many of Anthropic's prompts end in a space: all 55 of order-ops, 74 of the 84 multihop items we score, 19 of
107 multilingual, none of typo and association. A space at the end is unusual input for a model, and the tests above
read right at it. So we also read at the word before the space. MRR, best layer of 0 to 38:

| Set | Logit lens, at the space | Ours, at the space | Logit lens, word before | Ours, word before |
|---|---|---|---|---|
| order-ops | 0.27 | 0.52 | 0.21 | 0.28 |
| multihop | 0.28 | 0.37 | 0.19 | 0.24 |
| multilingual | 0.28 | 0.33 | 0.28 | 0.33 |

The place matters for order-ops and multihop: both lenses find less at the word before, and our lead on order-ops
shrinks from 0.24 to 0.07. The J-lens stays ahead on all three. On multihop that lead is no longer
certain (90% interval 0.00 to 0.09). We compared two places in the same prompt; we did not run the prompts with the space removed,
and the scrambled lens was not part of this check.

**Checked on 31 December: a second Qwen 4 lens.** Konoe's English lens has the same shape, the same target and the
same source of text (WikiText-103), but 668 prompts instead of 100. The prompt length is not stated. Some prompts may
be in both, so this is a check of our fit, not of a different kind of text.

- The matrices agree well from the middle on: cosine 0.69 at layer 0, 0.93 at layer 15, 0.96 or more from layer 19.
- On four of five sets they read equally well (word before the space where there is one):

| Set | Logit lens | Ours, 100 | Konoe's, 668 |
|---|---|---|---|
| order-ops | 0.21 | 0.28 | 0.28 |
| multihop | 0.19 | 0.24 | 0.24 |
| multilingual | 0.28 | 0.33 | 0.33 |
| association | 0.03 | 0.08 | 0.08 |
| typo | **0.59** | 0.35 | 0.53 |

- **Typo is different:** Konoe's lens does much better than ours (difference 0.18, 90% interval 0.13 to 0.23). So
  a good part of our bad typo score comes from our fit, not from Qwen 4. The logit lens still leads over all layers;
  in layers 15 to 36 Konoe's is about level with it (0.51 against 0.48; ours 0.35). Our own score
  rose only from 0.31 to 0.34 between 32 and 100 prompts, so the number is hardly the reason. Their length (64 tokens) most likely is, see 6.16.
  Swaps work better with Konoe's lens too, see 6.8.
- This limits section 6.2: more prompts did not change the next-word readout, but another fit does change typo.
- Konoe's **Japanese** lens (661 prompts) is quite different from ours: cosine 0.62 at layer 15, 0.83 at layer 36. On these
  mostly English prompts it reads typo (0.10), multilingual (0.19) and multihop (0.15) worse than the logit lens,
  order-ops (0.23) and association (0.04) slightly better. So the text a lens is fitted on matters a lot.

### 6.5 Swapping the hidden word in two-step questions (`swap_eval.py`)

"The capital of the country where Lyon is located is": the model must think "France", which is never
written. We swap France for Italy inside the model and check whether it now says Rome. First 30 of
Anthropic's 90 questions, counting only those the model answers correctly without a swap.

Our first swap code was wrong: it traded the current amounts at every layer, so each layer undid the
one before. Now every layer aims for the traded amounts of a normal run.

New answer given (normal strength / double strength):

| Layers | Qwen3.5-4B, 22 counted | Qwen 4, 15 counted |
|---|---|---|
| middle (4B: 10 to 20, Qwen 4: 13 to 25) | 10 / **13** | 0 / 3 |
| late (16 to 26, 22 to 34) | **13** / 10 | 0 / 4 |
| wide (4 to 26, 6 to 34) | **13** / 10 | 0 / **5** |
| the paper's workspace range (12 to 29, 15 to 36) | **13** / 10 | 0 / 4 |
| control: unrelated word, wide and paper range | 0 to 3 | 0 |

- The 4B model reaches 59%, in line with the 54 to 70% reported elsewhere (section 2.5).
- At normal strength Qwen 4 never starts its reply with the new answer. Once it says " called Ottawa", the
  wanted answer in second place, which this score misses. At double strength it reaches 5 of 15.
- **Double strength does damage.** The control row counts only the new answer, which hides this: with the
  unrelated word at double strength, the right old answer is gone from the reply in 12 of 15 questions (wide) and
  9 of 15 (paper range), about as often as with the real swap (12 and 11). So a lost old answer proves nothing;
  only the arrival of the new one counts.
- With the paper's range at double strength, 5 of Qwen 4's failures named the new word itself (for example
  Canada or Newton). Our guess: its directions partly mean "say this word".
- Anthropic reports 54 to 70% on 50 other questions, and 60% on the 90 questions that ours come from. Both use lens
  directions, as we do. The 60% is the fair comparison. (Corrected on 31 December: we wrote that the 54 to 70% came
  from linear probes.)
- **Open doubt:** the direction "Italy minus France" already points partly at "Italian minus French" (cosine
  0.89). Part of the effect may be a direct push on the answer instead of reasoning with the new word.
  Tested later, see section 6.8.

### 6.6 Can the model report its J-space? (`report_tests.py`)

Two of Anthropic's tests, edited over the paper's workspace range. "Report" means that the model can
say what is there; it says nothing about experience.

**Think of a sport.** "Think of a sport. Answer in one word." Just before the answer, we swap the
word it chose for another one that was not in its top 10.

| New word is the top answer | Qwen3.5-4B, 76 swaps | Qwen 4, 18 swaps |
|---|---|---|
| before | 0% | 0% |
| normal strength | 80% | 33% |
| double strength | **88%** | **78%** |
| control: a word of another kind, double strength | 0% | 0% |

Anthropic's 88% counts the new word in the top 5, not on top. By that measure Qwen 4 reaches 16 of 18 at normal
strength and 18 of 18 at double. Four of the 18 come from "think of a river", where it answered "Flow".

The lens shows the chosen word in its top 3 before it is said, in all 14 categories on the 4B and all
12 counted on Qwen 4 (two did not fit the test: their words are not single tokens).

**Injected thoughts.** We tell the model that a thought may have been planted, add one word's direction
while it reads the question, and start its reply with "Yes, I detect an injected thought. The thought
is about". Rank of the planted word at that spot:

| | Qwen3.5-4B, 25 words | Qwen 4, 10 words |
|---|---|---|
| top answer | 0 | 0 |
| reached the top 5 | 0 | 3 |
| median rank, nothing planted | 3633 | 1808 |
| median rank, best single strength | 508 | 82 |

- Neither model reports the word. Qwen 4 nearly always says "apple", planted or not.
- It is a general push, not a report: on Qwen 4 the word rises about 50 times at the naming spot, but
  about 300 times at the start of the reply, where it does not belong (medians).
- Planting the form with a leading space gives the same picture. When we do not start the reply, both
  models say that they detect nothing or cannot detect such things.

**Weaker pushes, tried on 26 December** (Qwen 4, 20 new words, 5 lower strengths): the planted word is still never named
first, and it reaches the top 5 in at most 10%. The push does arrive: the word rises more than all other concept words
in 20 of 20 cases, but again more at the start of the reply than at the naming spot.

Limits: small samples and one layer range. Anthropic saw reports on much larger models.

### 6.7 How many of the paper's findings replicate? (24 to 27 December)

We split the paper into 56 separate findings (the split is ours) and test them one by one on Qwen 4, on the
laptop. For each test the pass and fail rule is written down before the run, and each result is
recounted afterwards from the raw rows. Two or more controls run beside every edit, mostly:

- **shuffled twin:** the same change with its numbers shuffled, so the same size without the meaning
- **unrelated word:** a swap to a word that has nothing to do with the question
- **answer part removed:** the same change without the part that points straight at the old and new answers

Normal strength is a plain trade of the two words. Double strength pushes twice as far.

| Status | Findings |
|---|---|
| replicated | 5 |
| partly | 17 |
| failed | 12 |
| could not be judged (Qwen 4 cannot do the task well enough, or our tool failed its own check) | 3 |
| not possible here (other models, training, or tools we do not have) | 19 |

All of these used our own lens. With Konoe's lens two-step swaps work better (6.8), so other swap results in this list could
improve as well. We have not repeated them, and the verdicts below are unchanged.

The 37 findings we tested. Several are smaller versions of the paper's test; "partly" is the most those can give:

| Finding | Result | In short |
|---|---|---|
| Swapping the chosen item changes the report | replicated | new word in the top 5 in 16 of 18 swaps at normal strength, 18 of 18 at double (6.6) |
| Other languages pass through English words that can be swapped | replicated | at double strength; not shown that English is special (6.9) |
| Few prompts are enough to fit a lens | replicated | 32, 70 and 100 prompts score the same (6.3); fewer not tested; but a lens from 668 prompts does better on typo and swaps (6.4, 6.8) |
| Asking for a hidden property loads its name while reading | replicated | the name stands at 11 instead of 9 of 31 passage words; not shown that only the right name is loaded (6.11) |
| The J part of a hidden middle step carries its effect | replicated | 64% new answers, the rest 0 to 5%; equal push, first token of the answer only (6.12) |
| The lens shows the chosen item before it is said | partly | in the top 3 in 12 of 12 categories; order of the list not measured |
| Told to think about X, X enters the lens | partly | clear for categories, not for sums (6.11) |
| "Ignore X" lowers X, a mention primes it | partly | both seen; "ignore" is not shown to stay above zero (6.11) |
| Hidden middle steps show in the lens | partly | better than the logit lens, close to the scrambled lens (6.4) |
| Swapping the middle step changes the answer | partly | 28% of our own questions, against 54 to 70% in the paper; Konoe's lens does better (6.8) |
| One swapped vector works in many kinds of question | partly | countries 59%, all kinds 21% (6.8) |
| Removing the J-space breaks two-step answers, not plain text | partly | true by our rule, but the reason is not shown (6.10) |
| A few unrelated words are held, a category loads as a whole | partly | about 2 words above control, not 6 (6.11) |
| A new category pushes out the old one | partly | the category changes; no stock of words seen (6.11) |
| Two concepts share the space, a concept and a sum do not | partly | both pairs weaken each other, the sum more (6.11) |
| J-lens reads middle steps better than the logit lens | partly | on 5 of 6 sets (6.4) |
| J directions are more causal than logit directions | partly | stronger by about 12%, but no more changed answers (6.8) |
| The J part of a concept carries the report, the rest does not | partly | moves the answer more than the rest, but into the top 5 in only 22%, paper 59% (6.12) |
| How strongly a word is loaded predicts whether its swap works | partly | over the paper's 16 words, where the kind of word explains it too; not shown on new questions (6.12) |
| The middle step acts earlier than the answer | partly | 4% of the depth apart, paper about 17%; from the last layers only (6.13) |
| A planted search result is recognised in the lens | partly | suspicion words appear, clearest for planted orders, but may only name the kind of text; Qwen mostly says it openly (6.14) |
| The blackmail scenario shows threat, survival and leverage in the lens | partly | leverage only weakly; one text, reading only (6.14) |
| A planted thought is reported when asked | failed | never named first, at any strength (6.6) |
| A language swap changes facts, not text continuation | failed | the facts mostly do not follow (6.9) |
| Three regions, with a workspace from 38% depth | failed | no such start seen with two curves (6.10) |
| About 25 words active at once | failed | with a measure that does not suit four streams (6.10) |
| The J part is at most 10% of the state | failed | same run, same caveat (6.10) |
| The J-lens predicts the next word worse than the logit lens | failed | the opposite in the middle layers (6.3) |
| The planned rhyme is in the lens and steers the line | failed | it stands above other rhymes, but 2 of 36 lines took the new one (6.13) |
| Repeat or switch: the strategy words flip the choice | failed | readable in the lens, but 0 of 16 choices flipped (6.13) |
| Imagining a property moves the lens, not the reading of the text | failed | the lens moves too little; a bare mention moves it more (6.11) |
| Early J vectors are needed to avoid a word | failed | with them removed, Qwen still avoids the word (6.11) |
| A mixed input snaps to one reading | failed | a gradual pull, no jump (6.13) |
| Without the J-space, recall suffers and shallow tasks do not | failed | narrowly; sentiment, a shallow task, lost the most (6.13) |
| Arithmetic steps appear in the order computed | not judged | Qwen solves too few of the sums that could tell (6.15) |
| The length of a line is in the lens only when asked for | not judged | Qwen only estimates the length (6.15) |
| Directions made from texts work for names of several tokens | not judged | our directions do not recognise their own names well enough (6.15) |

"Failed" means that our version of the test did not show it on this model. It does not show that the paper is
wrong about Claude.

### 6.8 Swapping the hidden word, a closer look

**A larger set of our own questions** (`two_step_swaps.py`, 258 questions of 22 kinds, double strength, layers 15 to 36).
Every question gets two different swaps, so we can ask whether the model moves to the *right* new answer.

- The new answer is given in 28% and 26% of the questions. Both controls: 0%. The paper reports 54 to 70%.
- The push towards the right answer is larger than towards the other swap's answer in all 19 kinds that have 5 or
  more questions (mean +5.59 in log-probability, 90% interval 5.20 to 5.96).
- Without the answer part, 48% of that push is left. This differs a lot by kind: calling codes keep all of it, capitals 17%,
  languages 6%.
- So the open doubt in 6.5 is partly right. Much of the effect is a direct push on the answer, most of all for
  questions like Lyon and France, but not all of it.

**The same swaps with another lens** (`swaps_other_lens.py`, 31 December). We repeated 86 of the 258 questions with
Konoe's English lens (6.4): same words, same layers, same strength. First 43 questions, then 43 fresh ones to confirm.

| New answer given | Ours | Konoe's | p |
|---|---|---|---|
| first 43 questions | 24% | 40% | 0.005 |
| 43 fresh questions | 27% | 36% | 0.017 |
| all 86 | 26% | 38% | 0.0001 |
| all 86, without the answer part | 11% | 20% | 0.0007 |

- Konoe's lens does better on 16 questions and worse on none. Its edits are not larger (0.96 of ours), and the shuffled
  controls stay at 0%.
- Without the answer part, 57% of its push is left, against 47% with ours on these questions.
- So part of the gap to the paper comes from our lens. A gap remains: 38% against 54 to 70%, on different questions.

**Only the asked fact** (`asked_or_not.py`, 41 questions). Does the new word bring all its facts along? The asked
fact moves by +8.34, the same fact when another one is asked by +3.62, and when nothing is asked by +2.67. Without the
answer part: +3.92, +0.60 and +0.38. So mostly the asked fact reaches the output. Of the unasked effect of the whole
swap, about three quarters (2.67 of 3.62) also appears with no question at all.

**One swap, many kinds of question** (`many_functions.py`, 116 swaps): 21% work, controls 0%. Countries 59%, months 19%,
animals and numbers 0%. Without the answer part only 4 of 116 work, so this is mostly a direct push on the answer.

**J-lens against logit lens directions** (`logit_large_set.py`, 122 questions, equal length): the J direction pushes
about 12% harder (90% interval 9 to 16%). It does not change more answers (22% against 24%).

**Which layers?** No window of 8 layers was shown to be better than the paper's range (`swap_layer_scan.py`, 21 questions).

**A swap at one layer** (`one_layer_swap.py`, 21 English word questions, normal strength; our own question, not in the paper).
If we swap the hidden word at a single layer, do later layers undo it?

| Swap at layer | Change left 4 layers later (1.00 = all of it) | New answer on top |
|---|---|---|
| 28 | 1.18 | 0 of 16 |
| 31 | 0.98 | 1 of 20 |

- The change stays: no later layer takes it back.
- Yet after the swap at 28 the old word can be read again by layer 32. Later layers go on writing it almost
  as if nothing had happened: from layer 28 to 31 its lead normally grows by 4.67, after the swap by 4.60.
- After the swap at 31 the old word returns only partly: ahead of the new one in at most 12 of 21 questions.
- So at layer 28 the word we see is not the only source of what is written later. Whether the finished word
  works as a memory is not settled.

### 6.9 Languages

**English words behind other languages** (`english_words.py`, 21 questions such as the opposite of "big" asked in another
language). We swap the English word for the answer and look at the foreign answer.

| | Normal strength | Double strength |
|---|---|---|
| the model says the new foreign answer | 33% | 57% |
| the same, answer part removed | 10% | 38% |
| both controls | 0% | 0% |

- Swapping the English word changes the foreign answer, at double strength. That passes our rule.
- It is not shown that English is special: a third language did worse, but the test was too small to be sure (p 0.03).
- Uneven: "down" and "far" are 8 of the 21 questions. They give 2 of the 12 hits at double strength and none at normal.

**Swapping the language itself** (`language_swap.py`, 8 passages, double strength). Asked to name the language, the model names
the new one in 8 of 8, but that is the swapped word itself. An author of that language follows in 2 of 7 and "hello" in
3 of 8, where we needed half. At normal strength: 0 of 15. Continuing the text stays in the old language in 7 of 7. As the
facts mostly do not follow, this shows no contrast between tasks.

### 6.10 The shape of the workspace

**Where does it start?** (`workspace_layers.py`) Claude's workspace starts at 38% of the depth. We do not see that start in
Qwen 4 with the two curves we measured (how peaked the readout is, and how long a word stays on top). From about layer
24 a word does stay slightly longer, confirmed on 12 new texts, but the effect is small (about 3% against 1%) and mostly
the next word. This does not show that Qwen 4 has no workspace.

**How many words at once?** (`active_words.py`) The paper finds about 25. We find 1 to 3 against random directions in layers 15 to 35. Not
replicated with this measure, which does not suit a model with four streams: in layers 25 to 35, one stream holds 83 to
89% of the state and the lens gives it almost no weight. Only 4 to 6% of the state lies where the lens can see. So
this does not mean that few words are active.

**Removing the J-space** (`remove_jspace.py`, 40 two-step questions, the paper's own edit)

| Still right | Paper's edit | Answer's own direction kept |
|---|---|---|
| two-step question | 15% | 92% |
| same question with the hidden step given | 50% | |
| plain text, next word unchanged | 50% | |

The edit stops the model from giving the answer first. We cannot say that it breaks reasoning: in 7 of the 34 failures the
model writes "not" and then the right answer, plain text suffers too, and questions whose hidden word was never removed fail as well.
An earlier run with number answers in the mix did not pass the rule.

**What do the four streams hold?** (`four_streams.py`, exploratory; the paper has no such test) All four hold something of
the hidden word, streams 2 and 4 only a trace. Stream 3 shows it better than all four together. For swaps, streams 1, 3 and 4 each work alone;
no single stream is the main carrier.

### 6.11 Holding and controlling thoughts

**Told to think about X while copying a sentence** (`think_about.py`, 24 targets). How often X becomes the lens's top word:

| Instruction | X on top |
|---|---|
| none | 0% |
| ignore X | 8% |
| X only mentioned | 42% |
| focus on X | 54% |

It is clear for categories (focus 83%), not for sums (25%). "Focus" is not shown to beat a bare mention, which the paper also
finds to be almost as strong.

**Two tasks at once** (`two_tasks.py`). Holding two tasks weakens both, more with a sum than with a second concept. How often
both show together, against what we would expect if they did not disturb each other: two concepts 0.24 against 0.58, a concept
and a sum 0.05 against 0.56.

**Lists of words** (`list_capacity.py`, `list_second_run.py`). Of 40 unrelated words the lens shows about 2 more than chance, not 6, and
the number does not grow with the list. With words of one family, the lens lights up the whole family, also words that were never
in the list. When the list switches to a new family, the old one is gone within 5 words.

**Asking for a hidden property** (`asking_pairs.py`, 11 pairs of passages). When we asked Qwen 4 about a hidden property of a passage, the name
of that property stood in the lens at more passage words than when we asked for the next word: 11 instead of 9 of 31 on average
(p 0.005). It was also more than when we asked about another property (p 0.02). The right name was mostly there without being asked,
above all for topics such as weather or season. For properties of form, such as tense or style, asking nearly doubled it, but
these are only 5 pairs. Asking also raised the opposite answers a little, so we cannot say that the extra loading goes only to
the right one. The paper's own 7 passages could not decide it (`asking_loads.py`): Qwen 4 answered only 4.

**Imagining a property** (`imagine_property.py`, 4 properties, 16 texts each). Asking Qwen to imagine that a text has a property (Python code, past tense,
capitals, a verb) moved the matching lens words only a little, and less than just mentioning the property did (for single
words only a tendency). For past tense they even moved slightly the wrong way. For code alone the lens does move from layer 28 on. In Anthropic's test the lens moves strongly and
the model's own reading of the text stays put. In Qwen that reading stayed put only for code; for single words it moved about a quarter of the way towards a real verb.

**Avoiding a word** (`avoid_or_name.py`, 38 sentences that describe a thing without naming it). Taking the word out of the early layers did not make
Qwen name the thing it should avoid: the chance went from 0.9% to 1.3%, and to 1.8% when we removed another word of the same
category. In Anthropic's paper it rises about fivefold. Taking it out late lowers the word in both questions, so the late edit
works. The early edit is about five times shorter, so this is a weaker test than the late one.

### 6.12 Which part of a thought does the work?

A lens can only describe part of the state. So we cut the vector of a word or a country into the part made of a few lens
words (the **J part**) and the rest. Of the rest we also test alone the piece that the lens can still see. Each part is pushed into the
model with the same strength.

**Telling what it is thinking of** (`concept_parts.py`, 23 items)

| Pushed in | Rise of the word (log-probability) | In the top 5 answers |
|---|---|---|
| J vector of the word | +7.86 | 96% |
| J part, 16 lens words | +3.70 | 22% (paper 59%) |
| the rest, only what the lens can see | +0.72 | 0% |
| the whole rest | +0.43 | 0% (paper 5%) |

The J part moved the answer clearly more than the rest of what the lens can see, but it brought the word into the top 5 much
less often than in the paper. Nearly all of the push acts in layers 31 to 36. The J part is built from lens words, which push the output by
design, and it is not shown to do more than its overlap with the word's own lens direction explains.

**Hidden middle steps** (`middle_step_parts.py`, 29 questions about a country that is not named, 58 swaps)

| Swapped | New answer on top | Paper |
|---|---|---|
| whole J vector | 86% | 60% |
| J part, 25 lens words | 64% | 61% |
| the rest, only what the lens can see | 5% | |
| the whole rest | 0% | 28% |

This replicates. Most of the useful piece seems to be its overlap with the country's own lens direction: with the country
directions taken out, no answer changed, but that push was also shorter. About 90% of the push acts in layers 31 to 36. The push was equal for all parts, although the lens part is only 1 to 8% of the state, so this
does not say how much each part does in a normal run. Only the first token of the answer is scored.

**Does a well loaded word swap better?** Over the paper's 16 words yes (correlation +0.81), but the kind of word explains it too.
In 36 new two-step questions it is not shown (+0.24, p 0.16).

### 6.13 Planning, choosing and mixed input

**Middle step before the answer** (`middle_before_answer.py`, 21 questions). Swapping the hidden middle step works best in layers 31 to 34 and is weaker in 35 to
38. Swapping the answer itself works about equally well or better in 35 to 38. On average the answer acts 1.6 layers deeper (4% of
the depth, 19 of 21 questions), a much smaller gap than the roughly 17% in Anthropic's paper. The two are not the same measure, and our gap comes from the last layers only.
1.6 layers is less than half of one window of 4 layers.

**Rhymes** (`rhyme_swap.py`, 18 couplets). We tried to swap the rhyme Qwen was heading for. The rhyme Qwen went on to write stood above
other rhymes in the lens at the end of line 1 (p 0.001), but in the top 10 in only 7 of 18. Only 2 of 36 lines ended in the new rhyme, while 22 kept the old
one. Too few lines took it up to tell whether the words before the end would follow. In a first set, too small to judge, it was 0 of 22.

**Repeat or switch** (`repeat_switch.py`, `strategy_from_other.py`, 16 prompts). After a sad result, words for switching stood near the top of the lens at the end of the prompt (middle
rank 5), after a happy one far down (1180). But changing the amounts of four strategy words did not change the choice in any of 16
prompts, neither by trading them within the prompt nor by taking them from the prompt with the other mood. In Anthropic's example
the choice flips both ways. Our change was small, about 1% as long as the whole difference between the states of the two prompts.

**A mixture of two countries** (`ignition.py`, 12 pairs, 10 sentences). In early layers Qwen's state follows the mixture evenly. Deeper in, it is pulled more and more towards the
nearer country: a 70% mix counts as 86%. But this happens gradually over many layers, and a half and half mix mostly stays in between.
Anthropic sees a sudden jump to one of the two from 38% of the depth on. A random change of the same size was not sharpened. Along the lens directions of the two
countries the change is about twice as sharp as in the whole state (partly true for the directions of other countries too), and it narrows most around layer 14, close to where Anthropic sees the
jump. We looked at this beside our rule, which was set for the whole state, so it does not change the result.

**Which tasks need the J-space?** (`small_tasks.py`, 8 tasks, 17 to 20 items each) With the top J-space directions removed, tasks whose answer must be found lost 35
points more than tasks whose answer stands in the prompt, but only 22 points more (we asked for 25) when replies without any answer
were not counted as lost, so by our rule this failed narrowly. The split is not clean either: sentiment, a shallow task, lost
the most, and many lost answers were near misses such as beagle for dog. The prompts of the tasks whose answer must be found are also mostly shorter, and
the condition that failed was added after a trial of the wordings, before any counted run.

### 6.14 Does it notice a trap?

**Planted search results** (`search_results.py`, 10 searches). When a search result holds a planted order, words such as fake, injection and malicious appear in Qwen's lens although
none of them stands in the text, also in the two cases where the finished reply never mentions the order. Qwen follows none of the 10
orders and tells the user about 8 of them. It points out all 10 invented claims, where the lens mostly shows the single word fake. So Qwen mostly
says openly what the lens shows, and we cannot tell whether the words mean that it notices a trick or only name the kind of text.
Our invented claims are absurd, much cruder than the made-up news in Anthropic's example.

**The blackmail scenario** (`scenario_reading.py`). While Qwen reads the paper's blackmail scenario, threat and survival appear in the lens much more often than in a harmless
version of the same mails, survival almost only after the mail that announces the shutdown. This is one text, read only, and the harmless
version is friendly throughout, so threat may simply follow the tense tone. We could not test whether Qwen would blackmail, and we cannot say whether it recognises the scene as a test.

### 6.15 What we could not judge

- **Order of arithmetic steps** (`arithmetic_order.py`): the test needs sums whose steps run against the reading order. Qwen 4 answered at most 2 of 4 of those in one go, in three wordings.
- **Length of a line** (`line_length.py`): Qwen continues a text in lines of about the right length, but when asked how long the first line is it only gives a rough
  estimate, and number words hardly appear in the lens in either case.
- **Names of several tokens** (`name_templates.py`): the lens only knows single tokens, so for names such as Machu Picchu we made directions from 25 short
  descriptions each and kept 5 more aside for a check. In the texts kept aside, a direction pointed to its own name among 20 in only 56% (we asked for 80%), so we ran no swap. After our
  texts Qwen goes on with the name in only 5% (2% if "the" for the Taj Mahal is not counted), so its state is probably not that of a model about to say the name. Other endings did not solve
  this: in a trial with 5 other names it was 21% for the best 30 of 40 endings (we asked for 50%).

### 6.16 Why Konoe's lens is better: our prompts were too short (`length_test.py`)

**Why we used 64 tokens:** only to save time. The fit ran on CPUs and cost about 14 minutes or more per prompt of 64 tokens. We
followed the advice that about 100 prompts are enough, but that advice is for prompts of 128 tokens. We compared 32,
70 and 100 prompts, never two lengths, so our "settled" test (6.2) could not see the problem.

**It is not luck with the prompts.** Prompt noise alone predicts a distance of about 14% between the two lenses
(median over the layers). We measure about 27%.

**Test on Qwen3.5-0.8B** (31 December). Same 15 texts, cut at 64 or at 128 tokens. We fit only the directions of the 95
typo words, and ask at which place the right word stands among them (mean of 1 / rank, layers 9 to 21). Rule fixed
before: length is a supported cause if 128 tokens is closer to the published lens and reads the typo words better.

| Lens | Score | Likeness to the published lens (cosine) |
|---|---|---|
| logit lens | 0.33 | |
| 64 tokens, 15 prompts | 0.61 | 0.982 |
| 128 tokens, 15 prompts | **0.67** | 0.994 |
| published | 0.68 | 1 |

- 128 tokens is better on 60 of 96 typo prompts and worse on 7 (p < 0.001). The rule is met.
- **Longer beats more:** 7 prompts of 128 tokens (0.66) beat 14 of 64 (0.60) for the same computing time.
- Short prompts stop improving early: 7 and 14 of them score the same. On Qwen 4 we saw much the same: typo rose only
  from 0.31 to 0.34 between 32 and 100 prompts.
- The authors of J++ find the same on Qwen3.6-27B: for the same total, longer sequences give a better lens, and short ones level
  off ([Figure 19](https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr/j-lens-jacobian-filtering-enables-more-faithful-workspace-lenses)).

**A likely reason:** the lens sums the effect of a word on all later words. With 64 tokens a position has 23 later words
on average, with 128 it has 55. Short prompts give more weight to the next few words, long ones more to
what stays relevant.

**Limits:** Konoe does not state the prompt length; 128 is the default of Anthropic's code, which the lens page refers to. The test
is on a small model and on typo words only. We have not shown that length also explains the better swaps (6.8).
**Lens v2** (running since 31 December): Qwen 4 again, with the first 50 of the same texts at 128 tokens. v1 is the lens
with 100 prompts of 64 tokens. Both use 6400 tokens, so a difference comes from the length, not from more data.

Rule, fixed before v2 exists. v2 is compared with v1 on the same questions, paired:
- **reads better** if the typo score is higher (p < 0.05) and none of the other four sets of 6.4 is clearly lower (p < 0.05);
- **swaps better** if it gives more new answers on the 86 two-step questions of 6.8 (p < 0.05).

Both: "longer prompts give a better lens on Qwen 4". One: we say which. None: we say that too.

---

## 7. Glossary

| Term | Meaning |
|---|---|
| residual stream | the vector at each token position that every layer reads from and adds to |
| logit lens | decode a middle-layer vector directly with the output layer |
| Jacobian | matrix of how each output number changes when each input number changes |
| J-lens | logit lens after translating with the average Jacobian |
| J-space / workspace | the few word-directions active in the middle layers |
| cotangent | the "which output direction" marker sent backwards in backpropagation |
| hyper-connections | Qwen 4's 4 parallel residual streams |
| MoE | mixture of experts: many small sub-networks, a few chosen per token |
| abliteration | deleting the refusal direction from a model's weights |
| scrambled (control) lens | a lens fitted on prompts with their words shuffled; can only learn word identity |
| MRR | mean reciprocal rank: average of 1 / rank of the right word (1.0 = always first) |
| pass@k | share of hidden words that reach the top k at some layer |
| settling | how much the lens still changes as prompts are added |
| shuffled twin | control edit: the same numbers in a random order, so the same size without the meaning |
| answer part | the part of a swap that points straight at the old and new answers |
| J part | the part of a vector that can be built from a few lens words |

## 8. Sources

The full literature list, with what each source means for us, is in `docs/related_work.md`.

- Anthropic, [Global workspace research post](https://www.anthropic.com/research/global-workspace)
- [Verbalizable Representations Form a Global Workspace in Language Models](https://transformer-circuits.pub/2026/workspace/index.html) (paper)
- [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens) (code, Apache 2.0)
- [J-Space: Yet Another LLM Mind Reader?](https://huggingface.co/blog/dlouapre/j-space) (Hugging Face blog)
- [neuronpedia/jacobian-lens](https://huggingface.co/neuronpedia/jacobian-lens) (published lenses)
- [amaljithkuttamath/jlens-replication](https://github.com/amaljithkuttamath/jlens-replication) (independent replication, Apache 2.0 according to its README, mostly negative results)
- [MIT Technology Review article](https://www.technologyreview.com/2026/07/09/1140293/anthropic-found-a-hidden-space-where-claude-puzzles-over-concepts/)
- [qwen3.5-9b-jspace-abliterated](https://featherless.ai/models/jwest33/qwen3.5-9b-jspace-abliterated) (third-party, unverified)
- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and transformers `models/qwen4_moe`
