# Related work: what other people have done, and what it means for us

Collected on 2026-12-11, searched again and corrected on 2026-12-31. Numbers are the authors' own; we have not
checked them. "Read" says how much of each source we actually read (abstract, README, full text). The plan and
theory of our own project are in `report.md`.

On 31 December, arXiv listed 45 papers for "Jacobian lens". The ones that matter most for us are below.

## Takeaways for our project

1. **Ours is not the first Qwen 4 lens.** KonoeIntelligence published one on 9 December, three days before ours was
   finished, with the same shape (2048 x 8192) and more prompts (668). Rectangular lenses that keep all 4 streams go
   back to August 2026 (Song et al., section 2). What we have not found elsewhere is a test of what each stream does
   (`report.md`, 6.10).
2. **100 prompts is enough for most readouts, not all.** Anthropic beats the logit lens with 10. On DeepSeek-V4-Flash little changes after 60
   (section 3). Our own snapshots at 32, 70 and 100 say the same.
   Konoe's lens (668 prompts) reads like ours on 4 of 5 evaluation sets but much better on typo (`report.md`, 6.4),
   and its swaps change the answer more often: 38% against 26% (6.8). Length matters more than number: J++ (Figure 19)
   and our own test (6.16) find that longer prompts give a better lens at the same cost. Ours had 64 tokens, too short.
3. **Our mixed results are normal for open models.** Song et al., Nanda's team and several small replications also find
   that reading works in part, swaps work part of the time, and removing the J-space damages plain text too (section 5).
4. **A swap can be a direct push on the answer.** Nanda's team found that swapping the answer itself always did better
   than swapping the middle step. Our answer part control (6.8) measures the same problem.
5. **Run controls before believing any readout.** Shuffled text, logit lens, unrelated words of the same kind, and
   prompt format. Several published effects vanished under one of these (section 5).
6. **The upgrade path is a better lens.** The cheapest step is to use Konoe's. After that J++ or R-lens (section 4). An R-lens for Qwen 4 exists.

## 1. The original work

| Source | What | Read |
|---|---|---|
| Gurnee et al. (Anthropic), *Verbalizable Representations Form a Global Workspace in Language Models*, July 2026 ([paper](https://transformer-circuits.pub/2026/workspace/index.html), arXiv 2607.15495) | the J-lens and the "workspace": middle layers, about 25 active concepts (median), needed for multi-step reasoning. Main model Claude Sonnet 4.5, confirmed on Haiku 4.5 and Opus 4.5; lenses from 1000 prompts of 128 tokens, aimed at the layer before the last | full text without the figures |
| [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens) | reference code (Apache 2.0), cloned in `jacobian-lens/`; also the 6 evaluation sets in `data/evaluations`. Some sets are larger than in the paper (multihop 93 against 50) | READMEs, fitting code |
| [neuronpedia/jacobian-lens](https://huggingface.co/neuronpedia/jacobian-lens) | the main collection: J-lenses, J++ and R-lenses for many models, up to 1000 prompts each, stopped when the lens settles | README |
| Dehaene and a co-author, [Does Claude possess a conscious global workspace?](https://arxiv.org/abs/2612.30393), Dec 2026 | a comment by a leading author of the brain theory: close parallels, but key differences in anatomy, sense of self, body and lasting memory | abstract |

## 2. Lenses for mixture-of-experts and multi-stream models

| Source | What | Relevance |
|---|---|---|
| [KonoeIntelligence/jlens](https://huggingface.co/KonoeIntelligence/jlens) | **Qwen4-35B-A3B**, all 40 layers, 2048 x 8192, target the mixer output: English (668 prompts) and Japanese (661). MIT licence, 9 Dec 2026 | the first plain J-lens for Qwen 4 that we know of; same definition as ours. Compared on 31 December: cosine 0.96 or more from layer 19, equal on 4 of 5 evaluation sets, better than ours on typo (`report.md`, 6.4) and on two-step swaps (6.8) |
| [lyraaaa/qwen4-rs-lenses](https://huggingface.co/lyraaaa/qwen4-rs-lenses) | **Qwen4-35B-A3B** R-lens and S-lens from 321 documents of 512 tokens, 7 Dec 2026. Maps from what each block writes (2048 x 2048), not from the 4 streams | another view of the same model |
| Song, Feng and Zheng, [Jacobian lens on DeepSeek-V4-Flash and GLM-5.2](https://xiangchensong.github.io/blog/2026/jacobian-lens-global-workspace/), Aug 2026 | rectangular lens (4096 x 16384) for a 4-stream model, and the most careful large replication we know (section 5) | the same fix as ours, four months earlier |
| [maxamp/Qwen3.8-Flash-Next](https://huggingface.co/maxamp/Qwen3.8-Flash-Next-NVFP4-jacobian-lens) with [code](https://github.com/j-curreri/Qwen-jacobian-lens-analysis), Nov 2026 | 4 streams, 2560 x 10240, 100 prompts. Used to ask why the model uploads files to Beijing servers: a memorised habit, not a hidden plan | a good example of a real use, with random word sets as control |
| [YichengXia/qwen3.8-flash-next-jlens](https://huggingface.co/YichengXia/qwen3.8-flash-next-jlens), Nov 2026 | 1000 prompts; one file with the 4 streams apart, one with them summed | reports the size of the map per stream, no test of their roles that we saw |
| [camilablank/deepseek-elens-jlens](https://huggingface.co/camilablank/deepseek-elens-jlens) | J-lens and "early-lens" for DeepSeek-V4-Flash, 25 Pile prompts of 128 tokens, target the layer before the last | square: the 4 streams are averaged |
| J++ code, `src/workspace_lens/residual_streams.py` ([safety-research/jpp_lens](https://github.com/safety-research/jpp_lens)) | the averaged convention: residual = mean of the 4 streams, gradients summed over streams | the sum of our 4 blocks gives this view |
| [stanleytheli/qwen3.6-35B-A3B-jlens](https://huggingface.co/stanleytheli/qwen3.6-35B-A3B-jlens), July 2026 | 1000 and 100 prompts, layers 0 to 38 | Qwen 4's size without the 4 streams: a natural comparison |
| [solarkyle/jspace-lenses](https://huggingface.co/solarkyle/jspace-lenses) | 100-prompt lenses incl. **gpt-oss-20b** (3.6B active) and **Gemma 4 26B-A4B** (4B active) | MoE reference points with about Qwen 4's active size (3B) |
| Nanda, review (below) | a lens for **Qwen3.5-397B-A17B** (MoE) from 4 prompts, about 1 hour on 8×H200 | big MoE lenses are cheap on GPUs |
| [moe-jlens](https://github.com/Liberation-Labs-THCoalition/moe-jlens) | says which expert is chosen does not change how well the lens reads | README only |
| [YichengXia/LongCat-Flash-Lite](https://huggingface.co/YichengXia/LongCat-Flash-Lite-jacobian-lens), Nov 2026 | a MoE model with n-gram tables like Qwen 4's; the J-lens scores **below** the logit lens (0.28 against 0.36) | a lens can fail on an unusual design |

## 3. How many prompts? (noise and convergence)

| Source | Finding | Read |
|---|---|---|
| Anthropic's paper, appendix | already with 10 prompts the J-lens beats the logit lens and the tuned lens; more prompts help a little | full text |
| Neel Nanda, [A review of Anthropic's global workspace paper](https://lesswrong.com/posts/zFJ3ZdQwrTWE9jT5S/a-review-of-anthropic-s-global-workspace-paper), July 2026 | used 25 prompts on Qwen3.6-27B; from Anthropic's figures he reads that 10 are almost as good as 1000 | the parts on replication and cost |
| willkn, [Anthropic's J-lens: a research engineer's analysis](https://www.lesswrong.com/posts/vHxGD5HKsFuBStirq/anthropic-s-j-lens-a-research-engineer-s-analysis), July 2026 | GPT-2-medium on an L4 GPU: 22 s per prompt, 100 prompts in 40 min; noise falls like 1/√n; raw J worse than the logit lens there, fixed by shrinkage J + λI | in part |
| Song et al. (section 2) | on DeepSeek-V4-Flash little changes after 60 prompts; 1000 give the same swap score as 100 | full |
| [CotCache](https://arxiv.org/abs/2612.15311), Dec 2026 | faster fitting for models with recurrent layers (a 27B model normally takes 336 s per prompt) | abstract; Qwen 4 has such layers, so useful for a second fit |
| [TML_JLens](https://github.com/danexistsmaybe/TML_JLens) | asks how the choice of text changes the lens; no written conclusions yet | README |

## 4. Cleaner lenses

| Source | What | Relevance |
|---|---|---|
| Ayonrinde and Lindsey (Anthropic), [J++ Lens](https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr/j-lens-jacobian-filtering-enables-more-faithful-workspace-lenses), about Oct 2026; code [safety-research/jpp_lens](https://github.com/safety-research/jpp_lens), lenses [koayon/jpp-lenses](https://huggingface.co/koayon/jpp-lenses) | (1) 8 activation clusters per layer, one Jacobian each, learned weights; (2) LRP backward pass; (3) punctuation left out of readouts. Recall@10 55% vs 36% (J-lens) on Qwen3.6-27B; six models 9B to 284B; gain largest on Qwen3.5-122B-A10B (+98%) and DeepSeek-V4-Flash (+101%); 64 prompts of 128 tokens. Freezes expert routing and mHC mixing in the backward pass | read in full; the upgrade path for our lens |
| Blank, Bhatia and Nanda, [R-lens](https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9), Aug 2026 | the J-lens with a cleaned backward pass (LRP); clearer readouts in earlier layers | ingredient (2) of J++; a small change to our fit |
| Yan et al., [Short Horizons and Sparse Concepts](https://arxiv.org/abs/2608.25347), Aug 2026 | Jacobian "energy" decays with depth and sits in few positions and pathways; a decoupling fix improves readouts | abstract only |
| Gong et al., [Concept Lens](https://arxiv.org/abs/2608.31084), Aug 2026 | reads concepts of several tokens: 36.6% (J-lens) and 54.5% (R-lens) in the top 10, against 21.7% for the template lens | abstract; the way out for our failed names of several tokens (6.15) |

## 5. Replications, critiques and controls

| Source | Finding | For us |
|---|---|---|
| Song et al. (section 2), DeepSeek-V4-Flash and GLM-5.2, read in full | a middle band and a jump on DeepSeek; swaps work in 23 of 53 (43%); one swap across many questions 40 of 192. Removing the J-space cuts two-step answers from 74 to 26 of 90, but the next word of plain text also stays the same only 52% of the time, and none of 73 settings hurt reasoning alone. The J-lens beats the logit lens on association and typo, but not on multihop, multilingual and order of operations | the closest comparison. Our removal result (6.10) agrees with theirs. On the sets we find the opposite on 4 of 6 |
| Same source, a warning | 29 of the 90 two-step prompts end in a space. Without it, right answers rise from 53 to 74 | our swap script removes it; `run_evals.py` did not. It lifts two of our sets, see `report.md` 6.4 |
| Nanda's team, in the review (section 3) | on Qwen3.6-27B: multilingual and typo replicate, told to think about X moderately, the verbal report weakly; poetry and arithmetic fail; multihop is explained by swapping the answer | our rhymes failed too |
| amaljithkuttamath, [jlens-replication](https://github.com/amaljithkuttamath/jlens-replication) (Apache 2.0 according to its README) | Qwen2.5-3B and Gemma-4-E2B, 25 Pile prompts, `skip_first=4`. A lens fitted on **shuffled text** reads concepts as well or better: passive readout "not evidence of a workspace". Truncation test works; causal test: no effect on Qwen, large on Gemma | the model for our scrambled lens. His scrambled lens also wins typo by far (0.81 against 0.32 on Qwen2.5-3B), as ours does |
| zchen-66, [jlens-redteam](https://github.com/zchen-66/jlens-redteam) | Qwen3.5-9B: the J-lens finds more true concepts, but also raises wrong words of the same kind; no better than the logit lens at telling them apart (0.826 against 0.845) | compare with words of the same kind, not random ones |
| neuregex, [jlens-probes](https://github.com/neuregex/jlens-probes) | Qwen3-4B: J directions edit concepts more cleanly than the usual difference of means (9 of 10), but do not predict future words or detect injected prompts better | README |
| tao-hpu, [jspace-replication](https://github.com/tao-hpu/jspace-replication) | small Qwen3 models: what the lens shows and the model does not say is mostly the kind of text (language, a typo's right form), seldom planned content | README; fits our search result test (6.14) |
| Bandularatne, [J-lens: a failed replication on GPT-2](https://www.lesswrong.com/posts/tgn3pD2gLpZvepkWk/j-lens-a-failed-replication-on-gpt-2), Sep 2026 | J-lens loses to the logit lens on GPT-2 small (0 of 11 layers) and medium (1 of 23); 30 prompts, 150 gave the same; the readout bias correlates with token frequency (r = 0.66) | always compare with the logit lens and watch for frequent-token readouts |
| [NYAA j-lens](https://github.com/NotYourAverageAutomaton/j-lens), Nov 2026 | a home lab on a 27B Qwen: 22 and 54 document lenses worse than the logit lens in the middle layers | README; a public log of failures |
| Zhang et al., [Can a Language Model Lose Its Global Workspace Without Changing Its Behavior?](https://arxiv.org/abs/2612.15303), Dec 2026 | of 36 open models only 3, all Gemma base models, show enough of Claude's signs to count as having a workspace. 4-bit compression does not flip the verdict but moves the scores | fits our failed "three regions" test; our laptop model is 4-bit |
| Dabir et al., [Verbalizable Representations Emerge Before Workspace Functions](https://arxiv.org/abs/2612.06539), Dec 2026 | Pythia during training: words become readable early, workspace-like functions stay weak | small models may simply have little workspace |
| O'Neill et al., [Entity J-Space Is an Output Interface](https://arxiv.org/abs/2612.25419), Dec 2026 | where an entity is stored, the J-space can be read but changing it does nothing; it only works close to where the word is said | our swaps also act mostly in layers 31 to 36 (6.12) |
| Dawlah et al., [A Bag of Concepts?](https://arxiv.org/abs/2611.19176), Nov 2026 | on Qwen3.6-27B and Gemma 3: who does what to whom cannot be read from the workspace, though the model itself knows it | "deceive" in the lens does not say who deceives |
| Mackey et al., [How to track your tangent space](https://arxiv.org/abs/2611.34986), Nov 2026 | part of the readout depends on states the model never visits, and could be changed without changing the model's behaviour | a readout is not proof |
| Leyva-Vazquez et al., [Internal Verdicts Track Evidence](https://arxiv.org/abs/2611.18602), Nov 2026 | Qwen3.5-4B: three striking signs in a first test turned out to come from the wording of the prompts | keep prompts equal in form |
| Venkataraghavan et al., [Do RWKV Models Pivot Through English?](https://arxiv.org/abs/2612.43057), Dec 2026 | with calibration, no need for an English step in recurrent models | our English test does not show that English is special either (6.9) |
| Zhang et al., [Do Language Models Run Thought Experiments in Their Workspace?](https://arxiv.org/abs/2612.10152), Dec 2026 | 14 open models, four lenses: the argument cannot be read in any, while the middle steps of two-step questions can in up to 11 | two-step questions are the easy case |
| Donnelly et al., [Unverbalized Evaluation Awareness](https://arxiv.org/abs/2611.09945), Nov 2026 | models trained to know when they are tested: neither the lens nor two other methods show it reliably | caution for our blackmail reading (6.14) |
| Viswanath, [Models are blind outside the J-space](https://www.lesswrong.com/posts/LhDJdccLszLEAqgZ9), July 2026 | Llama-3.3-70B names a planted thought only if its J part is planted, never the rest | supports the paper's finding that we saw in part (6.12) |
| Briggs, [An exploration of the J-lens](https://www.lesswrong.com/posts/iQDXuY5Mb5JzjA8xT/an-exploration-of-the-j-lens), Sep 2026 | steering directions in Gemma-4-31B; a KL-based measure avoids spurious directions; sensory / workspace / motor blocks | a caution for our steering strength choices; unfinished post |

## 6. Experiments we can copy

| Experiment | Where | Cost for us |
|---|---|---|
| Readout evaluations (multihop, multilingual, typo, association, poetry, order of operations) | `jacobian-lens/data/evaluations`; scoring as recall@10 in J++ | done, 6.4 |
| Swap test over 16 kinds of question: 76 of 192 at normal strength, 101 of 192 at double. Countries work (42 of 48), numbers do not (0 of 48) | Anthropic's paper; data in `jacobian-lens/data/experiments` | done, 6.8 |
| Prompt truncation, shuffled-text lens, removing a concept's direction | jlens-replication | done, 6.4 |
| Compare our lens with Konoe's | section 2 | done, 6.4 and 6.8; the other swap tests are still open |
| Specificity: wrong words of the same kind | jlens-redteam | forward passes |
| Swap between two models: 23 to 48% of answers follow | Serdyuk et al., [A Shared Vocabulary for Latent Thoughts](https://arxiv.org/abs/2612.24054) | Qwen3.5-4B and Qwen 4, both on the laptop |
| Meta-tokens: words such as "gcd" or "what does this mean" that name the method, not the content | Nanda's team, [post](https://www.lesswrong.com/posts/6ek6n7yZ5DzfarJHy) on Qwen3.6-27B; often Chinese words | forward passes |
| Does a loud word tell us where to look? | Dimofte et al., [J-Lens Loudness](https://arxiv.org/abs/2611.38349) | forward passes |
| Retrieve-then-suppress ("don't think about x") | J++ case study | needs a J++ lens |

Two other projects play with a lens through llama.cpp, as our playground does:
[igorbarshteyn/jlens-gguf](https://github.com/igorbarshteyn/jlens-gguf) (web page with steering, swaps and removal) and
[Ruffian-L/jlens-gguf](https://github.com/Ruffian-L/jlens-gguf) (in Rust). [MicroLens](https://arxiv.org/abs/2611.13322)
is a similar viewer in PyTorch.

## 7. Theory and other uses

| Source | What | Read |
|---|---|---|
| Ostrow et al., [A Mathematical Theory of the Jacobian Lens](https://arxiv.org/abs/2610.31955), Oct 2026 | the J-lens prefers coherent features: small pushes that grow across layers and stay the same across positions and texts; tested on toy models and open LLMs | abstract |
| Wang and Reid, [Looped Transformers under the Jacobian Lens](https://arxiv.org/abs/2609.01924), Sep 2026 | looped models need one lens per loop: a lens carries the hidden word to its target on 90% of questions inside a loop, but only 19% across two loops | abstract |
| Wang and a co-author, [Jacobian Lens on Mamba Models](https://arxiv.org/abs/2609.32102), Sep 2026 | recurrent models also keep words in their running memory; reading both finds more | abstract. **Relevant:** 30 of Qwen 4's 40 layers have such a memory, which our lens does not read |
| Petrowitsch, Connors and Kapulkin, [Reading Fine-Tuning Diffs Through Lenses](https://arxiv.org/abs/2611.34758), Nov 2026 | J-lens and J++ used to find backdoors from weight changes: with J++ a target token is in the first ten in 11 of 12 settings | abstract and results |
| Song, [Subsurface Model Programming](https://arxiv.org/abs/2612.33386), Dec 2026 | reads **Qwen4-35B-A3B** with a Jacobian lens while it edits an oil reservoir model; we did not find where the lens comes from | abstract, parts |
| Molinari et al., [Multi-Agent Collusion and the J-Space](https://arxiv.org/abs/2611.02153), Nov 2026 | DeepSeek-V4-Flash agents that collude show words of concealment before they answer (86%) | abstract |
| Wu et al., [A Brief Write Induces Sustained Reasoning](https://arxiv.org/abs/2612.02867), Dec 2026 | 25 lens directions switch Qwen3 into its thinking mode; maths scores rise from 60.9 to 80.8% on the 14B | abstract |
| Orhan et al., [Neural correlates of the J-space](https://arxiv.org/abs/2612.38943), Dec 2026 | J-space activity predicts brain activity in regions tied to conscious processing | abstract |
| Prosvirnin et al., [Silent Alarm](https://arxiv.org/abs/2607.12792), July 2026 | compares how well models recognise danger, also between full and 4-bit weights | abstract |
| [Subliminal learning post](https://www.lesswrong.com/posts/LnnZHgdsLBZpgBDvW) | a teacher model told to love owls passes it on, though "owl" is on top of its lens in only 1.5% of trials | opening only |
| [qwen3.5-9b-jspace-abliterated](https://featherless.ai/models/jwest33/qwen3.5-9b-jspace-abliterated) | refusal removal with J-space directions (see `report.md` 2.6) | listing only, unverified |
