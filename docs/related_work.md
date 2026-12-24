# Related work: what other people have done, and what it means for us

Collected on 2026-12-11. Numbers are the authors' own; we have not checked them. "Read"
says how much of each source we actually read (abstract, README, full text). The plan and
theory of our own project are in `report.md`.

## Takeaways for our project

1. **Qwen 4 has no published lens, and nobody has published a per-stream analysis.** A
   multi-stream model (DeepSeek-V4-Flash, 4 streams) has been lensed, but by averaging the
   4 streams into one vector (section 2). Our lens keeps all 4 blocks, so the per-stream
   question is still ours to answer. "First lens of a multi-stream model" is not.
2. **100 prompts is plenty.** Neel Nanda reports 10 prompts are "almost as good" as 1000,
   and lensed Qwen3.5-397B-A17B (MoE) with 4 prompts; a GPT-2 study found noise falls like
   1/√n (section 3). Our n32, n64, n100 snapshots let us measure this for Qwen 4.
3. **Plain J-lenses are noisy, most of all on MoE models.** The J++ lens roughly doubled the
   readout score on the two MoE models it tested (section 4). Our 8192-wide Jacobians may
   be noisier still. A J++ style fit is the natural upgrade once the basic lens works.
4. **Run controls before believing any readout.** A shuffled-text lens matched the real one
   in one replication, and the J-lens lost to the plain logit lens on GPT-2 (section 5).
   Cheapest first controls for us: shuffled-text lens on Qwen3.5-0.8B (laptop), logit lens
   baseline, and the prompt-truncation test on Qwen 4.
5. **Ready-made experiments exist** (section 6): Anthropic's evaluation sets, the swap test
   (76 of 192 in Anthropic's paper), truncation, causal ablation, J++'s suppression case study.

## 1. The original work

| Source | What | Read |
|---|---|---|
| Gurnee et al. (Anthropic), *Verbalizable Representations Form a Global Workspace in Language Models*, July 2026 ([paper](https://transformer-circuits.pub/2026/workspace/index.html), arXiv 2607.15495) | the J-lens and the "workspace": middle layers, about 25 active concepts, needed for multi-step reasoning. Main model Claude Sonnet 4.5, confirmed on Haiku 4.5 and Opus 4.5; lenses from 1000 prompts of 128 tokens | most of the page |
| [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens) | reference code (Apache 2.0), cloned in `jacobian-lens/`; also the 6 evaluation sets in `data/evaluations` | full README, fitting code |
| [neuronpedia/jacobian-lens](https://huggingface.co/neuronpedia/jacobian-lens) | official lenses: Qwen3.5 0.8B to 27B, Qwen3.6-27B, many more | listing |

## 2. Lenses for mixture-of-experts and multi-stream models

| Source | What | Relevance |
|---|---|---|
| [camilablank/deepseek-elens-jlens](https://huggingface.co/camilablank/deepseek-elens-jlens) | J-lens and "early-lens" for **DeepSeek-V4-Flash** (~280B MoE, 4 mHC streams), 25 Pile prompts of 128 tokens, target the penultimate layer | the only multi-stream lens we found |
| J++ code, `src/workspace_lens/residual_streams.py` ([safety-research/jpp_lens](https://github.com/safety-research/jpp_lens)) | the convention of the published DeepSeek-V4 lenses: lens residual = **mean of the 4 streams** at source and target; gradients **summed over streams** | so they are square and per-stream blind; the sum of our 4 blocks gives their view |
| [solarkyle/jspace-lenses](https://huggingface.co/solarkyle/jspace-lenses) | 100-prompt lenses incl. **gpt-oss-20b** (MoE, 3.6B active) and **Gemma 4 26B-A4B** (MoE, 4B active) | MoE reference points with about Qwen 4's active size (3B) |
| Nanda, review (below) | a lens for **Qwen3.5-397B-A17B** (MoE) from 4 prompts, about 1 hour on 8×H200 | big MoE lenses work and are cheap on GPUs |

## 3. How many prompts? (noise and convergence)

| Source | Finding | Read |
|---|---|---|
| Neel Nanda, [A review of Anthropic's global workspace paper](https://lesswrong.com/posts/zFJ3ZdQwrTWE9jT5S/a-review-of-anthropic-s-global-workspace-paper), July 2026 | replicated the core claims on Qwen3.6-27B with 25 prompts; n=10 "almost as good" as 1000; verbal-report test weak but positive | partly a summary |
| willkn, [Anthropic's J-lens: a research engineer's analysis](https://www.lesswrong.com/posts/vHxGD5HKsFuBStirq/anthropic-s-j-lens-a-research-engineer-s-analysis), July 2026 | GPT-2-medium on an L4 GPU: 22 s per prompt, 100 prompts in 40 min; noise falls like 1/√n; raw J worse than the logit lens there, fixed by shrinkage J + λI | summary |
| [jacobian-lens README](https://github.com/anthropics/jacobian-lens) | "~100 prompts is usable"; quality saturates quickly | full |

For us: our 100 prompts of 64 tokens should be enough; comparing snapshots n32/n64/n100
measures our own convergence.

## 4. Less noisy lenses

| Source | What | Relevance |
|---|---|---|
| Ayonrinde and Lindsey (Anthropic), [J++ Lens](https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr/j-lens-jacobian-filtering-enables-more-faithful-workspace-lenses), about Oct 2026; code [safety-research/jpp_lens](https://github.com/safety-research/jpp_lens), lenses [koayon/jpp-lenses](https://huggingface.co/koayon/jpp-lenses) | (1) 8 activation clusters per layer, one Jacobian each, learned weights; (2) LRP backward pass; (3) punctuation left out of readouts. Recall@10 55% vs 36% (J-lens) on Qwen3.6-27B; six models 9B to 284B; gain largest on Qwen3.5-122B-A10B (+98%) and DeepSeek-V4-Flash (+101%); 64 prompts of 128 tokens, H200s. Freezes expert routing and mHC mixing in the backward pass | read in full; the upgrade path for our lens |
| R-Lens (Blank, Bhatia and Nanda 2026, cited by J++) | LRP backward pass with stop-gradients through norms and gated MLPs | ingredient (2) of J++; source not read |
| Yan et al., [Short Horizons and Sparse Concepts](https://arxiv.org/abs/2608.25347), Aug 2026 | Jacobian "energy" decays with depth and sits in few positions and pathways; a decoupling fix improves readouts | abstract only |

## 5. Critiques and controls

| Source | Finding | Relevance |
|---|---|---|
| amaljithkuttamath, [jlens-replication](https://github.com/amaljithkuttamath/jlens-replication) (Apache 2.0) | Qwen2.5-3B and Gemma-4-E2B, 25 Pile prompts, `skip_first=4`. A lens fitted on **shuffled text** reads concepts as well or better: passive readout "not evidence of a workspace". Truncation test works; causal ablation: no effect on Qwen, large on Gemma | the shuffled-text control is the most important test for us; README read |
| Bandularatne, [J-lens: a failed replication on GPT-2](https://www.lesswrong.com/posts/tgn3pD2gLpZvepkWk/j-lens-a-failed-replication-on-gpt-2), Sep 2026 | J-lens loses to the logit lens on GPT-2 small (0 of 11 layers) and medium (1 of 23); 30 prompts, 150 gave the same; the readout bias correlates with token frequency (r = 0.66) | always compare with the logit lens and watch for frequent-token readouts |
| Briggs, [An exploration of the J-lens](https://www.lesswrong.com/posts/iQDXuY5Mb5JzjA8xT/an-exploration-of-the-j-lens), Sep 2026 | steering directions in Gemma-4-31B; a KL-based measure avoids spurious directions; sensory / workspace / motor blocks | a caution for our steering strength choices; unfinished post |

## 6. Experiments we can copy

| Experiment | Where | Cost for us |
|---|---|---|
| Readout evaluations (multihop, multilingual, typo, association, poetry, order of operations) | `jacobian-lens/data/evaluations`; scoring as recall@10 in J++ | forward passes only |
| Swap test (France to China etc.): 76 of 192 at normal strength, 101 of 192 at double | Anthropic's paper; quoted by Louapre, [J-Space: Yet Another LLM Mind Reader?](https://huggingface.co/blog/dlouapre/j-space), July 2026; data in `jacobian-lens/data/experiments` | forward passes; per-stream version is our own |
| Prompt truncation (concept vanishes when its word is cut) | jlens-replication | forward passes |
| Shuffled-text lens | jlens-replication | a second fit: laptop with Qwen3.5-0.8B |
| Causal ablation of a concept direction in the middle layers | jlens-replication, the paper | forward passes |
| Retrieve-then-suppress ("don't think about x") | J++ case study | forward passes |

## 7. Theory and other uses

| Source | What | Read |
|---|---|---|
| Ostrow, Qian, Liu and Fiete, [A Mathematical Theory of the Jacobian Lens](https://arxiv.org/abs/2610.31955), Oct 2026 | the J-lens prefers coherent, slowly changing features; tested on toy models | abstract |
| Wang and Reid, [Looped Transformers under the Jacobian Lens](https://arxiv.org/abs/2609.01924), Sep 2026 | looped models need one lens per loop; a single lens fails on 90% of questions inside a loop | abstract |
| Petrowitsch, Connors and Kapulkin, [Reading Fine-Tuning Diffs Through Lenses](https://arxiv.org/abs/2611.34758), Nov 2026 | J-lens and J++ used to find backdoors from weight changes: J++ names the backdoor token in 11 of 12 settings | abstract |
| [qwen3.5-9b-jspace-abliterated](https://featherless.ai/models/jwest33/qwen3.5-9b-jspace-abliterated) | refusal removal with J-space directions (see `report.md` 2.6) | listing only, unverified |
