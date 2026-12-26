# Aggregated Results (matching the manuscript)

All numbers are measured on the 2,482-sentence Tatoeba ja–zh_cn test set. BLEU is character-level (`sacrebleu.corpus_bleu(..., tokenize="char")`); chrF uses sacrebleu defaults; COMET uses `Unbabel/wmt22-comet-da`.

## Table IV — Main comparison

| System | BLEU | COMET | chrF | Adequacy (1–5) | Readability (1–5) |
|---|---:|---:|---:|---:|---:|
| RNN [1] (prior, 300 sent.) | 6.55 | N/A | N/A | 87.28% | 89.22% |
| HCI-Enhancement [1] (prior) | 8.59 | N/A | N/A | 91.53% | 93.32% |
| RNN (from scratch, reproduced) | 0.11 | 0.4142 | 1.72 | N/A | N/A |
| Transformer (scratch, converged) | 9.64 | 0.6289 | 10.39 | N/A | N/A |
| mBART-50 (fine-tuned) | 23.07 | 0.8582 | 20.38 | 3.27 | 4.32 |
| mT5-small (fine-tuned) | 0.01 | 0.3132 | 0.78 | N/A | N/A |
| NLLB-200 (zero-shot) | 18.92 | 0.8512 | 16.81 | N/A | N/A |
| M2M100 (zero-shot) | 22.75 | 0.8562 | 20.18 | N/A | N/A |
| mBART-50 + aug (w/o HITL) | 22.95 | 0.8684 | 20.34 | N/A | N/A |
| **Proposed (mBART + aug + HITL, Ours)** | **24.15** | **0.8756** | **21.27** | **3.50** | **4.32** |

Prior-work rows are quoted from [1] under a different protocol and are not directly comparable with the extended-run rows.

## Table V — Ablation

| Variant | BLEU | COMET | HITL feedback |
|---|---:|---:|---:|
| Full framework (mBART + aug + HITL) | 24.15 | 0.8756 | 40.0% |
| w/o multilingual pre-training (converged Transformer, scratch) | 9.64 | 0.6289 | — |
| w/o corpus augmentation (mBART only) | 23.07 | 0.8582 | — |
| w/o HITL feedback loop (mBART + aug) | 22.95 | 0.8684 | — |

## Table VI — Sentence-length stratified (BLEU / chrF)

| System | Short BLEU | Medium BLEU | Long BLEU | Short chrF | Medium chrF | Long chrF |
|---|---:|---:|---:|---:|---:|---:|
| RNN (from scratch) | 0.19 | 0.17 | 0.12 | 1.90 | 1.76 | 1.61 |
| Transformer (scratch, converged) | 14.76 | 10.25 | 6.62 | 14.13 | 10.93 | 8.20 |
| mBART-50 (fine-tuned) | 29.18 | 24.23 | 19.42 | 25.08 | 21.29 | 17.73 |
| mBART-50 + aug (w/o HITL) | 28.06 | 24.50 | 19.44 | 24.25 | 21.52 | 17.82 |
| Proposed (mBART + aug + HITL) | 29.85 | 26.65 | 19.70 | 25.85 | 23.23 | 18.01 |

## Statistical tests

- Paired bootstrap over 2,482 test sentences (1,000 replicates): +1.08 BLEU, 95% CI [+0.42, +1.82], p < 0.001.
- Human adequacy (five raters, 150-sentence confidence-stratified sample): 3.27 → 3.50, paired t = 4.74, df = 149, p < 0.0001, 95% CI [+0.14, +0.33], Cohen's dz = 0.39.
- Human readability: 4.32 vs. 4.32, p = 0.89.
- Agreement: unweighted Fleiss' κ = 0.41–0.49; quadratic weighted κ = 0.79 (adequacy), 0.59–0.62 (readability).

> The HITL post-editing and the quality–effort curve are oracle simulations using reference translations; real human post-editing is expected to yield lower practical gains.
