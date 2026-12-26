# Japanese–Chinese Machine Translation with Confidence-Driven Simulated HITL Feedback

Reproduction package for the IEEE Access manuscript *"A Transformer-Enhanced Japanese–Chinese Machine Translation Framework Integrating Human-in-the-Loop Interaction and Corpus Augmentation"*.

> **Scope note.** This study is an application-oriented empirical combination of established techniques (mBART-50 multilingual pre-training, back-translation augmentation, and a confidence-driven human-in-the-loop feedback iteration). Because no real human annotators were available for post-editing, the post-editing step is **simulated with reference translations as an oracle proxy**. All reported human-effort curves and feedback gains are upper-bound simulations, not deployed human–machine results.

## Repository layout

```
.
├── config.py                 Global paths, language codes, seed (42)
├── requirements.txt          Python dependencies
├── scripts/                  Data preparation, back-translation, training, evaluation, summary
│   ├── step1_prepare_data.py
│   ├── step1_local_data.py
│   ├── step2_backtranslate.py
│   ├── step3_train.py
│   ├── step4_evaluate.py
│   ├── step5_summarize.py
│   ├── step_local_baselines.py
│   └── human_eval_tools.py
├── analyze_scores.py         Aggregate the five-rater human scores
├── compute_human_eval.py     Human-evaluation statistics
├── weighted_agreement.py     Weighted Fleiss' kappa / Krippendorff's alpha
├── autodl/                   One-click AutoDL GPU reproduction bundle
├── data/                     Tatoeba ja–zh_cn train/dev/test splits (CC BY 2.0 FR)
├── results/                  Per-system scores.json, hypotheses.txt, effort curves, stratified stats
└── results_summary.md        Final metrics matching the manuscript tables
```

## Data

The Japanese–Chinese parallel corpus is derived from the public **Tatoeba ja–zh_cn** dataset (v2021-08-07, CC BY 2.0 FR; https://github.com/Helsinki-NLP/Tatoeba-Challenge). The splits provided under `data/` contain 2,883 development and 2,482 test sentence pairs; training uses a fixed random subsample of 50,000 original pairs (seed 42) from the 200,000-pair pool, plus 21,443 back-translated synthetic pairs in augmented mode.

## Quick start

```bash
pip install -r requirements.txt
python scripts/step1_local_data.py      # build train/dev/test splits
python scripts/step2_backtranslate.py   # back-translation augmentation (zh->ja)
python scripts/step3_train.py --help    # train baselines and proposed framework
python scripts/step4_evaluate.py --help # character-level BLEU, chrF, COMET, confidence
python scripts/step5_summarize.py       # aggregate results
```

Pretrained models are loaded from Hugging Face (`facebook/mbart-large-50-many-to-many-mmt`, `google/mt5-small`, `Helsinki-NLP/opus-mt-tc-big-zh-ja`, `facebook/nllb-200-distilled-600M`, `facebook/m2m100-418M`, `Unbabel/wmt22-comet-da`). For regions with limited access to huggingface.co, set `HF_ENDPOINT=https://hf-mirror.com`.

## Key results (2,482-sentence test set)

| System | BLEU (char) | COMET | chrF |
|---|---:|---:|---:|
| mBART-50 (fine-tuned) | 23.07 | 0.8582 | 20.38 |
| mBART-50 + aug (w/o HITL) | 22.95 | 0.8684 | 20.34 |
| **Proposed (mBART + aug + HITL)** | **24.15** | **0.8756** | **21.27** |
| Transformer (scratch, converged) | 9.64 | 0.6289 | 10.39 |

Paired bootstrap (1,000 replicates) gives a 95% CI of [+0.42, +1.82] BLEU for the +1.08 gain over fine-tuned mBART-50 (p < 0.001). See `results_summary.md` for the full table and human-evaluation statistics.

## License

Code: MIT (see `LICENSE`). Corpus: Tatoeba ja–zh_cn under CC BY 2.0 FR. Pretrained models are subject to their respective Hugging Face licenses.

## Citation

If you use this code, please cite the corresponding IEEE Access paper and the preliminary work [1] (Y. Ma and Y. Qian, *ACM TALLIP*, 2023, doi: 10.1145/3610774).
