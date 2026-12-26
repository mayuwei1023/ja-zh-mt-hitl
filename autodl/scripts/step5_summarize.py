# -*- coding: utf-8 -*-
"""STEP 5: Aggregate all results/ into the paper's Table I / II / III (Markdown + CSV).

Run:
    python scripts/step5_summarize.py

Prints and writes results/summary_tables.md and results/table2_main.csv.
Any metric not computed stays as "[TBD]" so no number is ever fabricated.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C


def get(model):
    p = C.RESULTS / model / "scores.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def fmt(d, key, suffix=""):
    v = d.get(key)
    return "[TBD]" if v is None else f"{v}{suffix}"


def main():
    corpus = json.loads((C.DATA / "corpus_stats.json").read_text(encoding="utf-8")) \
        if (C.DATA / "corpus_stats.json").exists() else {}
    aug = json.loads((C.DATA / "augmentation_stats.json").read_text(encoding="utf-8")) \
        if (C.DATA / "augmentation_stats.json").exists() else {}

    lines = []
    lines.append("# Auto-generated summary tables (fill [TBD] with real runs)\n")

    lines.append("## Table I. Corpus statistics\n")
    lines.append("| Subset | Sentences | Source / Description |")
    lines.append("|---|---:|---|")
    lines.append(f"| Train (original) | {corpus.get('train_original','[TBD]')} | {corpus.get('source','Tatoeba ja-cmn')} |")
    lines.append(f"| Train (augmented) | {aug.get('train_augmented_total','[TBD]')} | +{aug.get('synthetic_backtranslated','[TBD]')} back-translated pairs |")
    lines.append(f"| Development | {corpus.get('dev','[TBD]')} | held out for threshold / hparams |")
    lines.append(f"| Test | {corpus.get('test','[TBD]')} | held-out evaluation |")
    lines.append("")

    # Main comparison: prior-work rows use ONLY their own reported values;
    # newly measured rows read from results/<folder>/scores.json.
    # (tuple: display_name, results_folder_or_None, fixed_prior_dict)
    order = [
        ("RNN [1] (prior, 300 sent.)", None,
         {"BLEU": "6.55", "COMET": "[TBD]", "chrF": "[TBD]", "Precision": "87.28%", "Readability": "89.22%"}),
        ("HCI-Enhancement [1] (prior)", None,
         {"BLEU": "8.59", "COMET": "[TBD]", "chrF": "[TBD]", "Precision": "91.53%", "Readability": "93.32%"}),
        ("RNN (reproduced, Tatoeba)", "rnn", {}),
        ("Transformer (scratch)", "transformer", {}),
        ("Transformer (+augmentation)", "transformer_aug", {}),
        ("mBART-50 (fine-tuned)", "mbart_mmt", {}),
        ("mT5 (fine-tuned)", "mt5_small", {}),
        ("mBART-50 (+augmentation, w/o HITL)", "mbart_mmt_aug", {}),
        ("Proposed (mBART + aug + HITL, Ours)", "mbart_mmt_aug_hitl", {}),
    ]
    lines.append("## Table II. Main comparison\n")
    lines.append("| System | BLEU | COMET | chrF | Precision | Readability |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    csv_rows = []
    for name, folder, prior in order:
        if prior:  # prior-work row: never mix in newly measured metrics
            bleu, comet, chrf = prior["BLEU"], prior["COMET"], prior["chrF"]
            prec, read = prior["Precision"], prior["Readability"]
        else:
            d = get(folder)
            bleu, comet, chrf = fmt(d, "BLEU"), fmt(d, "COMET"), fmt(d, "chrF")
            prec, read = "[TBD]", "[TBD]"
        lines.append(f"| {name} | {bleu} | {comet} | {chrf} | {prec} | {read} |")
        csv_rows.append([name, bleu, comet, chrf, prec, read])
    lines.append("")
    lines.append("> Note: BLEU here is character-level (`--tokenize char`) and is NOT directly "
                 "comparable with the prior-work BLEU reported in [1] unless the same tokenization "
                 "and test set are used. Verify口径 before copying into the manuscript.\n")

    lines.append("## Table III. Ablation study\n")
    lines.append("| Variant | BLEU | COMET | Human effort (% routed) |")
    lines.append("|---|---:|---:|---:|")
    abl = [
        ("Full framework (mBART + aug + HITL)", "mbart_mmt_aug_hitl"),
        ("w/o HITL feedback loop (mBART + aug)", "mbart_mmt_aug"),
        ("w/o corpus augmentation (mBART only)", "mbart_mmt"),
        ("w/o multilingual pre-training (Transformer + aug)", "transformer_aug"),
    ]
    for name, folder in abl:
        d = get(folder)
        # For the HITL run, report the ACTUAL fraction routed to simulated
        # post-editing at the calibrated tau (from train_meta.json).
        meta_p = C.RUNS / folder / "train_meta.json"
        effort = fmt(d, "pct_routed_to_hitl", "%")
        if meta_p.exists():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if meta.get("hitl") and meta.get("routed_count") and meta.get("pool_size"):
                effort = f"{100.0 * meta['routed_count'] / meta['pool_size']:.1f}%"
        lines.append(f"| {name} | {fmt(d,'BLEU')} | {fmt(d,'COMET')} | {effort} |")
    lines.append("")
    lines.append("> Human effort for the full framework is the actual share of dev interaction-pool "
                 "segments routed to simulated post-editing at the calibrated tau (see "
                 "runs/mbart_mmt_aug_hitl/hitl_routing.csv); other rows use the default-tau "
                 "evaluation statistic. Precision and Readability are NOT produced by any script: "
                 "they require the human annotation protocol (fill human_eval.csv first, then "
                 "compute means and inter-annotator agreement).\n")

    out_md = C.RESULTS / "summary_tables.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    with (C.RESULTS / "table2_main.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["System", "BLEU", "COMET", "chrF", "Precision", "Readability"])
        w.writerows(csv_rows)
    print("\n".join(lines))
    print("Wrote", out_md)


if __name__ == "__main__":
    main()
