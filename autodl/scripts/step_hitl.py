# -*- coding: utf-8 -*-
"""Confidence-driven Human-in-the-Loop (HITL) feedback iteration.

This script implements the paper's confidence-driven HITL feedback loop:
  1. Take a trained seq2seq checkpoint (e.g. runs/mbart_mmt_aug).
  2. Run inference on an interaction pool (dev split, unseen during training)
     and compute sequence confidence C(s) for each source sentence (Eq. 3).
  3. Route low-confidence segments C(s) < tau to "human post-editing".
     IMPORTANT: without real human annotators, the reference translation is
     used as an ORACLE / SIMULATED post-editing proxy. This is honest and
     reproducible, and MUST be disclosed as simulated post-editing in the
     paper and report (not claimed as real human annotation).
  4. Feed the post-edited (source, reference) pairs back into training with
     higher weight, and continue fine-tuning at a smaller learning rate.
  5. Save to runs/<base>_hitl with metadata (tau, routed count, feedback size).

Run:
    python scripts/step_hitl.py --base mbart_mmt_aug --epochs 2 --tau-quantile 0.4
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import config as C
from step4_evaluate import load_generator

random.seed(C.SEED)


def read_lines(p):
    return [l.strip() for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="trained run folder name under runs/")
    ap.add_argument("--out", default="", help="output run name (default: <base>_hitl)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--tau-quantile", type=float, default=0.40,
                    help="route the lowest-Q fraction of dev sentences to simulated post-editing")
    ap.add_argument("--feedback-repeat", type=int, default=3,
                    help="upsampling weight for post-edited feedback pairs")
    ap.add_argument("--orig-sample", type=int, default=50000,
                    help="number of original augmented training pairs to mix with feedback")
    args = ap.parse_args()

    import torch
    from transformers import (
        AutoTokenizer, AutoModelForSeq2SeqLM, MBart50TokenizerFast,
        Trainer, TrainingArguments,
    )

    base_dir = C.RUNS / args.base
    out_name = args.out or (args.base + "_hitl")
    out_dir = C.RUNS / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((base_dir / "train_meta.json").read_text(encoding="utf-8"))
    kind = meta["model"]

    # ---- 1. Confidence scoring on the interaction pool (dev) ----
    ja_pool, zh_pool = read_lines(C.DATA / "dev.ja"), read_lines(C.DATA / "dev.zh")
    generate, backend = load_generator(base_dir)
    print(f"[HITL] Scoring {len(ja_pool)} interaction-pool sentences with {args.base} ...", flush=True)
    hyp, confs = generate(ja_pool, batch_size=args.batch_size)

    # tau from quantile of confidence distribution (calibrated on dev, Eq. 4)
    sorted_c = sorted(confs)
    tau = sorted_c[max(0, min(len(sorted_c) - 1, int(args.tau_quantile * len(sorted_c))))]
    routed = [c < tau for c in confs]
    n_routed = sum(routed)
    print(f"[HITL] tau={tau:.4f} (q={args.tau_quantile}), routed={n_routed}/{len(confs)} "
          f"({100*n_routed/len(confs):.1f}%)", flush=True)
    if n_routed < 50:
        raise RuntimeError("Too few low-confidence segments routed; lower --tau-quantile")

    # log routing decisions for transparency / human-effort reporting
    with (out_dir / "hitl_routing.csv").open("w", newline="", encoding="utf-8-sig") as f:
        import csv
        w = csv.writer(f)
        w.writerow(["id", "src_ja", "mt_hyp_zh", "simulated_postedit_ref_zh", "confidence", "routed"])
        for i, (s, h, r, c, rt) in enumerate(zip(ja_pool, hyp, zh_pool, confs, routed)):
            w.writerow([i, s, h, r, round(c, 4), int(rt)])

    # ---- 2. Build feedback-augmented training set ----
    # simulated human post-editing = reference translation for low-confidence segments
    fb_ja = [ja_pool[i] for i in range(len(routed)) if routed[i]]
    fb_zh = [zh_pool[i] for i in range(len(routed)) if routed[i]]
    print(f"[HITL] simulated post-edited feedback pairs: {len(fb_ja)} "
          f"(x{args.feedback_repeat} upsampling)", flush=True)

    # original augmented training pairs
    ja_tr, zh_tr = read_lines(C.DATA / "train_aug.ja"), read_lines(C.DATA / "train_aug.zh")
    idx = list(range(len(ja_tr)))
    random.shuffle(idx)
    idx = idx[:min(args.orig_sample, len(idx))]
    orig_ja = [ja_tr[i] for i in idx]
    orig_zh = [zh_tr[i] for i in idx]

    all_ja = orig_ja + fb_ja * args.feedback_repeat
    all_zh = orig_zh + fb_zh * args.feedback_repeat
    print(f"[HITL] fine-tune set: {len(all_ja)} pairs "
          f"(orig {len(orig_ja)} + feedback {len(fb_ja)*args.feedback_repeat})", flush=True)

    # ---- 3. Continue fine-tuning from base checkpoint ----
    if "mbart" in str(kind).lower():
        tok = MBart50TokenizerFast.from_pretrained(base_dir, src_lang=C.MBART_SRC_LANG,
                                                   tgt_lang=C.MBART_TGT_LANG)
        model = AutoModelForSeq2SeqLM.from_pretrained(base_dir)
        forced_bos = tok.lang_code_to_id[C.MBART_TGT_LANG]
    else:
        tok = AutoTokenizer.from_pretrained(base_dir)
        model = AutoModelForSeq2SeqLM.from_pretrained(base_dir)
        forced_bos = None
    (out_dir / "forced_bos.json").write_text(json.dumps({"forced_bos_token_id": forced_bos}))

    class PairedDataset(torch.utils.data.Dataset):
        def __init__(self, ja, zh): self.ja, self.zh = ja, zh
        def __len__(self): return len(self.ja)
        def __getitem__(self, i):
            enc = tok(self.ja[i], text_target=self.zh[i], max_length=C.MAX_LEN, truncation=True)
            return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                    "labels": enc["labels"]}

    def collate(features):
        mx = max(len(f["input_ids"]) for f in features)
        my = max(len(f["labels"]) for f in features)
        pad = tok.pad_token_id
        return {
            "input_ids": torch.tensor([f["input_ids"] + [pad]*(mx-len(f["input_ids"])) for f in features]),
            "attention_mask": torch.tensor([f["attention_mask"] + [0]*(mx-len(f["input_ids"])) for f in features]),
            "labels": torch.tensor([f["labels"] + [-100]*(my-len(f["labels"])) for f in features]),
        }

    targs = TrainingArguments(
        output_dir=str(out_dir), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr, warmup_ratio=0.05, logging_steps=100,
        eval_strategy="no", save_strategy="no",
        fp16=torch.cuda.is_available(), seed=C.SEED, report_to="none", disable_tqdm=True)
    trainer = Trainer(model=model, args=targs,
                      train_dataset=PairedDataset(all_ja, all_zh),
                      data_collator=collate)
    trainer.train()
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)

    (out_dir / "train_meta.json").write_text(json.dumps({
        "model": kind, "forced_bos_token_id": forced_bos,
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "augmented": True, "hitl": True, "hitl_from": args.base,
        "tau": round(tau, 4), "tau_quantile": args.tau_quantile,
        "routed_count": n_routed, "pool_size": len(confs),
        "feedback_pairs": len(fb_ja), "feedback_repeat": args.feedback_repeat,
        "post_editing": "simulated_oracle_reference", "seed": C.SEED,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[HITL] Saved -> {out_dir}", flush=True)
    print("HITL_DONE", flush=True)


if __name__ == "__main__":
    main()
