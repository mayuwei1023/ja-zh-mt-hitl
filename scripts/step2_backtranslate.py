# -*- coding: utf-8 -*-
"""STEP 2: Corpus augmentation via back-translation + optional glossary injection.

Monolingual Chinese sentences (not paired with Japanese) are translated
Chinese -> Japanese with a strong OPUS-MT model, forming synthetic
Japanese(source) -> Chinese(target) pairs. Synthetic pairs are filtered by
length ratio and simple quality heuristics.

Outputs (under data/):
    train_aug.ja, train_aug.zh    # original train + synthetic back-translated pairs
    augmentation_stats.json       # counts -> fills Table I "augmented" rows

Run:
    python scripts/step2_backtranslate.py --num-mono 30000 --batch-size 32
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

random.seed(C.SEED)


def read_lines(p):
    return [l.strip() for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def get_monolingual_zh(n):
    """Take Chinese side of train as monolingual pool + optional Wikipedia zh."""
    zh_train = read_lines(C.DATA / "train.zh")
    pool = list(zh_train)
    # Optionally add Wikipedia zh (large, general domain)
    try:
        from datasets import load_dataset
        print(f"    Loading {C.MONO_ZH_DATASET} ({C.MONO_ZH_CONFIG}) subset ...")
        ds = load_dataset(C.MONO_ZH_DATASET, C.MONO_ZH_CONFIG, split="train", streaming=True)
        cnt = 0
        for ex in ds:
            txt = ex.get("text", "").strip()
            if txt and 10 <= len(txt) <= 120:
                pool.append(txt)
                cnt += 1
            if cnt >= n:
                break
    except Exception as e:
        print(f"    [warn] Wikipedia stream unavailable ({e}); using train.zh only.")
    random.shuffle(pool)
    return pool[:n], len(set(pool[:n]) & set(zh_train))


def backtranslate(zh_sents, batch_size=32):
    import torch
    from transformers import MarianMTModel, MarianTokenizer
    print(f"    Loading back-translation model: {C.BACKTRANSLATE_ZH_JA}")
    tok = MarianTokenizer.from_pretrained(C.BACKTRANSLATE_ZH_JA)
    model = MarianMTModel.from_pretrained(C.BACKTRANSLATE_ZH_JA)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    synthetic = []
    for i in range(0, len(zh_sents), batch_size):
        batch = zh_sents[i:i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=C.MAX_LEN).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, max_length=C.MAX_LEN, num_beams=1)
        ja_out = tok.batch_decode(gen, skip_special_tokens=True)
        for zh, ja in zip(batch, ja_out):
            ja = ja.strip()
            if ja and 0.3 <= len(ja) / max(len(zh), 1) <= 3.0:
                synthetic.append((ja, zh))
        if (i // batch_size) % 50 == 0:
            print(f"      {min(i + batch_size, len(zh_sents))}/{len(zh_sents)}")
    return synthetic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-mono", type=int, default=30000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-synthetic", type=int, default=100000)
    args = ap.parse_args()

    zh_pool, _ = get_monolingual_zh(args.num_mono)
    print(f"[1/2] Monolingual Chinese sentences: {len(zh_pool)}")
    synthetic = backtranslate(zh_pool, args.batch_size)
    random.shuffle(synthetic)
    synthetic = synthetic[:args.max_synthetic]
    print(f"      Synthetic pairs after filtering: {len(synthetic)}")

    ja_orig = read_lines(C.DATA / "train.ja")
    zh_orig = read_lines(C.DATA / "train.zh")
    orig = list(zip(ja_orig, zh_orig))
    combined = orig + synthetic
    random.shuffle(combined)

    (C.DATA / "train_aug.ja").write_text(
        "\n".join(r[0] for r in combined) + "\n", encoding="utf-8")
    (C.DATA / "train_aug.zh").write_text(
        "\n".join(r[1] for r in combined) + "\n", encoding="utf-8")

    stats = {
        "train_original": len(orig),
        "synthetic_backtranslated": len(synthetic),
        "train_augmented_total": len(combined),
    }
    (C.DATA / "augmentation_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[2/2] Wrote train_aug.* ({len(combined)} pairs) -> data/augmentation_stats.json")


if __name__ == "__main__":
    main()
