# -*- coding: utf-8 -*-
"""STEP 1: Download, clean, and split a direct Japanese<->Chinese parallel corpus.

Outputs (under data/):
    train.ja, train.zh        # parallel training sentences
    dev.ja,   dev.zh          # development set (for threshold/hparams)
    test.ja,  test.zh         # held-out test set
    corpus_stats.json         # counts -> fills Table I "original" rows

Run:
    python scripts/step1_prepare_data.py

Notes:
    * Uses Tatoeba ja<->cmn (direct, no English pivot), CC BY 2.0 FR.
    * If you also download OpenSubtitles ja-zh from OPUS, place the two
      column-aligned files at data/opus_subs.ja and data/opus_subs.zh and
      re-run with --include-subs to merge them in.
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

random.seed(C.SEED)


def clean_ja(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s


def clean_zh(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s


def load_tatoeba():
    from datasets import load_dataset
    print("[1/3] Loading Tatoeba ja-cmn ...")
    ds = load_dataset(C.TATOEBA_DATASET, lang1=C.TATOEBA_LANG1, lang2=C.TATOEBA_LANG2)
    pairs = []
    for split in ds:
        for ex in ds[split]:
            tr = ex.get("translation", {})
            ja, zh = tr.get(C.TATOEBA_LANG1), tr.get(C.TATOEBA_LANG2)
            if ja and zh:
                pairs.append((clean_ja(ja), clean_zh(zh)))
    return pairs


def load_optional_subs():
    ja_p, zh_p = C.DATA / "opus_subs.ja", C.DATA / "opus_subs.zh"
    if not (ja_p.exists() and zh_p.exists()):
        return []
    print("    Merging OpenSubtitles ja-zh ...")
    ja_lines = ja_p.read_text(encoding="utf-8").splitlines()
    zh_lines = zh_p.read_text(encoding="utf-8").splitlines()
    n = min(len(ja_lines), len(zh_lines))
    return [(clean_ja(ja_lines[i]), clean_zh(zh_lines[i])) for i in range(n)]


def filter_pairs(pairs, max_len_chars=200):
    seen, out = set(), []
    for ja, zh in pairs:
        if not ja or not zh:
            continue
        if len(ja) > max_len_chars or len(zh) > max_len_chars:
            continue
        key = (ja, zh)
        if key in seen:
            continue
        seen.add(key)
        out.append((ja, zh))
    return out


def write_parallel(prefix, rows):
    (C.DATA / f"{prefix}.ja").write_text(
        "\n".join(r[0] for r in rows) + "\n", encoding="utf-8")
    (C.DATA / f"{prefix}.zh").write_text(
        "\n".join(r[1] for r in rows) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-subs", action="store_true",
                    help="merge data/opus_subs.{ja,zh} if present")
    ap.add_argument("--max-train", type=int, default=C.MAX_TRAIN)
    args = ap.parse_args()

    pairs = load_tatoeba()
    if args.include_subs:
        pairs += load_optional_subs()
    print(f"[2/3] Raw pairs: {len(pairs)}")
    pairs = filter_pairs(pairs)
    print(f"      After dedup/length filter: {len(pairs)}")

    random.shuffle(pairs)
    n_dev, n_test = C.DEV_SIZE, C.TEST_SIZE
    assert len(pairs) > n_dev + n_test + 100, "Corpus too small; lower DEV_SIZE/TEST_SIZE"
    test = pairs[:n_test]
    dev = pairs[n_test:n_test + n_dev]
    train = pairs[n_test + n_dev:]
    if args.max_train:
        train = train[:args.max_train]

    print("[3/3] Writing splits ...")
    for name, rows in [("train", train), ("dev", dev), ("test", test)]:
        write_parallel(name, rows)
        print(f"      {name}: {len(rows)} sentence pairs")

    stats = {
        "source": "Tatoeba ja-cmn" + (" + OpenSubtitles ja-zh" if args.include_subs else ""),
        "license": "CC BY 2.0 FR",
        "seed": C.SEED,
        "train_original": len(train),
        "dev": len(dev),
        "test": len(test),
    }
    (C.DATA / "corpus_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Done. -> data/corpus_stats.json")


if __name__ == "__main__":
    main()
