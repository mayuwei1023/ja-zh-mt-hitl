# -*- coding: utf-8 -*-
"""STEP 1 (offline / mirror-friendly): build train/dev/test splits from local
Tatoeba ja-zh_cn CSV files (tab-separated: ja<TAB>zh), downloaded from
hf-mirror.com/datasets/X-Wang/Tatoeba-Challenge-v2021-08-07-ja-zh.

Two modes (auto-detected):
  * Full mode: if data/train.csv.gz (or train.csv) exists, use it as the training
    pool (can be ~1M pairs), and keep dev.csv / test.csv as fixed dev / test.
  * Light mode: if only dev.csv + test.csv exist, split them into train/dev/test.

Run:
    python scripts/step1_local_data.py
"""
import gzip
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

random.seed(C.SEED)


def clean(s):
    return re.sub(r"\s+", " ", s).strip()


def is_pair(ja, zh):
    return bool(re.search(r"[\u3040-\u30ff]", ja) and re.search(r"[\u4e00-\u9fff]", zh))


def parse_line(line):
    parts = line.split("\t")
    if len(parts) >= 2:
        ja, zh = parts[0], parts[1]
        if is_pair(ja, zh):
            return (clean(ja), clean(zh))
    return None


def read_tsv_csv(path):
    pairs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        p = parse_line(line)
        if p:
            pairs.append(p)
    return pairs


def read_gz_csv(path, max_pairs=None):
    """Stream-read train.csv.gz to bound memory."""
    pairs = []
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = parse_line(line)
            if p:
                pairs.append(p)
            if max_pairs and len(pairs) >= max_pairs:
                break
    return pairs


def write_parallel(prefix, rows):
    (C.DATA / f"{prefix}.ja").write_text(
        "\n".join(r[0] for r in rows) + "\n", encoding="utf-8")
    (C.DATA / f"{prefix}.zh").write_text(
        "\n".join(r[1] for r in rows) + "\n", encoding="utf-8")


def main():
    dev_raw = read_tsv_csv(C.DATA / "dev.csv")
    test_raw = read_tsv_csv(C.DATA / "test.csv")
    full_train = C.DATA / "train.csv.gz"
    light_train = C.DATA / "train.csv"
    mode = "full" if full_train.exists() or light_train.exists() else "light"
    print(f"Mode: {mode} | dev.csv={len(dev_raw)}, test.csv={len(test_raw)}")

    if mode == "full":
        src = full_train if full_train.exists() else light_train
        print(f"Reading large training pool from {src.name} (cap {C.MAX_TRAIN}) ...")
        train = read_gz_csv(src, max_pairs=C.MAX_TRAIN) if src.suffix == ".gz" \
            else read_tsv_csv(src)[:C.MAX_TRAIN]
        random.shuffle(train)
        # Keep dev.csv/test.csv as fixed, deduplicated evaluation sets
        seen = set(train)
        dev = [p for p in dev_raw if p not in seen]
        seen.update(dev)
        test = [p for p in test_raw if p not in seen]
        note = f"Full train from {src.name} (capped {C.MAX_TRAIN}); dev/test from dev.csv & test.csv"
    else:
        seen, all_pairs = set(), []
        for p in dev_raw + test_raw:
            if p not in seen:
                seen.add(p)
                all_pairs.append(p)
        random.shuffle(all_pairs)
        n_test = min(C.TEST_SIZE, max(200, len(all_pairs) // 5))
        n_dev = min(C.DEV_SIZE, max(200, len(all_pairs) // 5))
        test = all_pairs[:n_test]
        dev = all_pairs[n_test:n_test + n_dev]
        train = all_pairs[n_test + n_dev:]
        note = "dev.csv+test.csv subset only; for larger train, download train.csv.gz (873MB)"

    for name, rows in [("train", train), ("dev", dev), ("test", test)]:
        write_parallel(name, rows)
        print(f"  {name}: {len(rows)} pairs")

    stats = {
        "source": "Tatoeba ja-zh_cn (v2021-08-07, via hf-mirror.com)",
        "license": "CC BY 2.0 FR",
        "seed": C.SEED,
        "mode": mode,
        "train_original": len(train),
        "dev": len(dev),
        "test": len(test),
        "note": note,
    }
    (C.DATA / "corpus_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Done -> data/corpus_stats.json")


if __name__ == "__main__":
    main()
