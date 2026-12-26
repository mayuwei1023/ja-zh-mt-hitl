# -*- coding: utf-8 -*-
"""Helper: score the human_eval.csv sheets to obtain 'Translation Precision'
and 'Readability' means + inter-annotator agreement (Cohen's kappa / Krippendorff alpha).

Protocol (see plan document):
    * 2-3 annotators rate each of N sampled sentences on 1-5 scales for
      Adequacy/Precision (semantic accuracy + terminology) and Fluency/Readability.
    * Fill columns 'precision_1to5' and 'readability_1to5' in human_eval.csv
      (one file per system).
    * Run: python scripts/human_eval_tools.py results/<model>/human_eval.csv
"""
import csv
import sys
from pathlib import Path


def kappa(a, b):
    from sklearn.metrics import cohen_kappa_score
    return cohen_kappa_score(a, b, weights="linear")


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/human_eval_tools.py <human_eval.csv> [annotations2.csv ...]")
        return
    for path in sys.argv[1:]:
        rows = list(csv.DictReader(Path(path).open(encoding="utf-8-sig")))
        for col in ("precision_1to5", "readability_1to5"):
            vals = [float(r[col]) for r in rows if r.get(col)]
            if vals:
                mean = sum(vals) / len(vals)
                std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
                print(f"{Path(path).name} | {col}: mean={mean:.2f}, std={std:.2f} (n={len(vals)})")
            else:
                print(f"{Path(path).name} | {col}: [TBD] no annotations yet")
    if len(sys.argv) > 2:
        # compare first two annotators
        r1 = list(csv.DictReader(Path(sys.argv[1]).open(encoding="utf-8-sig")))
        r2 = list(csv.DictReader(Path(sys.argv[2]).open(encoding="utf-8-sig")))
        for col in ("precision_1to5", "readability_1to5"):
            a = [r[col] for r in r1 if r.get(col)]
            b = [r[col] for r in r2 if r.get(col)]
            if a and b and len(a) == len(b):
                print(f"Inter-annotator linear Cohen's kappa ({col}): {kappa(a,b):.3f}")


if __name__ == "__main__":
    main()
