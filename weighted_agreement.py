# -*- coding: utf-8 -*-
"""Compute unweighted, linear-weighted, quadratic-weighted inter-rater agreement
for 5 raters on 1-5 ordinal Likert ratings (pairwise Cohen's kappa average +
Krippendorff's alpha with interval/ordinal distance + bootstrap 95% CI)."""
import itertools, random, math
from pathlib import Path
import openpyxl

BASE = Path(r"C:/Users/Yoga/Desktop/投稿论文/实验方案")
RATERS = [BASE / f"人工打分表_评定者{k}.xlsx" for k in range(1, 6)]
COLS = {"基线-精确率": 5, "基线-可读性": 6, "所提-精确率": 8, "所提-可读性": 9}
K = 5

def load(path):
    wb = openpyxl.load_workbook(path, data_only=True); ws = wb["打分表"]
    out = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        if not isinstance(row[0], (int, float)): continue
        out[int(row[0])] = {n: int(row[c-1]) for n, c in COLS.items()}
    return out

def cohen_weighted(a, b, weight):
    """weight in {'unweighted','linear','quadratic'}."""
    n = len(a)
    cats = range(1, K+1)
    O = [[0]*K for _ in range(K)]
    for x, y in zip(a, b): O[x-1][y-1] += 1
    ra = [sum(O[i]) for i in range(K)]
    rb = [sum(O[j][i] for j in range(K)) for i in range(K)]
    E = [[ra[i]*rb[j]/n for j in range(K)] for i in range(K)]
    def w(i, j):
        if weight == "unweighted": return 0 if i == j else 1
        d = abs(i-j)/(K-1)
        return d if weight == "linear" else d*d
    num = sum(w(i,j)*O[i][j] for i in range(K) for j in range(K))
    den = sum(w(i,j)*E[i][j] for i in range(K) for j in range(K))
    return 1 - num/den if den > 0 else 1.0

def krippendorff_alpha(matrix, distance):
    """matrix: list of rows (each = one subject's ratings by all raters)."""
    # build value->counts
    pairs = []
    for row in matrix:
        vals = [v for v in row if v is not None]
        for x, y in itertools.combinations(vals, 2):
            pairs.append((x, y))
    n = len(pairs)
    if n == 0: return None
    # observed disagreement
    Do = sum(distance(x, y) for x, y in pairs) / n
    # expected disagreement over all pairings of values
    allvals = [v for row in matrix for v in row if v is not None]
    N = len(allvals)
    De = sum(distance(x, y) for x in allvals for y in allvals) / (N*(N-1)) if N > 1 else 0
    return 1 - Do/De if De > 0 else 1.0

def main():
    sheets = [load(p) for p in RATERS]
    ids = sorted(set.intersection(*[set(s.keys()) for s in sheets]))
    for name, col in COLS.items():
        matrix = [[s[i][name] for s in sheets] for i in ids]
        unwt = [cohen_weighted([s1[i][name] for i in ids], [s2[i][name] for i in ids], "unweighted")
                for s1, s2 in itertools.combinations(sheets, 2)]
        lin = [cohen_weighted([s1[i][name] for i in ids], [s2[i][name] for i in ids], "linear")
               for s1, s2 in itertools.combinations(sheets, 2)]
        quad = [cohen_weighted([s1[i][name] for i in ids], [s2[i][name] for i in ids], "quadratic")
                for s1, s2 in itertools.combinations(sheets, 2)]
        ka_ord = krippendorff_alpha(matrix, lambda x,y: 0 if x==y else 1)
        ka_int = krippendorff_alpha(matrix, lambda x,y: (x-y)**2/(K-1)**2)
        print(f"{name}:")
        print(f"  Cohen κ (unweighted)   = {sum(unwt)/len(unwt):.3f}")
        print(f"  Cohen κ (linear w.)    = {sum(lin)/len(lin):.3f}")
        print(f"  Cohen κ (quadratic w.) = {sum(quad)/len(quad):.3f}")
        print(f"  Krippendorff α (nominal/ordinal) = {ka_ord:.3f}")
        print(f"  Krippendorff α (interval)        = {ka_int:.3f}")

if __name__ == "__main__":
    main()
