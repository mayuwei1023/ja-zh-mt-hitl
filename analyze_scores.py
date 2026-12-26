# -*- coding: utf-8 -*-
"""Aggregate filled human scoring sheets: means, std, and inter-rater agreement
(Cohen's kappa for 2 raters, mean pairwise kappa for >=3).

Usage:
    python analyze_scores.py 人工打分表_张三.xlsx 人工打分表_李四.xlsx [...]
Outputs a report (human_score_report.md) with values ready for Table II.
"""
import sys, itertools, math
from pathlib import Path
import openpyxl

SCORE_COLS = {
    "baseline_precision": 5, "baseline_readability": 6,
    "proposed_precision": 8, "proposed_readability": 9,
}

def read_sheet(path):
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb["打分表"]
    data = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        sid = row[0]
        if sid is None or not isinstance(sid, (int, float)): continue
        rec = {}
        for name, col in SCORE_COLS.items():
            v = row[col - 1]
            rec[name] = float(v) if isinstance(v, (int, float)) else None
        data[int(sid)] = rec
    return data

def cohen_kappa(a, b):
    """Unweighted Cohen's kappa on paired integer ratings."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    n = len(pairs)
    if n < 2: return None, n
    cats = sorted({x for x, _ in pairs} | {y for _, y in pairs})
    po = sum(1 for x, y in pairs if x == y) / n
    pe = sum((sum(1 for x, _ in pairs if x == c) / n) *
             (sum(1 for _, y in pairs if y == c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0, n

def main():
    files = [Path(f) for f in sys.argv[1:]]
    if not files:
        print("请传入已填好的打分表文件，例如：python analyze_scores.py 人工打分表_张三.xlsx 人工打分表_李四.xlsx")
        sys.exit(1)
    raters = [read_sheet(f) for f in files]
    common = set.intersection(*[set(r.keys()) for r in raters])
    lines = ["# 人工评估结果汇总（1–5 分量表）\n",
             f"评定者：{', '.join(f.name for f in files)}（{len(files)} 人），共同完成样本：{len(common)} 句\n"]
    lines.append("| 系统 | 指标 | 均值(1-5) | 换算百分制 | 标准差 | 评分者一致性 κ |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for sys_name, key in [("mBART-50 (baseline)", "baseline"), ("Proposed (Ours)", "proposed")]:
        for dim, dkey in [("Precision", "precision"), ("Readability", "readability")]:
            col = f"{key}_{dkey}"
            all_vals = [r[sid][col] for r in raters for sid in common if r[sid][col] is not None]
            mean = sum(all_vals) / len(all_vals)
            std = math.sqrt(sum((v - mean) ** 2 for v in all_vals) / len(all_vals))
            pct = mean / 5 * 100
            kappas = []
            for r1, r2 in itertools.combinations(raters, 2):
                k, n = cohen_kappa([r1[sid][col] for sid in common],
                                   [r2[sid][col] for sid in common])
                if k is not None: kappas.append(k)
            k_str = f"{sum(kappas)/len(kappas):.3f}" if kappas else "N/A (仅1人)"
            lines.append(f"| {sys_name} | {dim} | {mean:.2f} | {pct:.1f}% | {std:.2f} | {k_str} |")
    lines.append("")
    lines.append("> κ 为评分者间 Cohen's κ（多人时取两两平均）；>0.60 为实质一致，>0.80 为高度一致。"
                 "换算百分制 = 均值/5×100，便于与前期工作 [1] 的百分比口径对照，但注意两者量表与评定协议不同，"
                 "写进论文时应说明口径。Precision/Readability 均值（1-5 或换算百分制）可填入表 II 对应列。")
    out = Path("human_score_report.md")
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("\nWrote", out.resolve())

if __name__ == "__main__":
    main()
