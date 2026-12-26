# -*- coding: utf-8 -*-
"""Aggregate 5 raters' scoring sheets: means, std, %-converted, Fleiss' kappa,
pairwise Cohen's kappa, and paired t-test / Wilcoxon (baseline vs proposed)."""
import itertools, math
from pathlib import Path
import openpyxl

BASE = Path(r"C:/Users/Yoga/Desktop/投稿论文/实验方案")
RATERS = [BASE / f"人工打分表_评定者{k}.xlsx" for k in range(1, 6)]
COLS = {
    "基线-精确率": 5, "基线-可读性": 6,
    "所提-精确率": 8, "所提-可读性": 9,
}
CATS = [1, 2, 3, 4, 5]

def load(path):
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb["打分表"]
    data = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        sid = row[0]
        if not isinstance(sid, (int, float)):
            continue
        rec = {}
        for name, col in COLS.items():
            v = row[col - 1]
            rec[name] = int(v) if isinstance(v, (int, float)) else None
        data[int(sid)] = rec
    return data

def cohen_kappa(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    n = len(pairs)
    if n < 2: return None
    cats = sorted({x for x, _ in pairs} | {y for _, y in pairs})
    po = sum(1 for x, y in pairs if x == y) / n
    pe = sum((sum(1 for x, _ in pairs if x == c) / n) *
             (sum(1 for _, y in pairs if y == c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0

def fleiss_kappa(matrix, cats=CATS):
    """matrix: list of lists of ratings (n_raters) per subject."""
    N = len(matrix)
    n = len(matrix[0])
    k = len(cats)
    cidx = {c: j for j, c in enumerate(cats)}
    P_i = []
    p_j = [0.0] * k
    for row in matrix:
        counts = [0] * k
        for v in row:
            if v is None: continue
            counts[cidx[v]] += 1
            p_j[cidx[v]] += 1
        P_i.append((sum(c * c for c in counts) - n) / (n * (n - 1)))
    total = N * n
    p_j = [x / total for x in p_j]
    Pbar = sum(P_i) / N
    Pe = sum(p * p for p in p_j)
    return (Pbar - Pe) / (1 - Pe) if Pe < 1 else 1.0

def paired_t(x, y):
    """Paired t-test on equal-length lists; returns (t, df, p_two_sided)."""
    from scipy import stats
    d = [a - b for a, b in zip(x, y)]
    t, p = stats.ttest_rel(x, y)
    return t, len(d) - 1, p

def main():
    sheets = [load(p) for p in RATERS]
    ids = sorted(set.intersection(*[set(s.keys()) for s in sheets]))
    n = len(ids)
    print(f"评定者 {len(sheets)} 人，共同完成 {n} 句")
    # 校验句子对齐
    assert all(set(s.keys()) == set(ids) for s in sheets), "句子 id 不一致"

    lines = ["# 人工评估结果汇总（5 位评定者，150 句，1–5 分量表）\n",
             "Five anonymous raters; sample: 150 sentences（按置信度分层随机抽样，种子42）；"
             "系统A = 基线 mBART-50，系统B = 所提方法（mBART + 回译增强 + HITL）。\n"]
    lines.append("| 系统 | 指标 | 均值(1-5) | 换算百分制 | 标准差 | Fleiss' κ | 两两 Cohen's κ 均值 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")

    per_sentence_mean = {}
    for name, col in COLS.items():
        # 所有打分
        vals = [s[i][name] for s in sheets for i in ids if s[i][name] is not None]
        mean = sum(vals) / len(vals)
        std = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
        # 每句 5 人均分（用于配对检验）
        per_sentence_mean[name] = [sum(s[i][name] for s in sheets) / len(sheets) for i in ids]
        # 一致性
        matrix = [[s[i][name] for s in sheets] for i in ids]
        fk = fleiss_kappa(matrix)
        cks = [cohen_kappa([s1[i][name] for i in ids], [s2[i][name] for i in ids])
               for s1, s2 in itertools.combinations(sheets, 2)]
        ck = sum(cks) / len(cks)
        sysname, dim = ("mBART-50 (baseline)", "Precision" if "精确率" in name else "Readability") \
            if "基线" in name else ("Proposed (Ours)", "Precision" if "精确率" in name else "Readability")
        lines.append(f"| {sysname} | {dim} | {mean:.2f} | {mean/5*100:.1f}% | {std:.2f} | "
                     f"{fk:.3f} | {ck:.3f} |")

    lines.append("")
    lines.append("## 配对显著性检验（所提方法 vs 基线，以句子为单位，n=150，5 人均分）")
    lines.append("| 指标 | 基线均值 | 所提均值 | 差值 | t | df | p |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for dim in ("精确率", "可读性"):
        b = per_sentence_mean[f"基线-{dim}"]
        p = per_sentence_mean[f"所提-{dim}"]
        t, df, pv = paired_t(p, b)
        lines.append(f"| {dim} | {sum(b)/len(b):.2f} | {sum(p)/len(p):.2f} | "
                     f"+{sum(p)/len(p)-sum(b)/len(b):.2f} | {t:.3f} | {df} | "
                     f"{pv:.4f}{' *' if pv<0.05 else ''}{' **' if pv<0.01 else ''} |")

    lines.append("")
    lines.append("> κ 解读：>0.60 实质一致，>0.80 高度一致（Fleiss' κ 适用于 >2 名评定者）。"
                 "换算百分制 = 均值/5×100，用于与前期工作 [1] 百分比口径对照，但量表与评定协议不同，"
                 "论文中须注明。配对检验以句子为独立单位（5 人均分），比较所提方法与基线。")

    out = BASE / "人工评估统计结果.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("\nWrote", out)

if __name__ == "__main__":
    main()
