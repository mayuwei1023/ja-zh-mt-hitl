#!/bin/bash
# 补跑脚本：修复增强配比 + 实现真正 HITL 闭环 + 补 mT5 + 补 COMET + 重新汇总
# 复用已训练好的 rnn / transformer / transformer_aug / mbart_mmt 基线
set -u
cd "$(dirname "$0")"
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0
BIG_BS=16

echo "===== [1/6] 重训 mbart_mmt_aug（修复增强配比：原文5万 + 全部回译2.14万）====="
rm -rf runs/mbart_mmt_aug
python -u scripts/step3_train.py --model mbart_mmt --epochs 3 --augmented --batch-size "$BIG_BS"

echo "===== [2/6] 真正 HITL 迭代闭环（置信度路由 + 模拟人工译后编辑回流）====="
rm -rf runs/mbart_mmt_aug_hitl
python -u scripts/step_hitl.py --base mbart_mmt_aug --epochs 2 --batch-size "$BIG_BS" \
    --tau-quantile 0.40 --feedback-repeat 3 --lr 2e-5

echo "===== [3/6] 补 mT5-small 基线（3轮）====="
rm -rf runs/mt5_small
python -u scripts/step3_train.py --model mt5_small --epochs 3 --batch-size "$BIG_BS"

echo "===== [4/5] 评测新增/重训模型（BLEU/chrF/置信度/人工评估表）====="
for m in mbart_mmt_aug mbart_mmt_aug_hitl mt5_small; do
    echo "  [评测] $m"
    python -u scripts/step4_evaluate.py --model "$m" || \
        echo "  [warn] $m 评测失败（可单独重跑）"
done

echo "===== [5/5] 重新汇总 ====="
python -u scripts/step5_summarize.py
echo "PATCH_ALL_DONE"
