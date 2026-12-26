#!/usr/bin/env bash
# ============================================================================
# AutoDL 一键运行：日中机器翻译新稿完整实验
# 用法：在 AutoDL 实例终端中  bash 一键运行.sh
# 可断点续跑：每一步都会检查产物是否已存在，已存在则跳过
# ============================================================================
set -e
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1

echo "============================================================"
echo " 日中机器翻译实验 · AutoDL 一键版"
echo "============================================================"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "[warn] 未检测到 GPU"

# 根据显存自动设定大模型训练 batch size（12G 卡用 4，24G 及以上用 16）
VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
if [ -n "$VRAM_MB" ] && [ "$VRAM_MB" -lt 16000 ]; then
    BIG_BS=4
    EVAL_BS=8
    echo "  检测到小显存(${VRAM_MB}MB)，大模型 batch=4 / 评测 batch=8"
else
    BIG_BS=16
    EVAL_BS=16
    echo "  显存充足(${VRAM_MB}MB)，大模型 batch=16"
fi

# ---------- 1. HF 镜像（AutoDL 已停用内置学术加速，直接用 hf-mirror） ----------
echo "[1/7] 配置下载加速 ..."
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0
echo "  使用 HF_ENDPOINT=$HF_ENDPOINT"

# ---------- 2. 依赖（已装齐则跳过，避免升级 torch 破坏 CUDA） ----------
echo "[2/7] 检查依赖 ..."
if ! python -c "import torch, transformers, tokenizers, sacrebleu, sentencepiece, pandas, accelerate, huggingface_hub" 2>/dev/null; then
    echo "  依赖缺失，按兼容版本安装（不动 torch）..."
    python -m pip install --no-deps -i https://pypi.tuna.tsinghua.edu.cn/simple/ \
        "transformers==4.57.6" "tokenizers==0.22.2" "sacrebleu==2.6.0" \
        "sentencepiece==0.2.3" "protobuf==7.36.1" "pandas" "accelerate==1.3.0" \
        "huggingface_hub==0.36.0" "safetensors" "pyarrow" "regex" "psutil" \
        "portalocker" "tabulate" "colorama" "lxml" "requests"
fi
python -c "import torch, transformers; print('  torch', torch.__version__, 'CUDA', torch.cuda.is_available(), '| transformers', transformers.__version__)"

# ---------- 3. 下载数据 ----------
echo "[3/7] 下载 Tatoeba 日中平行语料 ..."
mkdir -p data
BASE_URL="https://hf-mirror.com/datasets/X-Wang/Tatoeba-Challenge-v2021-08-07-ja-zh/resolve/main/"
for fn in dev.csv test.csv; do
    if [ ! -s "data/$fn" ]; then
        echo "  下载 $fn ..."
        curl -sL --retry 3 -o "data/$fn" "${BASE_URL}${fn}"
    fi
done
# 可选：下载完整训练集（873MB，AutoDL 带宽好，建议下载以提升结果质量）
# 设为 0 则只用 dev+test 轻量集
DOWNLOAD_FULL_TRAIN=1
if [ "$DOWNLOAD_FULL_TRAIN" = "1" ] && [ ! -s data/train.csv.gz ]; then
    echo "  下载完整训练集 train.csv.gz (约 873MB，请耐心等待) ..."
    curl -sL --retry 3 -o data/train.csv.gz "${BASE_URL}train.csv.gz"
fi
python -u scripts/step1_local_data.py

# ---------- 4. 回译数据增强 ----------
echo "[4/7] 回译数据增强 ..."
if [ ! -f data/train_aug.ja ]; then
    BT_BS=$([ "$BIG_BS" -le 4 ] && echo 8 || echo 32)
    python -u scripts/step2_backtranslate.py --num-mono 30000 --batch-size "$BT_BS"
else
    echo "  已存在 data/train_aug.ja，跳过"
fi

# ---------- 5. 训练各系统 ----------
echo "[5/7] 训练各基线与所提方法 ..."
train_if_needed () {
    local tag="$1"; shift
    if [ -f "runs/$tag/train_meta.json" ]; then
        echo "  [跳过] $tag 已训练"; return
    fi
    echo "  [训练] $tag : $*"
    python -u scripts/step3_train.py "$@"
}
train_if_needed rnn            --model rnn         --epochs 3 --batch-size "$BIG_BS"
train_if_needed transformer    --model transformer --epochs 3 --batch-size "$BIG_BS"
train_if_needed transformer_aug --model transformer --epochs 3 --augmented --batch-size "$BIG_BS"
train_if_needed mbart_mmt      --model mbart_mmt   --epochs 3 --batch-size "$BIG_BS"
train_if_needed mbart_mmt_aug  --model mbart_mmt   --epochs 3 --augmented --batch-size "$BIG_BS"
# mt5_small 权重走 xet 暂不可下，先跳过（后续可单独补跑）
# train_if_needed mt5_small      --model mt5_small   --epochs 3 --batch-size "$BIG_BS"
train_if_needed mbart_mmt_aug_nohitl --model mbart_mmt --epochs 3 --augmented --batch-size "$BIG_BS" --tag nohitl

# ---------- 6. 评测 ----------
echo "[6/7] 评测（BLEU / chrF / 置信度 / 人工评估表）..."
COMPUTE_COMET=0   # COMET 模型需另下约 1GB，设为 1 可启用
for m in rnn transformer transformer_aug mbart_mmt mbart_mmt_aug mt5_small mbart_mmt_aug_nohitl; do
    if [ -f "runs/$m/train_meta.json" ] && [ ! -f "results/$m/scores.json" ]; then
        echo "  [评测] $m"
        if [ "$COMPUTE_COMET" = "1" ]; then
            python -u scripts/step4_evaluate.py --model "$m" --compute-comet || \
                echo "  [warn] $m 评测失败（可单独重跑）"
        else
            python -u scripts/step4_evaluate.py --model "$m" || \
                echo "  [warn] $m 评测失败（可单独重跑）"
        fi
    fi
done

# ---------- 7. 汇总 ----------
echo "[7/7] 汇总表格 ..."
python -u scripts/step5_summarize.py

echo "============================================================"
echo " 全部完成！结果见 results/summary_tables.md 与 results/table2_main.csv"
echo " 精确率/可读性：请填写 results/<模型>/human_eval.csv 后运行 scripts/human_eval_tools.py"
echo " 提醒：字符级 BLEU 与前期工作 [1] 口径不同，写入论文前需统一口径"
echo "============================================================"
