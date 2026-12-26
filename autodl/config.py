# -*- coding: utf-8 -*-
"""Global configuration for the reproducible Japanese->Chinese MT experiments.

All paths are relative to the directory containing this file ( experimental_plan/ ).
Run every script from that directory, e.g.:
    cd 实验方案
    python scripts/step1_prepare_data.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
for _d in (DATA, RUNS, RESULTS):
    _d.mkdir(exist_ok=True)

SEED = 42

# ---------- Language codes (verified against model cards) ----------
# mBART-50 uses xx_XX codes; mT5 / NLLB use different codes.
MBART_SRC_LANG = "ja_XX"      # Japanese for mBART-50
MBART_TGT_LANG = "zh_CN"      # Simplified Chinese for mBART-50
MT5_SRC_LANG = "ja"           # Japanese for mT5
MT5_TGT_LANG = "zh"           # Chinese for mT5
NLLB_SRC_LANG = "jpn_Jpan"    # Japanese for NLLB-200
NLLB_TGT_LANG = "zho_Hans"    # Simplified Chinese for NLLB-200

# ---------- Pretrained checkpoints ----------
# Local pre-downloaded model dirs take priority (avoid Hub API rate limits).
LOCAL_MODELS = ROOT.parent / "models"   # /root/autodl-tmp/models on AutoDL
MBART50_MMT = str(LOCAL_MODELS / "mbart-large-50-many-to-many-mmt") \
    if (LOCAL_MODELS / "mbart-large-50-many-to-many-mmt").exists() \
    else "facebook/mbart-large-50-many-to-many-mmt"
MBART50_BASE = "facebook/mbart-large-50"       # pretrained-only, for fine-tuning from scratch
MT5_SMALL = str(LOCAL_MODELS / "mt5-small") \
    if (LOCAL_MODELS / "mt5-small").exists() \
    else "google/mt5-small"
MT5_BASE = "google/mt5-base"
NLLB_600M = "facebook/nllb-200-distilled-600M"
# Back-translation model: Chinese -> Japanese (OPUS-MT, Marian)
BACKTRANSLATE_ZH_JA = "Helsinki-NLP/opus-mt-tc-big-zh-ja"
# Optional complementary MT baseline: Japanese -> Chinese (OPUS-MT)
OPUS_MT_JA_ZH = "Helsinki-NLP/opus-mt-ja-zh"

# ---------- Corpus ----------
# Primary direct ja<->zh parallel data (Tatoeba, CC BY 2.0 FR)
TATOEBA_DATASET = "Helsinki-NLP/tatoeba"
TATOEBA_LANG1 = "ja"
TATOEBA_LANG2 = "cmn"         # Mandarin Chinese in Tatoeba/OPUS
# Larger general-domain direct ja-zh corpus from OPUS (download manually if needed)
OPUS_SUBS_JA_ZH_URL = "https://opus.nlpl.eu/download.php?f=OpenSubtitles/v2018/moses/ja-zh.txt.zip"
# Monolingual Chinese for back-translation (Wikipedia / Tatoeba cmn)
MONO_ZH_DATASET = "wikimedia/wikipedia"
MONO_ZH_CONFIG = "20231101.zh"

# Split sizes (adjust to your corpus size)
DEV_SIZE = 1000
TEST_SIZE = 1000
MAX_TRAIN = 200000            # cap when building data from train.csv.gz
TRAIN_CAP = 50000             # cap actually used per training run (balanced size/speed)
MAX_LEN = 128                 # max token length per side

# ---------- HITL confidence routing ----------
LAMBDA_CONF = 0.7             # weight on token probability in Eq.(3)
TAU_DEFAULT = 0.60            # default confidence threshold; calibrate on dev set
