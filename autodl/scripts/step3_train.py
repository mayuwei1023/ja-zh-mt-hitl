# -*- coding: utf-8 -*-
"""STEP 3: Train / fine-tune baseline and proposed translation systems.

Supported --model values:
    mbart_mmt   mBART-50 many-to-many (pretrained + fine-tuned)  -> proposed backbone
    mbart_base  mBART-50 pretrained-only then fine-tuned
    mt5_small   mT5-small fine-tuned
    mt5_base    mT5-base fine-tuned
    transformer Transformer encoder-decoder trained from scratch
    rnn         GRU encoder-decoder with attention (reproduces the RNN baseline [1])

Run examples:
    python scripts/step3_train.py --model mbart_mmt --epochs 3 --augmented
    python scripts/step3_train.py --model mbart_mmt --epochs 3 --augmented --no-hitl   # ablation
    python scripts/step3_train.py --model transformer --epochs 10
    python scripts/step3_train.py --model rnn --epochs 15

Each run saves to runs/<model>[_aug][_tag]/ and writes train_log.json.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

random.seed(C.SEED)


def read_lines(p):
    return [l.strip() for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def load_split(train_augmented=False):
    """Load training/dev splits.

    In augmented mode we deliberately keep ALL back-translated sentence pairs
    (the tail of train_aug.*) instead of randomly truncating the whole pool,
    so corpus augmentation genuinely enlarges the parallel data rather than
    diluting it to ~10% back-translated sentences.
    """
    ja_dv, zh_dv = read_lines(C.DATA / "dev.ja"), read_lines(C.DATA / "dev.zh")
    cap = getattr(C, "TRAIN_CAP", 0)
    if train_augmented:
        ja_orig, zh_orig = read_lines(C.DATA / "train.ja"), read_lines(C.DATA / "train.zh")
        ja_aug, zh_aug = read_lines(C.DATA / "train_aug.ja"), read_lines(C.DATA / "train_aug.zh")
        n_orig = len(ja_orig)
        # back-translated pairs are appended after the parallel corpus in train_aug.*
        ja_bt, zh_bt = ja_aug[n_orig:], zh_aug[n_orig:]
        idx = list(range(len(ja_orig)))
        random.shuffle(idx)
        if cap:
            idx = idx[:cap]
        ja_tr = [ja_orig[i] for i in idx] + ja_bt
        zh_tr = [zh_orig[i] for i in idx] + zh_bt
    else:
        ja_tr, zh_tr = read_lines(C.DATA / "train.ja"), read_lines(C.DATA / "train.zh")
        if cap and len(ja_tr) > cap:
            idx = list(range(len(ja_tr)))
            random.shuffle(idx)
            idx = idx[:cap]
            ja_tr = [ja_tr[i] for i in idx]
            zh_tr = [zh_tr[i] for i in idx]
    assert len(ja_tr) == len(zh_tr) and len(ja_dv) == len(zh_dv)
    return (ja_tr, zh_tr), (ja_dv, zh_dv)


# --------------------------- HuggingFace seq2seq models ---------------------------
def train_hf_seq2seq(args, ja_tr, zh_tr, ja_dv, zh_dv, out_dir):
    import torch
    from transformers import (
        AutoTokenizer, AutoModelForSeq2SeqLM,
        MBart50TokenizerFast, MBartForConditionalGeneration,
        MT5Tokenizer, MT5ForConditionalGeneration,
        Trainer, TrainingArguments,
    )

    model_key, src_lang, tgt_lang = {
        "mbart_mmt": (C.MBART50_MMT, C.MBART_SRC_LANG, C.MBART_TGT_LANG),
        "mbart_base": (C.MBART50_BASE, C.MBART_SRC_LANG, C.MBART_TGT_LANG),
        "mt5_small": (C.MT5_SMALL, C.MT5_SRC_LANG, C.MT5_TGT_LANG),
        "mt5_base": (C.MT5_BASE, C.MT5_SRC_LANG, C.MT5_TGT_LANG),
    }[args.model]

    if "mbart" in str(model_key).lower():
        tok = MBart50TokenizerFast.from_pretrained(model_key, src_lang=src_lang, tgt_lang=tgt_lang)
        model = MBartForConditionalGeneration.from_pretrained(model_key)
        forced_bos = tok.lang_code_to_id[tgt_lang]
    else:
        tok = MT5Tokenizer.from_pretrained(model_key)
        model = MT5ForConditionalGeneration.from_pretrained(model_key)
        forced_bos = None
    (out_dir / "forced_bos.json").write_text(json.dumps({"forced_bos_token_id": forced_bos}))

    class PairedDataset(torch.utils.data.Dataset):
        def __init__(self, ja, zh):
            self.ja, self.zh = ja, zh
        def __len__(self):
            return len(self.ja)
        def __getitem__(self, i):
            # transformers>=4.46: use text_target instead of deprecated as_target_tokenizer()
            enc = tok(self.ja[i], text_target=self.zh[i],
                      max_length=C.MAX_LEN, truncation=True)
            return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                    "labels": enc["labels"]}

    def collate(features):
        max_in = max(len(f["input_ids"]) for f in features)
        max_out = max(len(f["labels"]) for f in features)
        pad = tok.pad_token_id
        input_ids, attn, labels = [], [], []
        for f in features:
            pi = [pad] * (max_in - len(f["input_ids"]))
            pl = [-100] * (max_out - len(f["labels"]))
            input_ids.append(f["input_ids"] + pi)
            attn.append(f["attention_mask"] + [0] * len(pi))
            labels.append(f["labels"] + pl)
        return {"input_ids": torch.tensor(input_ids), "attention_mask": torch.tensor(attn),
                "labels": torch.tensor(labels)}

    targs = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        label_smoothing_factor=0.0,
        weight_decay=0.01,
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="no",          # avoid multi-GB optimizer checkpoints; save final model only
        fp16=torch.cuda.is_available(),
        seed=C.SEED,
        report_to="none",
        disable_tqdm=True,
    )
    trainer = Trainer(model=model, args=targs,
                      train_dataset=PairedDataset(ja_tr, zh_tr),
                      eval_dataset=PairedDataset(ja_dv, zh_dv),
                      data_collator=collate)
    trainer.train()
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return {"model": model_key, "forced_bos_token_id": forced_bos}


# --------------------------- Transformer from scratch ---------------------------
def train_transformer_scratch(args, ja_tr, zh_tr, ja_dv, zh_dv, out_dir):
    import torch
    from transformers import (
        MBart50TokenizerFast, EncoderDecoderModel, EncoderDecoderConfig, BertConfig,
        Trainer, TrainingArguments,
    )
    tok = MBart50TokenizerFast.from_pretrained(C.MBART50_MMT, src_lang=C.MBART_SRC_LANG)
    vocab = len(tok)
    enc_cfg = BertConfig(vocab_size=vocab, d_model=256, num_attention_heads=4,
                         num_hidden_layers=3, intermediate_size=512, max_position_embeddings=512)
    dec_cfg = BertConfig(vocab_size=vocab, d_model=256, num_attention_heads=4,
                         num_hidden_layers=3, intermediate_size=512, max_position_embeddings=512,
                         is_decoder=True, add_cross_attention=True)
    cfg = EncoderDecoderConfig.from_encoder_decoder_configs(enc_cfg, dec_cfg)
    cfg.decoder_start_token_id = tok.cls_token_id
    cfg.pad_token_id = tok.pad_token_id
    cfg.eos_token_id = tok.sep_token_id
    model = EncoderDecoderModel(config=cfg)

    class DS(torch.utils.data.Dataset):
        def __init__(self, ja, zh): self.ja, self.zh = ja, zh
        def __len__(self): return len(self.ja)
        def __getitem__(self, i):
            src = tok(self.ja[i], max_length=C.MAX_LEN, truncation=True)["input_ids"]
            tgt = tok(self.zh[i], max_length=C.MAX_LEN, truncation=True)["input_ids"]
            return {"input_ids": src, "decoder_input_ids": [tok.cls_token_id] + tgt[:-1],
                    "labels": tgt}
    def collate(fs):
        mx = max(len(f["input_ids"]) for f in fs)
        md = max(len(f["decoder_input_ids"]) for f in fs)
        p = tok.pad_token_id
        return {
            "input_ids": torch.tensor([f["input_ids"] + [p]*(mx-len(f["input_ids"])) for f in fs]),
            "attention_mask": torch.tensor([[1]*len(f["input_ids"]) + [0]*(mx-len(f["input_ids"])) for f in fs]),
            "decoder_input_ids": torch.tensor([f["decoder_input_ids"] + [p]*(md-len(f["decoder_input_ids"])) for f in fs]),
            "labels": torch.tensor([f["labels"] + [-100]*(md-len(f["labels"])) for f in fs]),
        }
    targs = TrainingArguments(
        output_dir=str(out_dir), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr, warmup_ratio=0.05, logging_steps=100,
        eval_strategy="epoch", save_strategy="no",
        fp16=torch.cuda.is_available(), seed=C.SEED, report_to="none", disable_tqdm=True)
    trainer = Trainer(model=model, args=targs,
                      train_dataset=DS(ja_tr, zh_tr), eval_dataset=DS(ja_dv, zh_dv),
                      data_collator=collate)
    trainer.train()
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return {"model": "transformer_from_scratch", "forced_bos_token_id": None}


# --------------------------- RNN baseline (reproduces [1]) ---------------------------
def train_rnn(args, ja_tr, zh_tr, ja_dv, zh_dv, out_dir):
    """Minimal GRU encoder-decoder with Luong attention over a shared SentencePiece vocab."""
    import torch
    import torch.nn as nn
    from tokenizers import SentencePieceBPETokenizer
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    sp_model = C.DATA / "spm.model"
    if not sp_model.exists():
        # BPE has no hard character-coverage limit (Unigram fails on large CJK corpora)
        tok = Tokenizer(models.BPE(unk_token="<unk>"))
        tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        trainer = trainers.BpeTrainer(vocab_size=16000, min_frequency=2,
                                      special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"])
        tok.train_from_iterator(iter(ja_tr + zh_tr), trainer=trainer)
        tok.save(str(sp_model))
    from tokenizers import Tokenizer as HTokenizer
    tok = HTokenizer.from_file(str(sp_model))
    PAD, BOS, EOS = tok.token_to_id("<pad>"), tok.token_to_id("<bos>"), tok.token_to_id("<eos>")
    V = tok.get_vocab_size()

    def enc_ids(s): return [BOS] + tok.encode(s).ids[:C.MAX_LEN-2] + [EOS]
    def dec_ids(s): return [BOS] + tok.encode(s).ids[:C.MAX_LEN-2] + [EOS]
    def pad_seq(seqs):
        L = max(len(s) for s in seqs)
        return torch.tensor([s + [PAD]*(L-len(s)) for s in seqs])

    class Seq2Seq(nn.Module):
        def __init__(self, V, emb=256, hid=256):
            super().__init__()
            self.emb = nn.Embedding(V, emb, padding_idx=PAD)
            self.enc = nn.GRU(emb, hid, bidirectional=True, batch_first=True)
            self.dec = nn.GRU(emb, hid*2, batch_first=True)
            self.attn = nn.Linear(hid*2 + hid*2, hid*2)
            self.v = nn.Linear(hid*2, 1)
            self.out = nn.Linear(hid*4, V)
        def forward(self, x, y):
            xe = self.emb(x)
            enc_out, _ = self.enc(xe)
            de = self.emb(y[:, :-1])
            dec_out, _ = self.dec(de)
            attn_w = []
            for t in range(dec_out.size(1)):
                score = self.v(torch.tanh(self.attn(torch.cat(
                    [dec_out[:, t:t+1].expand(-1, enc_out.size(1), -1), enc_out], dim=-1)))).squeeze(-1)
                attn_w.append(torch.softmax(score.masked_fill(x == PAD, -1e9), dim=-1))
            attn_w = torch.stack(attn_w, dim=1)
            ctx = torch.bmm(attn_w, enc_out)
            logits = self.out(torch.cat([dec_out, ctx], dim=-1))
            return logits, attn_w

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Seq2Seq(V).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.05)

    def batches(ja, zh, bs, shuffle=True):
        idx = list(range(len(ja)))
        if shuffle: random.shuffle(idx)
        for i in range(0, len(idx), bs):
            k = idx[i:i+bs]
            yield pad_seq([enc_ids(ja[j]) for j in k]).to(device), pad_seq([dec_ids(zh[j]) for j in k]).to(device)

    for ep in range(1, args.epochs + 1):
        model.train(); tot = 0; n = 0
        for x, y in batches(ja_tr, zh_tr, args.batch_size):
            logits, _ = model(x, y)
            loss = loss_fn(logits.reshape(-1, V), y[:, 1:].reshape(-1))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item(); n += 1
        model.eval(); vtot = 0; vn = 0
        with torch.no_grad():
            for x, y in batches(ja_dv, zh_dv, args.batch_size, shuffle=False):
                logits, _ = model(x, y)
                vtot += loss_fn(logits.reshape(-1, V), y[:, 1:].reshape(-1)).item(); vn += 1
        print(f"  epoch {ep}/{args.epochs}  train_loss={tot/max(n,1):.4f}  dev_loss={vtot/max(vn,1):.4f}")
    torch.save({"state": model.state_dict(), "vocab": tok.to_str(), "V": V}, out_dir / "rnn.pt")
    (out_dir / "tokenizer.json").write_text(tok.to_str(), encoding="utf-8")
    return {"model": "rnn_gru_attention", "forced_bos_token_id": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["mbart_mmt", "mbart_base", "mt5_small", "mt5_base", "transformer", "rnn"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--augmented", action="store_true", help="use train_aug.* (corpus augmentation)")
    ap.add_argument("--tag", default="", help="extra tag for ablation runs, e.g. nohitl")
    args = ap.parse_args()

    (ja_tr, zh_tr), (ja_dv, zh_dv) = load_split(args.augmented)
    print(f"Training {args.model}: train={len(ja_tr)}, dev={len(ja_dv)}, augmented={args.augmented}")
    name = args.model + ("_aug" if args.augmented else "") + (("_"+args.tag) if args.tag else "")
    out_dir = C.RUNS / name
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.model in ("mbart_mmt", "mbart_base", "mt5_small", "mt5_base"):
        meta = train_hf_seq2seq(args, ja_tr, zh_tr, ja_dv, zh_dv, out_dir)
    elif args.model == "transformer":
        meta = train_transformer_scratch(args, ja_tr, zh_tr, ja_dv, zh_dv, out_dir)
    else:
        meta = train_rnn(args, ja_tr, zh_tr, ja_dv, zh_dv, out_dir)

    (out_dir / "train_meta.json").write_text(
        json.dumps({**meta, "epochs": args.epochs, "batch_size": args.batch_size,
                    "lr": args.lr, "augmented": args.augmented, "seed": C.SEED},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved model ->", out_dir)


if __name__ == "__main__":
    main()
