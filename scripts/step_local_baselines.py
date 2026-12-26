# -*- coding: utf-8 -*-
"""Offline, CPU-friendly baseline suite using ONLY local data/spm.model.

Trains and evaluates, with no downloads required:
    - rnn            : BiGRU encoder + Luong attention decoder (matches [1] family)
    - transformer    : small Transformer encoder-decoder trained from scratch
    - rnn_half       : RNN on 50% training data (data-scale ablation)
    - transformer_half : Transformer on 50% training data

Every run computes character-level BLEU and chrF on the same test set and writes
results/local/<name>/scores.json, plus a combined results/local_report.md.

Run:
    python scripts/step_local_baselines.py --model transformer --epochs 10
    python scripts/step_local_baselines.py --model rnn_half --epochs 10
    ...
    python scripts/step_local_baselines.py --report      # regenerate combined report
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

random.seed(C.SEED)
SPM = C.DATA / "spm.model"
OUT_ROOT = C.RESULTS / "local"
OUT_ROOT.mkdir(parents=True, exist_ok=True)


def read_lines(p):
    return [l.strip() for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def load_data(frac=1.0):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(SPM))
    ja_tr, zh_tr = read_lines(C.DATA / "train.ja"), read_lines(C.DATA / "train.zh")
    ja_dv, zh_dv = read_lines(C.DATA / "dev.ja"), read_lines(C.DATA / "dev.zh")
    ja_te, zh_te = read_lines(C.DATA / "test.ja"), read_lines(C.DATA / "test.zh")
    n = max(100, int(len(ja_tr) * frac))
    return tok, (ja_tr[:n], zh_tr[:n]), (ja_dv, zh_dv), (ja_te, zh_te)


def make_tensors(tok, ja, zh, PAD=0, BOS=1, EOS=2, max_len=64):
    def enc(s): return [BOS] + tok.encode(s).ids[:max_len-2] + [EOS]
    return [(enc(a), enc(b)) for a, b in zip(ja, zh)]


def collate(batch, PAD=0):
    import torch
    mx = max(len(x) for x, _ in batch)
    my = max(len(y) for _, y in batch)
    xs = torch.tensor([x + [PAD]*(mx-len(x)) for x, _ in batch])
    xm = torch.tensor([[1]*len(x) + [0]*(mx-len(x)) for x, _ in batch])
    ys = torch.tensor([y + [PAD]*(my-len(y)) for _, y in batch])
    return xs, xm, ys


# ============================ Models ============================
class RNNModel(torch.nn.Module):
    def __init__(self, V, emb=256, hid=256, pad=0):
        super().__init__()
        self.emb = torch.nn.Embedding(V, emb, padding_idx=pad)
        self.enc = torch.nn.GRU(emb, hid, bidirectional=True, batch_first=True)
        self.dec = torch.nn.GRU(emb, hid*2, batch_first=True)
        self.attn = torch.nn.Linear(hid*4, hid*2)
        self.v = torch.nn.Linear(hid*2, 1)
        self.out = torch.nn.Linear(hid*4, V)
    def forward(self, x, xm, y):
        enc_out, _ = self.enc(self.emb(x))
        dec_out, _ = self.dec(self.emb(y[:, :-1]))
        aw = []
        for t in range(dec_out.size(1)):
            s = self.v(torch.tanh(self.attn(torch.cat(
                [dec_out[:, t:t+1].expand(-1, enc_out.size(1), -1), enc_out], -1)))).squeeze(-1)
            aw.append(torch.softmax(s.masked_fill(xm == 0, -1e9), -1))
        ctx = torch.bmm(torch.stack(aw, 1), enc_out)
        return self.out(torch.cat([dec_out, ctx], -1))
    @torch.no_grad()
    def translate(self, x, xm, bos=1, eos=2, max_len=64):
        enc_out, _ = self.enc(self.emb(x))
        h = None
        y = [bos]
        for _ in range(max_len):
            prev = torch.tensor([[y[-1]]], device=x.device)
            d, h = self.dec(self.emb(prev), h)
            s = self.v(torch.tanh(self.attn(torch.cat(
                [d.expand(-1, enc_out.size(1), -1), enc_out], -1)))).squeeze(-1)
            s = s.masked_fill(xm == 0, -1e9)
            ctx = torch.bmm(torch.softmax(s, -1).unsqueeze(1), enc_out)
            logits = self.out(torch.cat([d, ctx], -1))
            nxt = int(logits[0, -1].argmax())
            if nxt == eos:
                break
            y.append(nxt)
        return y[1:], 1.0


class TransformerModel(torch.nn.Module):
    def __init__(self, V, d_model=256, nhead=4, nlayers=2, dim_ff=512, pad=0, max_len=128):
        super().__init__()
        self.emb = torch.nn.Embedding(V, d_model, padding_idx=pad)
        self.pos = torch.nn.Embedding(max_len, d_model)
        self.net = torch.nn.Transformer(d_model=d_model, nhead=nhead, num_encoder_layers=nlayers,
                                        num_decoder_layers=nlayers, dim_feedforward=dim_ff,
                                        dropout=0.1, batch_first=True)
        self.out = torch.nn.Linear(d_model, V)
        self.pad = pad
    def _pe(self, t):
        return self.emb(t) + self.pos(torch.arange(t.size(1), device=t.device))
    def forward(self, x, xm, y):
        src = self._pe(x)
        tgt_in = self._pe(y[:, :-1])
        tgt_mask = torch.nn.Transformer.generate_square_subsequent_mask(tgt_in.size(1), device=x.device)
        h = self.net(src, tgt_in, src_key_padding_mask=(xm == 0), tgt_mask=tgt_mask)
        return self.out(h)
    @torch.no_grad()
    def translate(self, x, xm, bos=1, eos=2, max_len=64):
        src = self._pe(x)
        memory = self.net.encoder(src, src_key_padding_mask=(xm == 0))
        y = [bos]
        for _ in range(max_len):
            tgt = self._pe(torch.tensor([y], device=x.device))
            h = self.net.decoder(tgt, memory, tgt_mask=torch.nn.Transformer.generate_square_subsequent_mask(
                len(y), device=x.device))
            nxt = int(self.out(h[0, -1]).argmax())
            if nxt == eos:
                break
            y.append(nxt)
        return y[1:], 1.0


def run_train(model_name, epochs, batch_size, lr):
    import torch
    import sacrebleu
    base = "rnn" if model_name.startswith("rnn") else "transformer"
    frac = 0.5 if "half" in model_name else 1.0
    tok, (ja_tr, zh_tr), (ja_dv, zh_dv), (ja_te, zh_te) = load_data(frac)
    tr = make_tensors(tok, ja_tr, zh_tr)
    dv = make_tensors(tok, ja_dv, zh_dv)
    te = make_tensors(tok, ja_te, zh_te)
    V = tok.get_vocab_size()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = (RNNModel(V) if base == "rnn" else TransformerModel(V)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.05)

    def batches(data, shuffle=True):
        idx = list(range(len(data)))
        if shuffle: random.shuffle(idx)
        for i in range(0, len(idx), batch_size):
            k = idx[i:i+batch_size]
            yield collate([data[j] for j in k])

    for ep in range(1, epochs + 1):
        model.train(); tot = 0; n = 0
        for xs, xm, ys in batches(tr):
            xs, xm, ys = xs.to(device), xm.to(device), ys.to(device)
            logits = model(xs, xm, ys)
            loss = loss_fn(logits.reshape(-1, V), ys[:, 1:].reshape(-1))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item(); n += 1
        model.eval(); vtot = 0; vn = 0
        with torch.no_grad():
            for xs, xm, ys in batches(dv, shuffle=False):
                xs, xm, ys = xs.to(device), xm.to(device), ys.to(device)
                logits = model(xs, xm, ys)
                vtot += loss_fn(logits.reshape(-1, V), ys[:, 1:].reshape(-1)).item(); vn += 1
        print(f"  epoch {ep}/{epochs} train_loss={tot/max(n,1):.4f} dev_loss={vtot/max(vn,1):.4f}", flush=True)

    # evaluate on test
    model.eval()
    hyps = []
    with torch.no_grad():
        for xs, xm, _ in batches(te, shuffle=False):
            xs, xm = xs.to(device), xm.to(device)
            for i in range(xs.size(0)):
                ids, _ = model.translate(xs[i:i+1], xm[i:i+1])
                hyps.append(tok.decode(ids, skip_special_tokens=True))
    refs = zh_te
    bleu = sacrebleu.corpus_bleu(hyps, [refs], tokenize="char")
    chrf = sacrebleu.corpus_chrf(hyps, [refs])
    scores = {
        "model": model_name, "architecture": base, "train_fraction": frac,
        "train_sentences": len(tr), "test_sentences": len(te), "epochs": epochs,
        "BLEU_char": round(bleu.score, 2), "chrF": round(chrf.score, 2),
        "device": device, "seed": C.SEED,
    }
    d = OUT_ROOT / model_name
    d.mkdir(parents=True, exist_ok=True)
    (d / "scores.json").write_text(json.dumps(scores, ensure_ascii=False, indent=2), encoding="utf-8")
    (d / "hypotheses.txt").write_text("\n".join(hyps) + "\n", encoding="utf-8")
    # human eval sheet (same format as step4)
    import csv
    with (d / "human_eval.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "src_ja", "ref_zh", "hyp_zh", "precision_1to5", "readability_1to5"])
        for i, (s, r, h) in enumerate(zip(ja_te, refs, hyps)):
            w.writerow([i, s, r, h, "", ""])
    print("RESULT:", json.dumps(scores, ensure_ascii=False), flush=True)
    return scores


def make_report():
    lines = ["# 本机离线基线真实数据报告\n",
             "> 全部数值来自本机 CPU 真实运行，语料为 Tatoeba ja-zh_cn（train 3362 / dev 1000 / test 1000）。\n",
             "> BLEU 为字符级（`--tokenize char`）；**不可与前期工作 [1] 的 8.59/6.55 混比**（口径与数据集不同）。\n",
             "| 模型 | 训练语料比例 | 训练句数 | BLEU(char) | chrF | 轮次 |",
             "|---|---:|---:|---:|---:|---:|"]
    for p in sorted(OUT_ROOT.glob("*/scores.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        lines.append(f"| {s['model']} | {int(s['train_fraction']*100)}% | {s['train_sentences']} | "
                     f"{s['BLEU_char']} | {s['chrF']} | {s['epochs']} |")
    lines += ["\n## 说明\n",
              "- 这些是从零训练的轻量基线，仅用于验证流程与观察「语料规模 ↑ → 质量 ↑」的趋势，",
              "  不能替代论文核心的 mBART-50 / mT5 多语预训练与回译增强结果。\n",
              "- 论文核心模型（mBART-50 / mT5 / 回译 / COMET）因本机无 GPU 且外网大模型无法下载，",
              "  暂未运行；对应 `[TBD]` 保持留空，未编造任何数值。\n",
              "- 精确率 / 可读性须人工填写各 `human_eval.csv` 后统计。\n"]
    (C.RESULTS / "local_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("\nWrote results/local_report.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["rnn", "transformer", "rnn_half", "transformer_half"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        make_report(); return
    import torch
    run_train(args.model, args.epochs, args.batch_size, args.lr)
    make_report()


if __name__ == "__main__":
    main()
