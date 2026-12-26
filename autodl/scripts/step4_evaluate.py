# -*- coding: utf-8 -*-
"""STEP 4: Generate translations and compute BLEU, chrF, COMET, plus confidence
statistics for HITL routing and a human-evaluation sheet for precision/readability.

Run:
    python scripts/step4_evaluate.py --model mbart_mmt_aug
    python scripts/step4_evaluate.py --model mbart_mmt_aug --compute-comet

Outputs (under results/<model>/):
    hypotheses.txt        # model translations of test.ja
    scores.json           # BLEU, chrF, COMET, confidence stats
    human_eval.csv        # src | ref | hyp | confidence | routed_to_hitl | precision(blank) | readability(blank)
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C


def read_lines(p):
    return [l.strip() for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def load_generator(model_dir):
    import torch
    meta = json.loads((model_dir / "train_meta.json").read_text(encoding="utf-8"))
    kind = meta["model"]
    forced_bos = meta.get("forced_bos_token_id")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if "mbart" in str(kind).lower() or "mt5" in str(kind).lower():
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, MBart50TokenizerFast
        if "mbart" in str(kind).lower():
            tok = MBart50TokenizerFast.from_pretrained(model_dir, src_lang=C.MBART_SRC_LANG,
                                                       tgt_lang=C.MBART_TGT_LANG)
        else:
            tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(device).eval()
        def generate(sents, batch_size=16):
            out, confs = [], []
            for i in range(0, len(sents), batch_size):
                b = sents[i:i+batch_size]
                enc = tok(b, return_tensors="pt", padding=True, truncation=True,
                          max_length=C.MAX_LEN).to(device)
                with torch.no_grad():
                    gen = model.generate(**enc, max_length=C.MAX_LEN, num_beams=4,
                                         forced_bos_token_id=forced_bos,
                                         output_scores=True, return_dict_in_generate=True)
                texts = tok.batch_decode(gen.sequences, skip_special_tokens=True)
                # mean token log-prob as a confidence proxy for Eq.(3)
                scores = gen.sequences_scores.tolist() if gen.sequences_scores is not None else [0.0]*len(b)
                confs.extend([math.exp(s) ** (1.0 / max(len(t), 1)) for s, t in zip(scores, texts)])
                out.extend(texts)
            return out, confs
        return generate, "huggingface"

    if kind == "transformer_from_scratch":
        from transformers import MBart50TokenizerFast, EncoderDecoderModel
        tok = MBart50TokenizerFast.from_pretrained(model_dir, src_lang=C.MBART_SRC_LANG)
        model = EncoderDecoderModel.from_pretrained(model_dir).to(device).eval()
        def generate(sents, batch_size=16):
            out, confs = [], []
            for i in range(0, len(sents), batch_size):
                enc = tok(sents[i:i+batch_size], return_tensors="pt", padding=True,
                          truncation=True, max_length=C.MAX_LEN).to(device)
                with torch.no_grad():
                    gen = model.generate(**enc, max_length=C.MAX_LEN, num_beams=4,
                                         output_scores=True, return_dict_in_generate=True)
                out.extend(tok.batch_decode(gen.sequences, skip_special_tokens=True))
                confs.extend([0.0]*len(sents[i:i+batch_size]))
            return out, confs
        return generate, "huggingface"

    if kind == "rnn_gru_attention":
        import torch
        import torch.nn as nn
        from tokenizers import Tokenizer as HTokenizer
        ckpt = torch.load(model_dir / "rnn.pt", map_location=device)
        tok = HTokenizer.from_str(ckpt["vocab"])
        PAD, BOS, EOS = tok.token_to_id("<pad>"), tok.token_to_id("<bos>"), tok.token_to_id("<eos>")
        V = ckpt["V"]
        class Seq2Seq(nn.Module):
            def __init__(self, V, emb=256, hid=256):
                super().__init__()
                self.emb = nn.Embedding(V, emb, padding_idx=PAD)
                self.enc = nn.GRU(emb, hid, bidirectional=True, batch_first=True)
                self.dec = nn.GRU(emb, hid*2, batch_first=True)
                self.attn = nn.Linear(hid*4, hid*2)
                self.v = nn.Linear(hid*2, 1)
                self.out = nn.Linear(hid*4, V)
            def forward(self, x, y):
                enc_out, _ = self.enc(self.emb(x))
                dec_out, _ = self.dec(self.emb(y))
                aw = torch.softmax(self.v(torch.tanh(self.attn(torch.cat(
                    [dec_out.expand(-1, enc_out.size(1), -1), enc_out], -1)))).squeeze(-1), -1)
                ctx = torch.bmm(aw, enc_out)
                return self.out(torch.cat([dec_out, ctx], -1))
        model = Seq2Seq(V).to(device)
        model.load_state_dict(ckpt["state"]); model.eval()
        def generate(sents, batch_size=16):
            out, confs = [], []
            with torch.no_grad():
                for s in sents:
                    x = torch.tensor([[BOS] + tok.encode(s).ids[:C.MAX_LEN-2] + [EOS]]).to(device)
                    enc_out, _ = model.enc(model.emb(x))       # (1, L, hid*2)
                    h_dec = None                              # decoder zero-init, matches training
                    y = [BOS]; conf = 1.0
                    for _ in range(C.MAX_LEN):
                        prev = torch.tensor([[y[-1]]]).to(device)
                        dec_out, h_dec = model.dec(model.emb(prev), h_dec)  # (1,1,hid*2)
                        score = model.v(torch.tanh(model.attn(torch.cat(
                            [dec_out.expand(-1, enc_out.size(1), -1), enc_out], -1)))).squeeze(-1)
                        ctx = torch.bmm(torch.softmax(score, dim=-1).unsqueeze(1), enc_out)
                        logits = model.out(torch.cat([dec_out, ctx], -1))  # (1,1,V)
                        prob = torch.softmax(logits[0, -1], -1)
                        nxt = int(prob.argmax())
                        conf *= float(prob.max())
                        if nxt == EOS: break
                        y.append(nxt)
                    out.append(tok.decode(y[1:], skip_special_tokens=True))
                    confs.append(conf ** (1.0/max(len(y)-1, 1)))
            return out, confs
        return generate, "rnn"

    raise ValueError(f"Unsupported model meta: {kind}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="folder name under runs/, e.g. mbart_mmt_aug")
    ap.add_argument("--compute-comet", action="store_true")
    ap.add_argument("--tau", type=float, default=C.TAU_DEFAULT)
    ap.add_argument("--tokenize", default="char",
                    help="sacrebleu tokenization; 'char' suits ja<->zh without word segmentation")
    ap.add_argument("--batch-size", type=int, default=0,
                    help="inference batch size; 0 = auto by GPU VRAM")
    args = ap.parse_args()

    # auto inference batch size by VRAM
    eval_bs = args.batch_size
    if eval_bs <= 0:
        import torch
        if torch.cuda.is_available():
            vram_mb = torch.cuda.get_device_properties(0).total_memory / 1e6
            eval_bs = 8 if vram_mb < 16000 else 16
        else:
            eval_bs = 4
    print(f"Inference batch size: {eval_bs}")

    model_dir = C.RUNS / args.model
    out_dir = C.RESULTS / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    src = read_lines(C.DATA / "test.ja")
    ref = read_lines(C.DATA / "test.zh")
    generate, backend = load_generator(model_dir)
    print(f"Generating {len(src)} translations with {args.model} ({backend}) ...")
    hyp, confs = generate(src, batch_size=eval_bs)

    (out_dir / "hypotheses.txt").write_text("\n".join(hyp) + "\n", encoding="utf-8")

    import sacrebleu
    bleu = sacrebleu.corpus_bleu(hyp, [ref], tokenize=args.tokenize)
    chrf = sacrebleu.corpus_chrf(hyp, [ref])

    scores = {
        "model": args.model,
        "BLEU": round(bleu.score, 2),
        "BLEU_tokenize": args.tokenize,
        "chrF": round(chrf.score, 2),
        "num_sentences": len(src),
    }
    if args.compute_comet:
        import torch
        from comet import load_from_checkpoint
        local_ckpt = C.LOCAL_MODELS / "wmt22-comet-da" / "checkpoints" / "model.ckpt"
        if local_ckpt.exists():
            comet_model = load_from_checkpoint(str(local_ckpt))
        else:
            from comet import download_model
            comet_model = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
        data = [{"src": s, "mt": h, "ref": r} for s, h, r in zip(src, hyp, ref)]
        comet_out = comet_model.predict(data, batch_size=16,
                                        gpus=1 if torch.cuda.is_available() else 0)
        scores["COMET"] = round(comet_out.system_score, 4)

    # HITL routing stats (Eq.3-4 proxy using sequence confidence)
    routed = [c < args.tau for c in confs]
    scores["tau"] = args.tau
    scores["pct_routed_to_hitl"] = round(100.0 * sum(routed) / max(len(routed), 1), 2)
    scores["mean_confidence"] = round(sum(confs) / max(len(confs), 1), 4)

    (out_dir / "scores.json").write_text(
        json.dumps(scores, ensure_ascii=False, indent=2), encoding="utf-8")

    # Human evaluation sheet: precision & readability left BLANK for annotators
    with (out_dir / "human_eval.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "src_ja", "ref_zh", "hyp_zh", "confidence",
                    "routed_to_hitl", "precision_1to5", "readability_1to5"])
        for i, (s, r, h, c, rt) in enumerate(zip(src, ref, hyp, confs, routed)):
            w.writerow([i, s, r, h, round(c, 4), int(rt), "", ""])

    print("Scores:", json.dumps(scores, ensure_ascii=False))
    print("Human-eval sheet ->", out_dir / "human_eval.csv")


if __name__ == "__main__":
    main()
