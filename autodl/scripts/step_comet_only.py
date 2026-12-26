# -*- coding: utf-8 -*-
"""Compute COMET for all models that already have hypotheses.txt, without
regenerating translations. Merges COMET into each results/<model>/scores.json.

Run: python scripts/step_comet_only.py [model1 model2 ...]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C


def read_lines(p):
    return [l.strip() for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    import torch
    from comet import load_from_checkpoint

    src = read_lines(C.DATA / "test.ja")
    ref = read_lines(C.DATA / "test.zh")
    ckpt = C.LOCAL_MODELS / "wmt22-comet-da" / "checkpoints" / "model.ckpt"
    print("Loading COMET from", ckpt, flush=True)
    comet_model = load_from_checkpoint(str(ckpt))
    gpus = 1 if torch.cuda.is_available() else 0

    models = sys.argv[1:] or sorted(
        p.name for p in C.RESULTS.iterdir()
        if (p / "hypotheses.txt").exists()
    )
    for m in models:
        hyp_path = C.RESULTS / m / "hypotheses.txt"
        score_path = C.RESULTS / m / "scores.json"
        if not hyp_path.exists():
            print(f"  [skip] {m}: no hypotheses.txt", flush=True)
            continue
        hyp = read_lines(hyp_path)
        n = min(len(src), len(ref), len(hyp))
        data = [{"src": src[i], "mt": hyp[i], "ref": ref[i]} for i in range(n)]
        out = comet_model.predict(data, batch_size=16, gpus=gpus)
        val = round(out.system_score, 4)
        scores = json.loads(score_path.read_text(encoding="utf-8")) if score_path.exists() else {"model": m}
        scores["COMET"] = val
        score_path.write_text(json.dumps(scores, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [COMET] {m}: {val} (n={n})", flush=True)
    print("COMET_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
