"""Export a trained encoder to ONNX (fp32 and dynamic int8) and measure CPU behaviour.

Usage: .venv-train/Scripts/python training/export_onnx.py minilm_v3 distilroberta_v3

For each tag it writes models/<tag>/onnx/{model_fp32,model_int8}.onnx, then reports:
  * file size
  * agreement with the PyTorch fp32 scores (max abs difference; decisions that flip at 0.5)
  * single-input CPU latency p50/p95 with 1 thread and with the default thread count
Everything is measured on this machine; the CPU model is recorded in the output.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
MAX_LEN = 128


def load_texts() -> list[str]:
    def rows(p: Path) -> list[dict]:
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]

    dev = rows(ROOT / "examples" / "eval_dev.jsonl")
    pool = rows(PROC / "all.jsonl")
    notinject = [r for r in pool if r["source"] == "notinject"]
    benign = [r for r in pool if r.get("orig_split") == "benign_test"]
    fam_b = rows(PROC / "synth_misuse_B.jsonl")
    return [r["text"] for r in dev + notinject + benign + fam_b]


def export(tag: str) -> Path:
    src = ROOT / "models" / tag / "all_sources"
    out = ROOT / "models" / tag / "onnx"
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForSequenceClassification.from_pretrained(src).cpu().eval()
    enc = tok(["export example text"], padding="max_length", max_length=MAX_LEN, truncation=True,
              return_tensors="pt")
    fp32 = out / "model_fp32.onnx"
    with torch.no_grad():
        torch.onnx.export(
            model, (enc["input_ids"], enc["attention_mask"]), str(fp32),
            input_names=["input_ids", "attention_mask"], output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                          "logits": {0: "batch"}},
            opset_version=17)
    quantize_dynamic(str(fp32), str(out / "model_int8.onnx"), weight_type=QuantType.QInt8)
    return out


class OnnxScorer:
    def __init__(self, path: Path, tok, threads: int | None = None):
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.tok = tok

    def __call__(self, texts: list[str], bs: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(texts), bs):
            enc = self.tok(texts[i:i + bs], padding=True, truncation=True, max_length=MAX_LEN,
                           return_tensors="np")
            logits = self.sess.run(["logits"], {"input_ids": enc["input_ids"].astype(np.int64),
                                                 "attention_mask": enc["attention_mask"].astype(np.int64)})[0]
            out.append(1 / (1 + np.exp(-logits)))
        return np.concatenate(out)


def latency(fn, texts: list[str]) -> dict:
    for t in texts[:5]:
        fn([t])
    lat = []
    for t in texts[:150]:
        t0 = time.perf_counter()
        fn([t])
        lat.append((time.perf_counter() - t0) * 1000)
    a = np.array(lat)
    return {"p50_ms": round(float(np.percentile(a, 50)), 1), "p95_ms": round(float(np.percentile(a, 95)), 1)}


def main() -> int:
    texts = load_texts()
    report = {"cpu": platform.processor(), "torch_threads": torch.get_num_threads(), "n_eval_texts": len(texts),
              "models": {}}
    for tag in sys.argv[1:]:
        out = export(tag)
        tok = AutoTokenizer.from_pretrained(ROOT / "models" / tag / "all_sources")
        sys.path.insert(0, str(ROOT / "training"))
        from encoder import Scorer
        ref = Scorer(ROOT / "models" / tag / "all_sources", device="cpu")
        ref_scores = ref(texts)
        entry = {}
        for name in ("fp32", "int8"):
            path = out / f"model_{name}.onnx"
            sc = OnnxScorer(path, tok)
            s = sc(texts)
            diff = np.abs(s - ref_scores)
            flips = int(((s >= 0.5) != (ref_scores >= 0.5)).sum())
            entry[name] = {
                "size_mb": round(path.stat().st_size / 1e6, 1),
                "max_abs_score_diff_vs_torch": round(float(diff.max()), 4),
                "mean_abs_score_diff_vs_torch": round(float(diff.mean()), 5),
                "decision_flips_at_0.5": f"{flips}/{s.size}",
                "latency_1_thread": latency(OnnxScorer(path, tok, threads=1), texts),
                "latency_default_threads": latency(sc, texts),
            }
        entry["torch_fp32_latency_default_threads"] = latency(ref, texts)
        report["models"][tag] = entry
        print(json.dumps({tag: entry}, indent=2), flush=True)
    (ROOT / "results" / "onnx_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
