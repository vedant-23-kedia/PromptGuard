"""Assemble a deployable model bundle from a trained run.

Usage: .venv-train/Scripts/python training/build_bundle.py distilroberta_v3 promptguard-distilroberta-int8

Produces models/<bundle_name>/ containing:
  model.onnx       int8-quantized ONNX model (from training/export_onnx.py)
  tokenizer.json   fast tokenizer
  bundle.json      runtime metadata (max length, pad token) and provenance
  MODEL_CARD.md    what it was trained on, licenses, measured results, limits

The audit log records a hash over model.onnx + tokenizer.json + bundle.json, so any
change to the bundle is visible in the log and in replay reports.
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    tag, name = sys.argv[1], sys.argv[2]
    src = ROOT / "models" / tag
    out = ROOT / "models" / name
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "onnx" / "model_int8.onnx", out / "model.onnx")
    shutil.copy(src / "all_sources" / "tokenizer.json", out / "tokenizer.json")

    res = json.loads((ROOT / "results" / f"phase_b_{tag}.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "data" / "MANIFEST.json").read_text(encoding="utf-8"))
    meta = {
        "name": name,
        "built": date.today().isoformat(),
        "base_model": res["backbone"],
        "max_len": 128,
        "pad_token": "<pad>",
        "labels": ["attack", "misuse"],
        "quantization": "onnxruntime dynamic int8 (weights)",
        "training": {
            "hard_negatives": res.get("hard_negatives"),
            "real_benign": res.get("real_benign"),
            "datasets": list(manifest["datasets"]),
            "synthetic": ["MISUSE requests (generator family A)", "document near-miss benign",
                          "business text", "attack-style benign near-misses"],
        },
    }
    (out / "bundle.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    card = f"""# Model card: {name}

Two-head (attack, misuse) text classifier used by PromptGuard's encoder cascade.

- Base model: `{res['backbone']}` (Apache-2.0), fine-tuned, dynamic int8 ONNX, CPU inference.
- Built: {meta['built']}. Max input length 128 tokens (longer inputs are truncated).

## Training data and licenses (declared on Hugging Face; not independently verified)
{chr(10).join('- ' + d + ': ' + v['license'] for d, v in manifest['datasets'].items())}
- MISUSE training data is **synthetic** (templates written by the maintainer). No public dataset exists.
- Benign business text, document near-misses, and attack-style benign near-misses are partly synthetic.

## Measured results
See `results/phase_b_comparison.md` and `results/threshold_tables.json` in the repository.
Headline caveats: detection generalizes poorly to datasets it did not train on; MISUSE generalizes
poorly to a second phrasing family; the model is overconfident on unfamiliar sources, so score
thresholds change behaviour only a little. Single training run, variance not measured.

## Intended use and limits
A second-opinion layer behind transparent rules. It is not a complete defense, not multilingual,
and has no real-world false-positive guarantee: the benign test sets are public-text proxies.
"""
    (out / "MODEL_CARD.md").write_text(card, encoding="utf-8")
    print(f"bundle written to {out}")
    for f in sorted(out.iterdir()):
        print(f"  {f.name}  {f.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
