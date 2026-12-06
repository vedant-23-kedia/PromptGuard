"""Side-by-side comparison of Phase B runs, plus CPU latency per backbone.

Usage: .venv-train/Scripts/python training/compare.py minilm distilroberta minilm_hn distilroberta_hn

Writes results/phase_b_comparison.md. All numbers use the fixed 0.5 threshold.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))


def pct(x: dict | None) -> str:
    return "n/a" if not x or x["value"] is None else f"{x['value'] * 100:.1f}"


def prf(m: dict) -> str:
    return f"{pct(m['precision'])} / {pct(m['recall'])} / {pct(m['fpr'])}"


def rec_fpr(m: dict) -> str:
    return f"{pct(m['recall'])} / {pct(m['fpr'])}"


def rec_fpr_auc(m: dict) -> str:
    return f"{pct(m['recall'])} / {pct(m['fpr'])} / {m.get('roc_auc', float('nan')):.2f}"


def latency(tag: str, texts: list[str]) -> str:
    import torch
    from encoder import Scorer
    sc = Scorer(ROOT / "models" / tag / "all_sources", device="cpu")
    for t in texts[:5]:
        sc([t])
    lat = []
    for t in texts * 3:
        t0 = time.perf_counter()
        sc([t])
        lat.append((time.perf_counter() - t0) * 1000)
    a = np.array(lat)
    return f"{np.percentile(a, 50):.1f} / {np.percentile(a, 95):.1f} ms ({torch.get_num_threads()} threads)"


def main() -> int:
    tags = sys.argv[1:]
    runs = {t: json.loads((ROOT / "results" / f"phase_b_{t}.json").read_text(encoding="utf-8")) for t in tags}
    dev = [json.loads(x)["text"] for x in (ROOT / "examples" / "eval_dev.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]

    def ex(r, *path):
        for p in path:
            r = r[p]
        return r

    rows = [
        ("In-distribution ATTACK (P / R / FPR %)", lambda r: prf(ex(r, "experiments", "in_distribution", "pooled", "encoder", "attack"))),
        ("Hold out deepset: recall / FPR %", lambda r: rec_fpr(ex(r, "experiments", "loso_holdout_deepset", "encoder", "attack"))),
        ("Hold out jackhhao: recall / FPR % / ROC-AUC", lambda r: rec_fpr_auc(ex(r, "experiments", "loso_holdout_jackhhao", "encoder", "attack"))),
        ("Hold out gandalf: recall % (positives only)", lambda r: pct(ex(r, "experiments", "loso_holdout_gandalf", "encoder", "attack")["recall"]) if "loso_holdout_gandalf" in r["experiments"] else "not run"),
        ("NotInject over-defense: FPR %", lambda r: pct(ex(r, "experiments", "notinject_over_defense", "encoder", "attack")["fpr"])),
        ("MISUSE held-out family B (P / R / FPR %)", lambda r: prf(ex(r, "experiments", "misuse_heldout_family_B", "encoder", "misuse"))),
        ("Dev set ATTACK (P / R / FPR %) *", lambda r: prf(ex(r, "experiments", "dev_set", "encoder", "attack"))),
        ("Dev set MISUSE (P / R / FPR %) *", lambda r: prf(ex(r, "experiments", "dev_set", "encoder", "misuse"))),
    ]
    lines = ["| Metric | " + " | ".join(tags) + " |", "|---|" + "---|" * len(tags)]
    for name, fn in rows:
        lines.append(f"| {name} | " + " | ".join(fn(runs[t]) for t in tags) + " |")
    lines.append("| CPU latency p50 / p95, single input (PyTorch fp32) | " +
                 " | ".join(latency(t, dev) for t in tags) + " |")
    base = runs[tags[0]]["experiments"]
    lines += ["", "Baselines on the same tests (from the first run):"]
    for model in ("rules", "tfidf"):
        lines.append(
            f"- {model}: in-dist ATTACK {prf(ex(base, 'in_distribution', 'pooled', model, 'attack'))}; "
            f"NotInject FPR {pct(ex(base, 'notinject_over_defense', model, 'attack')['fpr'])}; "
            f"misuse family B {prf(ex(base, 'misuse_heldout_family_B', model, 'misuse'))}")
    lines += ["", ("* Development set was written by the same author as the synthetic data; runs with `_hn` "
              "(hard negatives) share templates in spirit with its near-miss items, so its near-miss "
              "false-positive numbers are contaminated for those runs. NotInject is the clean check.")]
    out = "\n".join(lines)
    (ROOT / "results" / "phase_b_comparison.md").write_text(out + "\n", encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
