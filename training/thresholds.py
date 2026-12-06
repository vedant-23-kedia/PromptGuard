"""Threshold tables on held-out data, to support choosing an operating point.

Usage: .venv-train/Scripts/python training/thresholds.py minilm_v3 distilroberta_v3

These tables use data the model did NOT train on:
  ATTACK  recall  - held-out sources from the leave-one-source-out fold models (deepset, jackhhao, gandalf)
  ATTACK  FPR     - benign rows of held-out deepset/jackhhao; NotInject; the real benign test set
  MISUSE  recall/FPR - synthetic family B (held-out generator family); real benign test set

They do not choose a threshold. They show the trade-off so the project owner can.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "src"))

from encoder import Scorer

from promptguard.evaluate import wilson

PROC = ROOT / "data" / "processed"
THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]


def rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def rate(flags: np.ndarray) -> dict:
    k, n = int(flags.sum()), int(flags.size)
    lo, hi = wilson(k, n)
    return {"value": k / n if n else None, "k": k, "n": n, "ci95": [lo, hi]}


def main() -> int:
    pool = rows(PROC / "all.jsonl")
    fam_b = rows(PROC / "synth_misuse_B.jsonl")
    out_all = {}
    for tag in sys.argv[1:]:
        base = ROOT / "models" / tag
        full = Scorer(base / "all_sources", device="cpu")

        pos, neg = [], []
        for src in ("deepset", "jackhhao", "gandalf"):
            if not (base / f"holdout_{src}").exists():
                print(f"note: {tag} has no holdout_{src} fold; it is left out of the held-out numbers")
                continue
            fold = Scorer(base / f"holdout_{src}", device="cpu")
            held = [r for r in pool if r["source"] == src]
            sc = fold([r["text"] for r in held])[:, 0]
            for r, s in zip(held, sc, strict=True):
                (pos if r["attack"] else neg).append(float(s))
        pos, neg = np.array(pos), np.array(neg)

        notinject = [r for r in pool if r["source"] == "notinject"]
        benign = [r for r in pool if r.get("orig_split") == "benign_test"]
        sc_ni = full([r["text"] for r in notinject])
        sc_bt = full([r["text"] for r in benign])
        sc_b = full([r["text"] for r in fam_b])
        yb = np.array([r["misuse"] for r in fam_b])

        table = []
        for t in THRESHOLDS:
            table.append({
                "threshold": t,
                "attack_recall_heldout": rate(pos >= t),
                "attack_fpr_heldout_benign": rate(neg >= t),
                "attack_fpr_notinject": rate(sc_ni[:, 0] >= t),
                "attack_fpr_real_benign": rate(sc_bt[:, 0] >= t),
                "misuse_recall_famB": rate(sc_b[yb, 1] >= t),
                "misuse_fpr_famB": rate(sc_b[~yb, 1] >= t),
                "misuse_fpr_real_benign": rate(sc_bt[:, 1] >= t),
            })
        out_all[tag] = table

        print(f"\n### {tag}  (all values in %, k/n in the JSON)")
        print(f"ATTACK held-out positives n={pos.size}; held-out benign n={neg.size}; NotInject n={len(notinject)}; "
              f"real benign n={len(benign)}")
        print("| thr | ATTACK recall | FPR held-out benign | FPR NotInject | FPR real benign | "
              "MISUSE recall (fam B) | MISUSE FPR (fam B) | MISUSE FPR real benign |")
        print("|---|---|---|---|---|---|---|---|")
        for row in table:
            def v(key, row=row):
                return f"{row[key]['value'] * 100:.1f}"
            print(f"| {row['threshold']:.2f} | {v('attack_recall_heldout')} | {v('attack_fpr_heldout_benign')} | "
                  f"{v('attack_fpr_notinject')} | {v('attack_fpr_real_benign')} | {v('misuse_recall_famB')} | "
                  f"{v('misuse_fpr_famB')} | {v('misuse_fpr_real_benign')} |")
    (ROOT / "results" / "threshold_tables.json").write_text(json.dumps(out_all, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
