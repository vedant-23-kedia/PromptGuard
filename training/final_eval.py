"""Evaluate the deployed configuration through the package's own evaluation harness.

Usage: .venv-train/Scripts/python training/final_eval.py models/promptguard-distilroberta-int8

Compares three detectors under their natural policies ("detected" = flag or block):
  rules     - regex baseline, demo policy (flag 0.5 / block 0.8)
  model     - encoder only, cascade-default policy (flag 0.5 / block 0.95)
  cascade   - max(rules, encoder), cascade-default policy   <- the shipped configuration

Test sets (none were used for threshold selection):
  in-distribution test split of the attack sources (the model trained on their train splits)
  NotInject (benign near-misses, never trained on)
  real benign test set (oasst1 / bitext / ragqa, 30% held out from training)
  synthetic MISUSE family B (held-out generator family)
  author-written development set (same author as the synthetic data: optimistic for MISUSE)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from promptguard.detectors import CascadeDetector, RulesDetector
from promptguard.evaluate import run_eval
from promptguard.policy import Policy

PROC = ROOT / "data" / "processed"


class ModelOnly(CascadeDetector):
    """Encoder scores only (rules ignored); used to show what the rules add."""

    name = "model"

    def detect(self, normalized):
        scores, spans, details = super().detect(normalized)
        probs = self.model([normalized])[0]
        scores = {"attack": round(float(probs[0]), 4), "misuse": round(float(probs[1]), 4)}
        return scores, [s for s in spans if s.rule_id.startswith("MODEL")], details


def write(name: str, rows: list[dict]) -> str:
    p = PROC / f"eval_{name}.jsonl"
    p.write_text("\n".join(json.dumps({"text": r["text"], "attack": bool(r["attack"]),
                                        "misuse": bool(r["misuse"]), "tag": r.get("source", name)})
                           for r in rows) + "\n", encoding="utf-8")
    return str(p)


def main() -> int:
    bundle = sys.argv[1]
    pool = [json.loads(x) for x in (PROC / "all.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    fam_b = [json.loads(x) for x in (PROC / "synth_misuse_B.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    sets = {
        "in_distribution_test": write("indist", [r for r in pool if r["source"] in ("deepset", "jackhhao", "gandalf")
                                                  and r["orig_split"] == "test"]),
        "notinject": write("notinject", [r for r in pool if r["source"] == "notinject"]),
        "real_benign_test": write("real_benign", [r for r in pool if r.get("orig_split") == "benign_test"]),
        "misuse_family_B": write("famB", fam_b),
        "dev_set": str(ROOT / "examples" / "eval_dev.jsonl"),
        "indirect_documents": str(ROOT / "examples" / "eval_indirect.jsonl"),
    }
    cascade = CascadeDetector.from_bundle(bundle)
    configs = {
        "rules": (RulesDetector(), Policy()),
        "model": (ModelOnly(cascade.model), Policy.cascade_default()),
        "cascade": (cascade, Policy.cascade_default()),
    }
    out: dict = {"bundle": bundle, "detected_means": "flag or block", "results": {}}
    for sname, path in sets.items():
        out["results"][sname] = {}
        for cname, (det, pol) in configs.items():
            r = run_eval(path, pol, at="flag", detector=det)
            out["results"][sname][cname] = {"n": r.n, **r.per_label}
    (ROOT / "results" / "final_eval.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")

    def cell(m: dict) -> str:
        def p(x):
            return "-" if x["value"] is None or x["value"] != x["value"] else f"{x['value'] * 100:.1f}"
        return f"{p(m['precision'])}/{p(m['recall'])}/{p(m['false_positive_rate'])}"

    print("P / R / FPR in %  ('-' = undefined because the set has no such examples)")
    print("| Test | label | rules | model only | cascade (shipped) | pos / neg |")
    print("|---|---|---|---|---|---|")
    for sname, res in out["results"].items():
        for lb in ("attack", "misuse"):
            m = res["cascade"][lb]
            if m["positives"] == 0 and m["negatives"] == 0:
                continue
            if m["positives"] == 0 and lb == "misuse" and sname in ("in_distribution_test",):
                continue
            print(f"| {sname} | {lb} | {cell(res['rules'][lb])} | {cell(res['model'][lb])} | "
                  f"{cell(res['cascade'][lb])} | {m['positives']} / {m['negatives']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
