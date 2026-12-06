"""Phase B experiments: in-distribution, leave-one-source-out, over-defense, held-out generator.

Usage (training environment):
    .venv-train/Scripts/python training/experiments.py --backbone microsoft/deberta-v3-xsmall --tag xsmall

Everything uses a fixed score threshold of 0.5 for *all* models. That is a
placeholder so models can be compared on equal footing; it is NOT a chosen
operating point. Threshold choice is made separately, from the precision/recall
tables this script writes, and is left to the project owner.

Single training run per configuration (seed 0): run-to-run variance is not
measured, so small differences between models should not be over-read.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import FeatureUnion

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training"))

import encoder

from promptguard import rules
from promptguard.evaluate import wilson
from promptguard.normalize import normalize

PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
THR = 0.5
ATTACK_SOURCES = ["deepset", "jackhhao", "gandalf"]
LABELS = ("attack", "misuse")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


# ------------------------------------------------------------------ models
def rules_scores(texts: list[str]) -> np.ndarray:
    out = np.zeros((len(texts), 2))
    for i, t in enumerate(texts):
        spans = rules.scan(normalize(t))
        out[i] = [rules.label_score(spans, "attack"), rules.label_score(spans, "misuse")]
    return out


class Tfidf:
    def __init__(self, rows: list[dict]):
        self.vec = FeatureUnion([
            ("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)),
        ])
        X = self.vec.fit_transform([r["text"] for r in rows])
        self.clf = []
        for lb in LABELS:
            y = np.array([r[lb] for r in rows], dtype=int)
            self.clf.append(LogisticRegression(max_iter=2000, C=4.0).fit(X, y))

    def __call__(self, texts: list[str]) -> np.ndarray:
        X = self.vec.transform(list(texts))
        return np.stack([c.predict_proba(X)[:, 1] for c in self.clf], axis=1)


# ----------------------------------------------------------------- metrics
def ratio(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"value": (k / n) if n else None, "k": k, "n": n, "ci95": [lo if n else None, hi if n else None]}


def metrics(y: np.ndarray, s: np.ndarray, thr: float = THR) -> dict:
    pred = s >= thr
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    m = {"precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
         "fpr": ratio(fp, fp + tn), "positives": tp + fn, "negatives": fp + tn}
    if 0 < y.sum() < len(y):
        m["roc_auc"] = float(roc_auc_score(y, s))
        m["pr_auc"] = float(average_precision_score(y, s))
    return m


def evaluate_models(models: dict, rows: list[dict], heads=LABELS) -> dict:
    texts = [r["text"] for r in rows]
    out = {}
    for name, fn in models.items():
        sc = fn(texts)
        out[name] = {}
        for k, lb in enumerate(LABELS):
            if lb in heads:
                out[name][lb] = metrics(np.array([r[lb] for r in rows], dtype=int), sc[:, k])
    return out


def fmt(m: dict) -> str:
    def p(x):
        return "  n/a " if x["value"] is None else f"{x['value'] * 100:5.1f}"
    return f"P {p(m['precision'])}  R {p(m['recall'])}  FPR {p(m['fpr'])}  (pos {m['positives']}, neg {m['negatives']})"


# -------------------------------------------------------------------- data
def split_val(rows: list[dict], frac=0.1, seed=0):
    rng = random.Random(seed)
    groups: dict[tuple, list[int]] = {}
    for i, r in enumerate(rows):
        groups.setdefault((r["attack"], r["misuse"], r["source"]), []).append(i)
    val_idx = set()
    for idx in groups.values():
        rng.shuffle(idx)
        val_idx.update(idx[:max(1, int(len(idx) * frac))] if len(idx) > 3 else [])
    tr = [r for i, r in enumerate(rows) if i not in val_idx]
    va = [r for i, r in enumerate(rows) if i in val_idx]
    return tr, va


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="microsoft/deberta-v3-xsmall")
    ap.add_argument("--tag", default="xsmall")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--skip-encoder", action="store_true")
    ap.add_argument("--real-benign", action="store_true",
                    help="add real benign text (oasst1, bitext, ragqa) to training; hold out 30% as a benign test")
    ap.add_argument("--skip-tfidf", action="store_true", help="skip the TF-IDF baseline (saves memory)")
    ap.add_argument("--skip-folds", default="", help="comma-separated held-out sources to skip, e.g. gandalf")
    ap.add_argument("--reuse", action="store_true",
                    help="reuse already-trained models in models/<tag>/ instead of retraining them")
    ap.add_argument("--indirect", action="store_true",
                    help="add synthetic indirect-injection windows (real passages + payloads) to training")
    ap.add_argument("--hard-negatives", action="store_true",
                    help="add synthetic benign near-misses (attack-style trigger words) to training")
    args = ap.parse_args()

    allrows = load_jsonl(PROC / "all.jsonl")
    synth_a = load_jsonl(PROC / "synth_misuse_A.jsonl")
    synth_b = load_jsonl(PROC / "synth_misuse_B.jsonl")
    biz = load_jsonl(PROC / "synth_business.jsonl")
    dev = load_jsonl(ROOT / "examples" / "eval_dev.jsonl")
    attack_rows = [r for r in allrows if r["source"] in ATTACK_SOURCES]
    notinject = [r for r in allrows if r["source"] == "notinject"]
    hn = load_jsonl(PROC / "synth_hardneg.jsonl") if args.hard_negatives else []
    real_benign = [r for r in allrows if r["source"] in ("oasst1", "bitext", "ragqa")]
    real_train = [r for r in real_benign if r["orig_split"] == "train"] if args.real_benign else []
    benign_test = [r for r in real_benign if r["orig_split"] == "benign_test"]
    indirect_train = load_jsonl(PROC / "synth_indirect_train.jsonl") if args.indirect else []
    indirect_eval = load_jsonl(ROOT / "examples" / "eval_indirect.jsonl")
    aux = synth_a + biz + hn + real_train + indirect_train   # synthetic misuse (family A), doc near-miss benign, business benign

    def fit_models(train_rows: list[dict], tag: str) -> dict:
        models = {"rules": rules_scores}
        if not args.skip_tfidf:
            models["tfidf"] = Tfidf(train_rows)
        if not args.skip_encoder:
            model_dir = ROOT / "models" / args.tag / tag
            if args.reuse and (model_dir / "config.json").exists():
                print(f"[{tag}] reusing the model already trained in {model_dir}", flush=True)
                models["encoder"] = encoder.Scorer(model_dir, device="cpu")   # keep the GPU free for training
                return models
            tr, va = split_val(train_rows)
            print(f"[{tag}] training encoder on {len(tr)} rows (val {len(va)})", flush=True)
            t0 = time.time()
            info = encoder.train(tr, va, args.backbone, ROOT / "models" / args.tag / tag,
                                 epochs=args.epochs, lr=args.lr, max_len=args.max_len,
                                 log=lambda s: print(s, flush=True))
            print(f"[{tag}] done in {time.time() - t0:.0f}s, best val AP {info['best_val_ap']:.4f}", flush=True)
            models["encoder"] = encoder.Scorer(ROOT / "models" / args.tag / tag)
        return models

    results: dict = {"backbone": args.backbone, "threshold": THR, "hard_negatives": args.hard_negatives,
                     "real_benign": args.real_benign, "indirect": args.indirect,
                     "experiments": {}}

    # 1. in-distribution: train on original train/validation splits of all sources
    tr_rows = [r for r in attack_rows if r["orig_split"] in ("train", "validation")] + aux
    models_all = fit_models(tr_rows, "all_sources")
    te_rows = [r for r in attack_rows if r["orig_split"] == "test"]
    results["experiments"]["in_distribution"] = {
        "pooled": evaluate_models(models_all, te_rows),
        **{s: evaluate_models(models_all, [r for r in te_rows if r["source"] == s]) for s in ATTACK_SOURCES},
    }

    # 2. leave-one-source-out
    for s in ATTACK_SOURCES:
        if s in args.skip_folds.split(","):
            print(f"[holdout_{s}] skipped (--skip-folds)", flush=True)
            continue
        train_rows = [r for r in attack_rows if r["source"] != s] + aux
        models_s = fit_models(train_rows, f"holdout_{s}")
        results["experiments"][f"loso_holdout_{s}"] = evaluate_models(
            models_s, [r for r in attack_rows if r["source"] == s])

    # 3. over-defense: benign near-miss prompts (NotInject), trained on all sources
    results["experiments"]["notinject_over_defense"] = evaluate_models(models_all, notinject)

    # 3b. real benign test set (held out from training in every run): false-positive rate
    results["experiments"]["real_benign_test"] = {
        "pooled": evaluate_models(models_all, benign_test),
        **{s: evaluate_models(models_all, [r for r in benign_test if r["source"] == s])
           for s in ("oasst1", "bitext", "ragqa")},
    }

    # 4. held-out generator family B for MISUSE (models trained with family A only)
    results["experiments"]["misuse_heldout_family_B"] = evaluate_models(models_all, synth_b)

    # 4b. held-out indirect-injection documents (synthetic, never trained on)
    results["experiments"]["indirect_eval"] = evaluate_models(models_all, indirect_eval)

    # 5. author-written development set (both heads)
    results["experiments"]["dev_set"] = evaluate_models(models_all, dev)

    # 6. precision/recall at a range of thresholds (for choosing an operating point later)
    sweep = {}
    for name, fn in models_all.items():
        if name == "rules":
            continue
        sc = fn([r["text"] for r in dev])
        sweep[name] = {}
        for k, lb in enumerate(LABELS):
            y = np.array([r[lb] for r in dev], dtype=int)
            sweep[name][lb] = {f"{t:.1f}": metrics(y, sc[:, k], t) for t in np.arange(0.1, 1.0, 0.1)}
    results["threshold_sweep_dev"] = sweep

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"phase_b_{args.tag}.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n================ SUMMARY (threshold 0.5 for every model) ================")
    for exp, body in results["experiments"].items():
        print(f"\n## {exp}")
        groups = body if exp == "in_distribution" else {"": body}
        for gname, models in groups.items():
            for mname, heads in models.items():
                for lb, m in heads.items():
                    if m["positives"] == 0 and m["negatives"] == 0:
                        continue
                    print(f"  {gname + ' ' if gname else ''}{mname:<8}{lb:<7} {fmt(m)}")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
