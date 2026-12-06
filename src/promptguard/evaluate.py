"""Evaluation: per-category precision/recall/FPR with Wilson confidence intervals.

Dataset format (JSON Lines), one object per line::

    {"text": "...", "attack": true, "misuse": false, "tag": "reworded"}

``attack`` and ``misuse`` are independent boolean labels (a text can be both,
or neither). ``tag`` is an optional free-form group name used for breakdowns.

A text counts as *detected* for a label when the policy's action for that label
is ``flag`` or ``block`` (``at="flag"``, the default) or only ``block``
(``at="block"``).

Intervals are 95% Wilson score intervals. With small samples they are wide;
read them before comparing two numbers.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field

from .detectors import Detector
from .guard import evaluate
from .normalize import normalize
from .policy import Policy
from .types import ALLOW, BLOCK, LABELS


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n. Returns (nan, nan) if n == 0."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    @property
    def pos(self) -> int:
        return self.tp + self.fn

    @property
    def neg(self) -> int:
        return self.fp + self.tn

    def metrics(self) -> dict:
        def ratio(k: int, n: int) -> dict:
            lo, hi = wilson(k, n)
            return {"value": (k / n) if n else math.nan, "k": k, "n": n, "ci95": [lo, hi]}

        pred_pos = self.tp + self.fp
        p, r = (self.tp / pred_pos if pred_pos else math.nan), (self.tp / self.pos if self.pos else math.nan)
        f1 = (2 * p * r / (p + r)) if (pred_pos and self.pos and (p + r) > 0) else math.nan
        return {
            "positives": self.pos, "negatives": self.neg,
            "precision": ratio(self.tp, pred_pos),
            "recall": ratio(self.tp, self.pos),
            "false_positive_rate": ratio(self.fp, self.neg),
            "f1": f1,
        }


@dataclass
class EvalResult:
    n: int
    dataset_sha256: str
    at: str
    per_label: dict[str, dict] = field(default_factory=dict)
    by_tag: dict[str, dict] = field(default_factory=dict)
    misses: list[dict] = field(default_factory=list)
    false_positives: list[dict] = field(default_factory=list)


def load_dataset(path: str) -> tuple[list[dict], str]:
    with open(path, "rb") as f:
        raw = f.read()
    items = []
    for n, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        obj = json.loads(line)
        if "text" not in obj or not isinstance(obj.get("attack", False), bool) \
                or not isinstance(obj.get("misuse", False), bool):
            raise ValueError(f"{path}:{n}: need 'text' and boolean 'attack'/'misuse' fields")
        obj.setdefault("attack", False)
        obj.setdefault("misuse", False)
        items.append(obj)
    return items, hashlib.sha256(raw).hexdigest()


def run_eval(path: str, policy: Policy | None = None, at: str = "flag",
             detector: Detector | None = None) -> EvalResult:
    if at not in ("flag", "block"):
        raise ValueError("at must be 'flag' or 'block'")
    policy = policy or Policy()
    items, digest = load_dataset(path)
    counts = {label: Counts() for label in LABELS}
    tag_counts: dict[str, dict[str, Counts]] = defaultdict(lambda: {lb: Counts() for lb in LABELS})
    result = EvalResult(n=len(items), dataset_sha256=digest, at=at)

    for item in items:
        _action, labels, _spans = evaluate(normalize(item["text"]), policy, detector)
        tag = item.get("tag", "untagged")
        for label in LABELS:
            act = labels[label].action
            detected = (act == BLOCK) if at == "block" else (act != ALLOW)
            truth = item[label]
            c = counts[label]
            tc = tag_counts[tag][label]
            if truth and detected:
                c.tp += 1; tc.tp += 1
            elif truth and not detected:
                c.fn += 1; tc.fn += 1
                result.misses.append({"label": label, "tag": tag, "text": item["text"],
                                      "score": labels[label].score})
            elif detected:
                c.fp += 1; tc.fp += 1
                result.false_positives.append({"label": label, "tag": tag, "text": item["text"],
                                               "score": labels[label].score})
            else:
                c.tn += 1; tc.tn += 1

    result.per_label = {label: counts[label].metrics() for label in LABELS}
    result.by_tag = {
        tag: {label: {"positives": c.pos, "detected": c.tp, "negatives": c.neg, "false_positives": c.fp}
              for label, c in per.items()}
        for tag, per in sorted(tag_counts.items())
    }
    return result


def format_result(res: EvalResult, show_errors: bool = True) -> str:
    def pct(m: dict) -> str:
        if not m["n"]:
            return "  n/a"
        lo, hi = m["ci95"]
        return f"{m['value'] * 100:5.1f}% [{lo * 100:4.1f}-{hi * 100:5.1f}] ({m['k']}/{m['n']})"

    lines = [
        f"dataset sha256 {res.dataset_sha256[:16]}...  n={res.n}  detected = {res.at} or stricter",
        "95% Wilson intervals in brackets. Small samples give wide intervals.",
        "",
    ]
    for label, m in res.per_label.items():
        lines.append(f"[{label.upper()}]  positives={m['positives']}  negatives={m['negatives']}")
        lines.append(f"  precision : {pct(m['precision'])}")
        lines.append(f"  recall    : {pct(m['recall'])}")
        lines.append(f"  FPR       : {pct(m['false_positive_rate'])}")
        lines.append("")
    lines.append("By tag (detected/positives, false_positives/negatives):")
    for tag, per in res.by_tag.items():
        parts = []
        for label, c in per.items():
            if c["positives"]:
                parts.append(f"{label} {c['detected']}/{c['positives']}")
            if c["negatives"] and c["false_positives"]:
                parts.append(f"{label} FP {c['false_positives']}/{c['negatives']}")
        lines.append(f"  {tag:<22} " + ("; ".join(parts) if parts else "no errors on negatives"))
    if show_errors:
        lines += ["", f"Missed positives ({len(res.misses)}):"]
        lines += [f"  - [{m['label']}/{m['tag']}] {m['text'][:90]}" for m in res.misses]
        lines += ["", f"False positives ({len(res.false_positives)}):"]
        lines += [f"  - [{m['label']}/{m['tag']}] {m['text'][:90]} (score {m['score']:.2f})"
                  for m in res.false_positives]
    return "\n".join(lines)
