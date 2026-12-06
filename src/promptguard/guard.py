"""The Guard: normalize, detect, apply policy, and (optionally) write an audit record."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import datetime, timezone

from . import rules
from .audit import AuditLog
from .detectors import Detector, RulesDetector
from .keys import keyed_digest, load_key
from .normalize import NORMALIZER_VERSION, normalize
from .policy import Policy
from .types import LABELS, Decision, LabelResult, Span, worst_action

SCHEMA_VERSION = 3
_DEFAULT_DETECTOR = RulesDetector()


def evaluate(normalized: str, policy: Policy,
             detector: Detector | None = None) -> tuple[str, dict[str, LabelResult], list[Span]]:
    """Pure detection + policy step on already-normalized text.

    Shared by live inspection and replay so both are guaranteed to apply the
    same logic.
    """
    scores, spans, details = (detector or _DEFAULT_DETECTOR).detect(normalized)
    labels: dict[str, LabelResult] = {}
    for label in LABELS:
        score = scores[label]
        labels[label] = LabelResult(score, policy.action_for(label, score),
                                    details[label].get("rule_score"), details[label].get("model_score"),
                                    details[label].get("category"))
    return worst_action([r.action for r in labels.values()]), labels, spans


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _mark_indirect(labels: dict[str, LabelResult]) -> dict[str, LabelResult]:
    """In retrieved documents an attack is by definition an *indirect* injection."""
    a = labels["attack"]
    if a.action != "allow":
        labels = {**labels, "attack": LabelResult(a.score, a.action, a.rule_score, a.model_score,
                                                   "indirect_injection")}
    return labels


def _label_record(v: LabelResult) -> dict:
    rec = {"score": v.score, "action": v.action}
    if v.rule_score is not None:
        rec["rule_score"] = v.rule_score
    if v.model_score is not None:
        rec["model_score"] = v.model_score
    if v.category is not None:
        rec["category"] = v.category
    return rec


class Guard:
    """Inspect text and optionally record each decision in a hash-chained log.

    Privacy: by default the log stores only keyed digests, lengths, scores and
    span offsets. The raw input and span text are stored only if ``store_raw``
    is explicitly enabled.
    """

    def __init__(
        self,
        policy: Policy | None = None,
        log_path: str | None = None,
        detector: Detector | None = None,
        key: bytes | None = None,
        store_raw: bool = False,
        clock: Callable[[], str] = _utc_now,
    ) -> None:
        self.detector = detector or _DEFAULT_DETECTOR
        self.policy = policy or (Policy() if isinstance(self.detector, RulesDetector)
                                 else Policy.cascade_default())
        self.log = AuditLog(log_path) if log_path else None
        self.key = key if key is not None else (load_key() if log_path else b"")
        self.store_raw = store_raw
        self._clock = clock

    def inspect(self, text: str, source_type: str = "user", policy: Policy | None = None) -> Decision:
        """Inspect one input. ``policy`` overrides the guard's policy for this call only."""
        normalized = normalize(text)
        pol = policy or self.policy
        action, labels, spans = evaluate(normalized, pol, self.detector)
        if source_type == "retrieved_context":
            labels = _mark_indirect(labels)
        decision = Decision(action, labels, spans)
        decision.record = self.record(
            normalized, action, labels, spans, source_type=source_type, direction="input",
            detector_name=self.detector.name, detector_hash=self.detector.hash(),
            policy_name=pol.name, policy_hash=pol.hash())
        return decision

    def record(self, normalized: str, action: str, labels: dict[str, LabelResult], spans: list[Span], *,
               source_type: str, direction: str, detector_name: str, detector_hash: str,
               policy_name: str, policy_hash: str) -> dict | None:
        """Append one decision (an input scan or an output scan) to the audit log, if one is attached."""
        if self.log is None:
            return None
        explanation = []
        for s in spans:
            item = {
                "rule_id": s.rule_id, "label": s.label, "start": s.start, "end": s.end,
                "weight": s.weight, "category": s.category or rules.category_of(s.rule_id),
                "span_digest": keyed_digest(self.key, normalized[s.start:s.end]),
            }
            if self.store_raw:
                item["span_text"] = normalized[s.start:s.end]
            explanation.append(item)
        body = {
            "schema_version": SCHEMA_VERSION,
            "record_id": str(uuid.uuid4()),
            "timestamp": self._clock(),
            "direction": direction,
            "source_type": source_type,
            "input_digest": keyed_digest(self.key, normalized),
            "input_length": len(normalized),
            "normalizer_version": NORMALIZER_VERSION,
            "detector": detector_name,
            "model_artifact_hash": detector_hash,
            "policy_hash": policy_hash,
            "policy_name": policy_name,
            "decision": action,
            "labels": {k: _label_record(v) for k, v in labels.items()},
            "explanation": explanation,
        }
        if self.store_raw:
            body["raw_input"] = normalized
        return self.log.append(body)
