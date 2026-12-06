"""Hash-verified deferred replay.

The audit log stores only keyed digests of inputs, so it cannot be replayed by
itself. Replay works like this:

  1. The log's hash chain is verified first. A broken chain aborts the replay.
  2. The operator re-supplies the original inputs from their own systems.
  3. Each supplied input is normalized and its keyed digest is compared with the
     digest recorded in the log. Only inputs that match a logged record are
     re-evaluated; everything else is reported, never silently included.
  4. Matched inputs are re-evaluated under a candidate policy (and the current
     detector) and compared with the original decision.

The report is anchored to the log by including the head hash and sequence
number, and carries its own hash so that later edits to the report are visible.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .audit import AuditLog, canonical, verify_log
from .detectors import Detector, RulesDetector
from .guard import evaluate
from .keys import keyed_digest
from .normalize import NORMALIZER_VERSION, normalize
from .policy import Policy


class ReplayError(Exception):
    """Raised when replay cannot proceed (for example a broken chain)."""


def _load_inputs(path: str) -> list[dict]:
    items = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict) or "text" not in obj:
                raise ReplayError(f"{path}:{n}: each line must be an object with a 'text' field")
            items.append(obj)
    return items


def replay(log_path: str, inputs_path: str, policy: Policy, key: bytes,
           detector: Detector | None = None) -> dict:
    vr = verify_log(log_path)
    if not vr.ok:
        raise ReplayError(
            f"refusing to replay: audit chain is invalid at seq {vr.first_bad_seq}: {vr.reason}")

    all_records = list(AuditLog(log_path).records())
    records = [r for r in all_records if r.get("direction", "input") == "input"]
    by_id = {r["record_id"]: r for r in records}
    by_digest: dict[str, list[dict]] = {}
    for r in records:
        by_digest.setdefault(r["input_digest"], []).append(r)

    entries: list[dict] = []
    digest_mismatch: list[dict] = []
    unknown_record_id: list[str] = []
    not_in_log = 0
    matched_ids: set[str] = set()

    for item in _load_inputs(inputs_path):
        normalized = normalize(item["text"])
        digest = keyed_digest(key, normalized)
        hint = item.get("record_id")
        if hint is not None:
            rec = by_id.get(hint)
            if rec is None:
                unknown_record_id.append(hint)
                continue
            if rec["input_digest"] != digest:
                digest_mismatch.append({"record_id": hint, "seq": rec["seq"]})
                continue
            candidates = [rec]
        else:
            candidates = by_digest.get(digest, [])
            if not candidates:
                not_in_log += 1
                continue
        action, labels, _spans = evaluate(normalized, policy, detector)
        for rec in candidates:
            if rec["record_id"] in matched_ids:
                continue
            matched_ids.add(rec["record_id"])
            entries.append({
                "record_id": rec["record_id"],
                "seq": rec["seq"],
                "old_decision": rec["decision"],
                "new_decision": action,
                "changed": rec["decision"] != action,
                "old_scores": {k: v["score"] for k, v in rec["labels"].items()},
                "new_scores": {k: v.score for k, v in labels.items()},
            })

    no_input = [r["record_id"] for r in records if r["record_id"] not in matched_ids]
    old_policies = sorted({r["policy_hash"] for r in records})
    old_detectors = sorted({r["model_artifact_hash"] for r in records})
    old_normalizers = sorted({r["normalizer_version"] for r in records})
    entries.sort(key=lambda e: e["seq"])

    report = {
        "log_head_seq": vr.records - 1,
        "log_head_hash": vr.head_hash,
        "log_records": vr.records,
        "new_policy_hash": policy.hash(),
        "new_policy_name": policy.name,
        "original_policy_hashes": old_policies,
        "detector_changed": old_detectors != [(detector or RulesDetector()).hash()],
        "normalizer_changed": old_normalizers != [NORMALIZER_VERSION],
        "summary": {
            "replayed": len(entries),
            "changed": sum(e["changed"] for e in entries),
            "unchanged": sum(not e["changed"] for e in entries),
            "digest_mismatch": len(digest_mismatch),
            "unknown_record_id": len(unknown_record_id),
            "supplied_but_not_in_log": not_in_log,
            "logged_without_supplied_input": len(no_input),
            "output_records_skipped": len(all_records) - len(records),
        },
        "entries": entries,
        "digest_mismatch": digest_mismatch,
        "unknown_record_id": unknown_record_id,
        "logged_without_supplied_input": no_input,
    }
    report["report_hash"] = hashlib.sha256(canonical(report)).hexdigest()
    return report


def write_report(report: dict, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
