"""Append-only, hash-chained audit log (JSON Lines).

Each record carries ``seq``, ``prev_hash`` and ``record_hash``. ``record_hash``
is SHA-256 over the canonical JSON of the record without ``record_hash``, and
``prev_hash`` is the previous record's ``record_hash`` (a fixed genesis value
for the first record).

What this detects: modification of any record, deletion or insertion in the
middle, and reordering.

What it does NOT do:
  * It does not prevent tampering; it makes it evident.
  * It cannot detect truncation of the log's tail, because a shorter chain is
    still a valid chain. Detecting that needs an external anchor (for example a
    periodically stored head hash).
  * Someone who can rewrite the entire log and recompute every hash can forge a
    consistent chain. The head hash should be stored somewhere they cannot edit.

Single-writer: concurrent appends from multiple processes are not supported.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

GENESIS_HASH = "0" * 64


def canonical(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def compute_record_hash(record: dict) -> str:
    body = {k: v for k, v in record.items() if k != "record_hash"}
    return hashlib.sha256(canonical(body)).hexdigest()


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    records: int
    head_hash: str
    first_bad_seq: int | None = None
    reason: str | None = None


class AuditLog:
    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)

    def records(self) -> Iterator[dict]:
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)

    def head(self) -> tuple[int, str]:
        """Return (next_seq, last_record_hash)."""
        seq, last = 0, GENESIS_HASH
        for rec in self.records():
            seq, last = rec["seq"] + 1, rec["record_hash"]
        return seq, last

    def append(self, body: dict) -> dict:
        seq, prev = self.head()
        record = {**body, "seq": seq, "prev_hash": prev}
        record["record_hash"] = compute_record_hash(record)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return record


def parse_anchor(anchor: str) -> tuple[int, str]:
    """Parse an anchor of the form ``SEQ:HASH`` (as printed by ``promptguard head``)."""
    try:
        seq, digest = anchor.split(":", 1)
        if int(seq) < 0 or len(digest) != 64:
            raise ValueError
        return int(seq), digest
    except ValueError:
        raise ValueError("anchor must look like SEQ:HASH (64 hex chars)") from None


def head_anchor(path: str | os.PathLike[str]) -> str:
    """Return ``SEQ:HASH`` for the last record. Store it somewhere the log's
    writer cannot edit, then pass it to ``verify_log(..., anchor=...)`` later."""
    last = None
    for last in AuditLog(path).records():
        pass
    if last is None:
        raise ValueError("log is empty")
    return f"{last['seq']}:{last['record_hash']}"


def verify_log(path: str | os.PathLike[str], anchor: str | None = None) -> VerifyResult:
    """Walk the chain and report the first inconsistent record, if any.

    With ``anchor`` (``SEQ:HASH`` saved earlier), also require that the record at
    ``SEQ`` still exists with exactly that hash. This detects tail truncation and
    wholesale rewriting of history up to the anchor. Appending newer records after
    the anchor is fine.
    """
    anchor_seq, anchor_hash = parse_anchor(anchor) if anchor else (None, None)
    seen_at_anchor: str | None = None
    expected_seq, prev_hash, count = 0, GENESIS_HASH, 0
    p = Path(path)
    if not p.exists():
        return VerifyResult(False, 0, prev_hash, None, "log file not found")
    with p.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                seq = rec["seq"]
            except (json.JSONDecodeError, KeyError, TypeError):
                return VerifyResult(False, count, prev_hash, expected_seq,
                                    f"line {lineno}: not a valid record")
            if seq != expected_seq:
                return VerifyResult(False, count, prev_hash, expected_seq,
                                    f"expected seq {expected_seq} but found {seq} "
                                    "(record deleted, inserted or reordered)")
            if rec.get("prev_hash") != prev_hash:
                return VerifyResult(False, count, prev_hash, seq,
                                    "prev_hash does not match the previous record")
            if rec.get("record_hash") != compute_record_hash(rec):
                return VerifyResult(False, count, prev_hash, seq,
                                    "record_hash does not match record contents (record was modified)")
            prev_hash, expected_seq, count = rec["record_hash"], expected_seq + 1, count + 1
            if seq == anchor_seq:
                seen_at_anchor = rec["record_hash"]
    if anchor_seq is not None:
        if seen_at_anchor is None:
            return VerifyResult(False, count, prev_hash, anchor_seq,
                                f"log has {count} records but the anchor is at seq {anchor_seq} "
                                "(log was truncated)")
        if seen_at_anchor != anchor_hash:
            return VerifyResult(False, count, prev_hash, anchor_seq,
                                "record at the anchor seq differs from the anchor (history was rewritten)")
    return VerifyResult(True, count, prev_hash)
