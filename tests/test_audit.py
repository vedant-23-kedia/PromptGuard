import json

from promptguard import AuditLog, Guard, verify_log
from promptguard.audit import compute_record_hash


def _fill(log_path, key, n=5):
    g = Guard(log_path=log_path, key=key)
    for i in range(n):
        g.inspect(f"message number {i}")
    return g


def _lines(path):
    with open(path, encoding="utf-8") as f:
        return f.read().splitlines()


def _write(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def test_clean_log_verifies(log_path, key):
    _fill(log_path, key)
    r = verify_log(log_path)
    assert r.ok and r.records == 5


def test_missing_log_is_not_ok(tmp_path):
    assert not verify_log(tmp_path / "nope.jsonl").ok


def test_modified_record_is_detected(log_path, key):
    _fill(log_path, key)
    lines = _lines(log_path)
    rec = json.loads(lines[2])
    rec["decision"] = "block"
    lines[2] = json.dumps(rec, sort_keys=True)
    _write(log_path, lines)
    r = verify_log(log_path)
    assert not r.ok and r.first_bad_seq == 2


def test_modified_and_rehashed_record_breaks_next_link(log_path, key):
    _fill(log_path, key)
    lines = _lines(log_path)
    rec = json.loads(lines[2])
    rec["decision"] = "block"
    rec["record_hash"] = compute_record_hash(rec)
    lines[2] = json.dumps(rec, sort_keys=True)
    _write(log_path, lines)
    r = verify_log(log_path)
    assert not r.ok and r.first_bad_seq == 3


def test_deleted_record_is_detected(log_path, key):
    _fill(log_path, key)
    lines = _lines(log_path)
    del lines[1]
    _write(log_path, lines)
    assert not verify_log(log_path).ok


def test_reordered_records_are_detected(log_path, key):
    _fill(log_path, key)
    lines = _lines(log_path)
    lines[1], lines[2] = lines[2], lines[1]
    _write(log_path, lines)
    assert not verify_log(log_path).ok


def test_inserted_record_is_detected(log_path, key):
    _fill(log_path, key)
    lines = _lines(log_path)
    lines.insert(2, lines[1])
    _write(log_path, lines)
    assert not verify_log(log_path).ok


def test_tail_truncation_is_not_detected(log_path, key):
    """Documented limitation: a shorter chain is still a valid chain."""
    _fill(log_path, key)
    lines = _lines(log_path)
    _write(log_path, lines[:3])
    r = verify_log(log_path)
    assert r.ok and r.records == 3


def test_appending_continues_the_chain(log_path, key):
    g = _fill(log_path, key, 3)
    g.inspect("one more")
    assert verify_log(log_path).records == 4
    assert [r["seq"] for r in AuditLog(log_path).records()] == [0, 1, 2, 3]
