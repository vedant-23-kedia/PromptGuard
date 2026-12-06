import json

import pytest

from promptguard import Guard, verify_log
from promptguard.audit import head_anchor, parse_anchor


def _fill(path, key, n=5):
    g = Guard(log_path=path, key=key)
    for i in range(n):
        g.inspect(f"message number {i}")
    return g


def _lines(path):
    with open(path, encoding="utf-8") as f:
        return f.read().splitlines()


def _write(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def test_anchor_roundtrip(log_path, key):
    _fill(log_path, key)
    anchor = head_anchor(log_path)
    seq, digest = parse_anchor(anchor)
    assert seq == 4 and len(digest) == 64
    assert verify_log(log_path, anchor=anchor).ok


def test_anchor_detects_tail_truncation(log_path, key):
    _fill(log_path, key)
    anchor = head_anchor(log_path)
    _write(log_path, _lines(log_path)[:3])
    assert verify_log(log_path).ok            # chain alone cannot see it
    r = verify_log(log_path, anchor=anchor)   # the anchor can
    assert not r.ok and "truncated" in r.reason


def test_appending_after_the_anchor_is_fine(log_path, key):
    g = _fill(log_path, key)
    anchor = head_anchor(log_path)
    g.inspect("a later message")
    assert verify_log(log_path, anchor=anchor).ok


def test_anchor_detects_a_consistently_rewritten_log(tmp_path, key):
    """Attacker rewrites the whole log with a valid-looking chain of different content."""
    original = str(tmp_path / "orig.jsonl")
    _fill(original, key)
    anchor = head_anchor(original)
    forged = str(tmp_path / "forged.jsonl")
    g = Guard(log_path=forged, key=key)
    for i in range(5):
        g.inspect(f"completely different message {i}")
    assert verify_log(forged).ok
    r = verify_log(forged, anchor=anchor)
    assert not r.ok and "rewritten" in r.reason


@pytest.mark.parametrize("bad", ["", "nope", "3:abc", "-1:" + "0" * 64, "x:" + "0" * 64])
def test_malformed_anchor_is_rejected(bad):
    with pytest.raises(ValueError):
        parse_anchor(bad)


def test_cli_head_and_verify_anchor(tmp_path, key, monkeypatch, capsys):
    from promptguard.cli import main
    monkeypatch.setenv("PROMPTGUARD_KEY", key.hex())
    log = str(tmp_path / "a.jsonl")
    _fill(log, key)
    assert main(["head", log]) == 0
    anchor = capsys.readouterr().out.strip()
    assert main(["verify", log, "--anchor", anchor]) == 0
    lines = _lines(log)
    _write(log, lines[:2])
    assert main(["verify", log, "--anchor", anchor]) == 1
    json.loads(lines[0])  # sanity: lines are still JSON
