import pytest

KEY = bytes.fromhex("00" * 32)


@pytest.fixture
def key():
    return KEY


@pytest.fixture
def log_path(tmp_path):
    return str(tmp_path / "audit.jsonl")
