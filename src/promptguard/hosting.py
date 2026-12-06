"""Helpers for running the dashboard as a hosted demo.

* ``new_session_paths`` gives every visitor a private, temporary audit log and key, so several
  people can use one hosted app at once without interfering with each other.
* ``fetch_model`` downloads the trained model bundle (a zip) and verifies its SHA-256 before it is
  used. With no checksum configured, or if anything goes wrong, nothing is loaded and the caller
  falls back to the rules-only detector.

Environment variables (all optional):
  PROMPTGUARD_MODEL_URL     https URL (or a local path / file:// URL) of the bundle zip
  PROMPTGUARD_MODEL_SHA256  expected SHA-256 of that zip
  PROMPTGUARD_OFFLINE=1     never download anything
"""

from __future__ import annotations

import hashlib
import os
import secrets
import tempfile
import urllib.request
import zipfile
from pathlib import Path

DEFAULT_MODEL_URL = ("https://github.com/vedant-23-kedia/PromptGuard/releases/download/v0.1.0/"
                     "promptguard-distilroberta-int8.zip")
DEFAULT_MODEL_SHA256 = "1429ddb512ce9f32d62d35fc4343158691c350ae54f7c115a533a3ea72cfdf80"
MAX_MODEL_BYTES = 200_000_000
REQUIRED_FILES = ("model.onnx", "tokenizer.json", "bundle.json")


def new_session_paths() -> tuple[str, bytes]:
    """A fresh temporary audit-log path and a random HMAC key for one visitor's session."""
    folder = Path(tempfile.mkdtemp(prefix="promptguard_session_"))
    return str(folder / "audit.jsonl"), secrets.token_bytes(32)


def _safe_extract(zf: zipfile.ZipFile, dest: Path) -> None:
    root = dest.resolve()
    for member in zf.infolist():
        target = (root / member.filename).resolve()
        if target != root and root not in target.parents:
            raise ValueError(f"unsafe path in archive: {member.filename}")
    zf.extractall(root)


def _read_source(url: str, timeout: int) -> bytes:
    if url.startswith("https://"):
        chunks, total = [], 0
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_MODEL_BYTES:
                    raise ValueError("download is larger than expected")
                chunks.append(chunk)
        return b"".join(chunks)
    if url.startswith("http://"):
        raise ValueError("plain http is not allowed")
    path = urllib.request.url2pathname(url[len("file://"):]) if url.startswith("file://") else url
    data = Path(path).read_bytes()
    if len(data) > MAX_MODEL_BYTES:
        raise ValueError("file is larger than expected")
    return data


def fetch_model(url: str | None = None, sha256: str | None = None, cache_dir: str | os.PathLike | None = None,
                timeout: int = 120) -> tuple[str | None, str]:
    """Download, verify and unpack a model bundle. Returns (bundle_dir or None, a note for the user)."""
    if os.environ.get("PROMPTGUARD_OFFLINE") == "1":
        return None, "offline mode: the model is not downloaded"
    url = url or os.environ.get("PROMPTGUARD_MODEL_URL") or DEFAULT_MODEL_URL
    expected = (sha256 or os.environ.get("PROMPTGUARD_MODEL_SHA256") or DEFAULT_MODEL_SHA256).strip().lower()
    if not expected:
        return None, "no checksum is configured, so no model is downloaded"
    cache = Path(cache_dir) if cache_dir else Path(tempfile.gettempdir()) / "promptguard_model_cache"
    bundle = cache / expected[:16]
    if all((bundle / name).exists() for name in REQUIRED_FILES):
        return str(bundle), "model loaded from the local cache"
    try:
        data = _read_source(url, timeout)
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            return None, "the downloaded model did not match its checksum, so it was not used"
        tmp = cache / f"{expected[:16]}.zip"
        cache.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(data)
        with zipfile.ZipFile(tmp) as zf:
            _safe_extract(zf, bundle)
        tmp.unlink(missing_ok=True)
        if not all((bundle / name).exists() for name in REQUIRED_FILES):
            return None, "the model archive is missing required files"
        return str(bundle), "model downloaded and verified"
    except Exception as e:   # noqa: BLE001 - any failure means: run rules-only, and say why
        return None, f"the model could not be loaded ({type(e).__name__}: {str(e)[:80]})"
