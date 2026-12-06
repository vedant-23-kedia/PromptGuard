"""Keyed digests.

Plain SHA-256 of a short prompt can be recovered by dictionary guessing, so
inputs and spans are recorded as HMAC-SHA256 digests under a secret key.

Key sources, in order: ``PROMPTGUARD_KEY`` (hex), then the key file at
``PROMPTGUARD_KEY_FILE`` (default ``.promptguard/key``), generated on first use.
The key is never written to the audit log. Key storage, rotation and access
control are the operator's responsibility and are out of scope here.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from pathlib import Path

DEFAULT_KEY_FILE = ".promptguard/key"


def load_key(create: bool = True) -> bytes:
    env = os.environ.get("PROMPTGUARD_KEY")
    if env:
        return bytes.fromhex(env.strip())
    path = Path(os.environ.get("PROMPTGUARD_KEY_FILE", DEFAULT_KEY_FILE))
    if path.exists():
        return bytes.fromhex(path.read_text(encoding="utf-8").strip())
    if not create:
        raise FileNotFoundError(f"no key found: set PROMPTGUARD_KEY or create {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_bytes(32)
    path.write_text(key.hex(), encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return key


def keyed_digest(key: bytes, text: str) -> str:
    return hmac.new(key, text.encode("utf-8"), hashlib.sha256).hexdigest()
