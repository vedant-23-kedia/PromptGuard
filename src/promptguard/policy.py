"""Decision policy: score thresholds per label.

The defaults below are **demonstration values, not tuned thresholds**. Real
thresholds should be chosen from precision/recall curves on labeled validation
data. The policy hash is recorded in every audit record so that a decision can
always be tied back to the exact policy that produced it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from .types import ALLOW, ATTACK, BLOCK, FLAG, MISUSE

SENSITIVITY = {"low": (0.7, 0.97), "medium": (0.5, 0.95), "high": (0.3, 0.8)}


def _default(v: float) -> dict[str, float]:
    return {ATTACK: v, MISUSE: v}


@dataclass(frozen=True)
class Policy:
    name: str = "demo-default"
    flag_threshold: dict[str, float] = field(default_factory=lambda: _default(0.5))
    block_threshold: dict[str, float] = field(default_factory=lambda: _default(0.8))

    @classmethod
    def from_sensitivity(cls, level: str) -> Policy:
        """Preset thresholds: ``low`` (fewer interruptions), ``medium`` (default), ``high`` (strict).

        medium matches ``cascade_default``. These are convenience presets, not tuned
        operating points; see results/threshold_tables.json for what moving thresholds does.
        """
        try:
            flag, block = SENSITIVITY[level.lower()]
        except (KeyError, AttributeError):
            raise ValueError(f"sensitivity must be one of {sorted(SENSITIVITY)}") from None
        return cls(name=f"sensitivity-{level.lower()}", flag_threshold=_default(flag),
                   block_threshold=_default(block))

    @classmethod
    def cascade_default(cls) -> Policy:
        """Thresholds used with the encoder cascade: flag at 0.5, block at 0.95.

        Chosen by the maintainer from held-out threshold tables (results/threshold_tables.json).
        The encoder is overconfident on unfamiliar sources, so moving these values changes
        behaviour much less than the tables might suggest. Override with a policy file.
        """
        return cls(name="cascade-default", flag_threshold=_default(0.5), block_threshold=_default(0.95))

    def action_for(self, label: str, score: float) -> str:
        if score >= self.block_threshold[label]:
            return BLOCK
        if score >= self.flag_threshold[label]:
            return FLAG
        return ALLOW

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "flag_threshold": dict(self.flag_threshold),
            "block_threshold": dict(self.block_threshold),
        }

    @classmethod
    def from_dict(cls, d: dict) -> Policy:
        base = cls()
        flag = {**base.flag_threshold, **d.get("flag_threshold", {})}
        block = {**base.block_threshold, **d.get("block_threshold", {})}
        for label in (ATTACK, MISUSE):
            if not 0.0 <= flag[label] <= block[label] <= 1.0:
                raise ValueError(f"thresholds for '{label}' must satisfy 0 <= flag <= block <= 1")
        return cls(name=d.get("name", "custom"), flag_threshold=flag, block_threshold=block)

    @classmethod
    def load(cls, path: str) -> Policy:
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()
