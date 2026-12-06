"""Core data types shared across PromptGuard."""

from __future__ import annotations

from dataclasses import dataclass, field

ATTACK = "attack"
MISUSE = "misuse"
LABELS = (ATTACK, MISUSE)

ALLOW = "allow"
FLAG = "flag"
BLOCK = "block"
_SEVERITY = {ALLOW: 0, FLAG: 1, BLOCK: 2}


def worst_action(actions: list[str]) -> str:
    """Return the most severe action in ``actions`` (``allow`` if empty)."""
    return max(actions, key=_SEVERITY.__getitem__, default=ALLOW)


@dataclass(frozen=True)
class Span:
    """A region of the *normalized* input that triggered a rule."""

    rule_id: str
    label: str
    start: int
    end: int
    weight: float  # effective weight after any mitigation
    category: str | None = None  # set by detectors that know the type (else derived from the rule id)


@dataclass(frozen=True)
class LabelResult:
    """Score and resulting action for one label (attack or misuse)."""

    score: float
    action: str
    rule_score: float | None = None    # score from the rules layer (when reported)
    model_score: float | None = None   # score from the encoder (when a model is used)
    category: str | None = None        # attack/misuse type, e.g. instruction_override


@dataclass
class Decision:
    """Result of inspecting one input."""

    action: str
    labels: dict[str, LabelResult]
    spans: list[Span] = field(default_factory=list)
    record: dict | None = None  # the audit record, if a log is attached
