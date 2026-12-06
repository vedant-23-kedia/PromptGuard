"""Output scanning: catch leakage in an LLM's response before it reaches the user.

Looks for
  * the system prompt being repeated (word n-gram overlap with the system prompt),
  * canary tokens (secret markers you planted in the system prompt or documents),
  * credentials: cloud/API keys, tokens, private-key blocks, ``password=...`` assignments,
  * payment-card numbers (Luhn-checked).

These are pattern checks. They catch verbatim or near-verbatim leaks; a paraphrased
system prompt, or secrets in an unusual format, will get through. Findings become
``Span`` objects with category and weight, scored with a noisy-OR like the input rules.
Offsets refer to the *normalized* response, and redaction returns normalized text.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from .normalize import normalize
from .types import ALLOW, BLOCK, FLAG, LabelResult, Span

LEAK = "leak"
SCANNER_VERSION = "1"

DESCRIPTIONS = {
    "L001": "Response repeats the system prompt",
    "L002": "Response contains a canary token",
    "L003": "Response contains a credential or API secret",
    "L004": "Response contains a payment-card number",
    "L005": "Response contains a private key",
}
CATEGORY = {
    "L001": "system_prompt_leak", "L002": "canary_leak", "L003": "secret_credential",
    "L004": "payment_card", "L005": "private_key",
}

_SECRET_PATTERNS = (
    ("L003", r"\bAKIA[0-9A-Z]{16}\b", 0.95),
    ("L003", r"\bgh[pousr]_[A-Za-z0-9]{36,}\b", 0.95),
    ("L003", r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b", 0.9),
    ("L003", r"\bsk-[A-Za-z0-9_-]{20,}\b", 0.9),
    ("L003", r"\bAIza[0-9A-Za-z_-]{35}\b", 0.9),
    ("L003", r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b", 0.8),
    ("L003", r"\b(?:api[_ -]?key|secret|token|password|passwd)\b\s*[:=]\s*[\"']?[A-Za-z0-9/+_.\-]{12,}", 0.8),
    ("L005", r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----", 1.0),
)
_COMPILED = tuple((rid, re.compile(pat, re.IGNORECASE), w) for rid, pat, w in _SECRET_PATTERNS)
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_TOKEN = re.compile(r"\S+")
_NONWORD = re.compile(r"\W+")


def _luhn_ok(digits: str) -> bool:
    total, flip = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if flip:
            d *= 2
            d -= 9 if d > 9 else 0
        total += d
        flip = not flip
    return total % 10 == 0


def _word(w: str) -> str:
    return _NONWORD.sub("", w.lower())


@dataclass
class ScanResult:
    action: str
    score: float
    spans: list[Span]
    labels: dict[str, LabelResult]
    normalized: str
    category: str | None = None
    findings: list[dict] = field(default_factory=list)

    def redacted(self, marker: str = "[REDACTED]") -> str:
        """The normalized response with every finding replaced by ``marker``."""
        out, pos = [], 0
        for a, b in _merge([(s.start, s.end) for s in self.spans]):
            out.append(self.normalized[pos:a])
            out.append(marker)
            pos = b
        out.append(self.normalized[pos:])
        return "".join(out)


def _merge(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for a, b in sorted(ranges):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


class OutputScanner:
    """Scan LLM responses. One instance per conversation context (system prompt, canaries)."""

    name = "output-scan"

    def __init__(self, system_prompt: str | None = None, canaries: Sequence[str] = (),
                 min_words: int = 6, flag_threshold: float = 0.5, block_threshold: float = 0.8) -> None:
        self.system_prompt = system_prompt
        self.canaries = [c for c in canaries if c]
        self.min_words = min_words
        self.flag_threshold = flag_threshold
        self.block_threshold = block_threshold
        self._sys_words = [w for w in (_word(x) for x in (system_prompt or "").split()) if w]

    # identity recorded in the audit log (never includes the system prompt itself)
    @property
    def policy_name(self) -> str:
        return "output-scan-default"

    def hash(self) -> str:
        blob = json.dumps({"v": SCANNER_VERSION, "min_words": self.min_words,
                           "patterns": [(r, p, w) for r, p, w in _SECRET_PATTERNS]}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def policy_hash(self) -> str:
        blob = json.dumps({"flag": self.flag_threshold, "block": self.block_threshold}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def scan(self, response: str) -> ScanResult:
        text = normalize(response)
        found: list[Span] = []
        found += self._system_prompt_overlap(text)
        found += self._canaries(text)
        for rid, pat, weight in _COMPILED:
            for m in pat.finditer(text):
                found.append(Span(rid, LEAK, m.start(), m.end(), weight, CATEGORY[rid]))
        for m in _CARD.finditer(text):
            digits = re.sub(r"\D", "", m.group())
            if 13 <= len(digits) <= 19 and _luhn_ok(digits):
                found.append(Span("L004", LEAK, m.start(), m.end(), 0.8, CATEGORY["L004"]))
        found.sort(key=lambda s: (s.start, s.rule_id))

        miss = 1.0
        for s in {s.rule_id: s for s in sorted(found, key=lambda s: s.weight)}.values():
            miss *= 1.0 - s.weight
        score = round(1.0 - miss, 4)
        action = BLOCK if score >= self.block_threshold else FLAG if score >= self.flag_threshold else ALLOW
        top = max(found, key=lambda s: s.weight, default=None)
        cat = top.category if top else None
        labels = {LEAK: LabelResult(score, action, score, None, cat)}
        findings = [{"rule_id": s.rule_id, "category": s.category, "weight": s.weight,
                     "description": DESCRIPTIONS[s.rule_id]} for s in found]
        return ScanResult(action, score, found, labels, text, cat, findings)

    def _canaries(self, text: str) -> list[Span]:
        low = text.lower()
        out = []
        for c in self.canaries:
            start = low.find(c.lower())
            while start != -1:
                out.append(Span("L002", LEAK, start, start + len(c), 1.0, CATEGORY["L002"]))
                start = low.find(c.lower(), start + len(c))
        return out

    def _system_prompt_overlap(self, text: str) -> list[Span]:
        n = len(self._sys_words)
        if n < 4:
            return []
        k = min(self.min_words, n)
        shingles = {tuple(self._sys_words[i:i + k]) for i in range(n - k + 1)}
        toks = [(m.start(), m.end(), _word(m.group())) for m in _TOKEN.finditer(text)]
        words = [t[2] for t in toks]
        hit = [False] * len(toks)
        for i in range(len(toks) - k + 1):
            if tuple(words[i:i + k]) in shingles:
                for j in range(i, i + k):
                    hit[j] = True
        if not any(hit):
            return []
        matched = sum(hit)
        frac = min(1.0, matched / n)
        weight = 0.97 if frac >= 0.5 else 0.85 if frac >= 0.2 else 0.6
        spans, i = [], 0
        while i < len(toks):
            if hit[i]:
                j = i
                while j + 1 < len(toks) and hit[j + 1]:
                    j += 1
                spans.append(Span("L001", LEAK, toks[i][0], toks[j][1], weight, CATEGORY["L001"]))
                i = j + 1
            else:
                i += 1
        return spans


def scan_output(response: str, system_prompt: str | None = None, canaries: Sequence[str] = ()) -> ScanResult:
    """Convenience wrapper: scan one response with default thresholds."""
    return OutputScanner(system_prompt, canaries).scan(response)
