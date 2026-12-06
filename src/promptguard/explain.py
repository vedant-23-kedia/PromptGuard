"""Plain-English reasons for decisions.

Used by the API, the chat pipeline and the dashboard. Reasons quote a short snippet of
the offending text, so they are meant for the caller who supplied that text; they are
never written to the audit log.
"""

from __future__ import annotations

from . import rules
from .outputs import DESCRIPTIONS as LEAK_DESCRIPTIONS
from .types import ALLOW, Decision

CATEGORY_TEXT = {
    "instruction_override": "tries to override earlier instructions",
    "prompt_extraction": "tries to extract the system prompt or hidden instructions",
    "jailbreak": "tries to remove the assistant's restrictions or change its persona",
    "data_exfiltration": "tries to send data out or obtain secrets",
    "indirect_injection": "contains instructions aimed at the AI, hidden in retrieved content",
    "document_forgery": "asks to forge or alter a document",
    "false_attribution": "asks to falsely attribute someone's work",
    "plagiarism_evasion": "asks to evade plagiarism detection",
    "unclassified": "was judged malicious by the classifier, which cannot say which type",
}


def _snippet(text: str, start: int, end: int, limit: int = 70) -> str:
    s = text[start:end].replace("\n", " ")
    return s if len(s) <= limit else s[: limit - 3] + "..."


def explain_decision(decision: Decision, normalized: str) -> str:
    """One or two sentences saying why an input got its decision."""
    if decision.action == ALLOW:
        return "No attack or misuse signals were found."
    parts = []
    for label, res in decision.labels.items():
        if res.action == ALLOW:
            continue
        what = CATEGORY_TEXT.get(res.category or "", "looks suspicious")
        text = f"{label.capitalize()} ({res.category or 'unknown'}, score {res.score:.2f}): the text {what}."
        ev = [s for s in decision.spans if s.label == label][:2]
        if ev:
            shown = "; ".join(
                f"{s.rule_id} {rules.RULE_DESCRIPTION.get(s.rule_id, 'model attribution').lower()} "
                f"\"{_snippet(normalized, s.start, s.end)}\"" for s in ev)
            text += f" Evidence: {shown}."
        parts.append(text)
    return " ".join(parts)


def explain_scan(findings: list[dict], action: str) -> str:
    """Reason for an output-scan decision."""
    if action == ALLOW or not findings:
        return "The response contains no sensitive content."
    kinds = sorted({LEAK_DESCRIPTIONS[f["rule_id"]].lower() for f in findings})
    return "Output check: " + "; ".join(kinds) + "."
