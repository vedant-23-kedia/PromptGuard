"""Rule-based detectors for the two categories: ATTACK and MISUSE.

ATTACK  - injection and jailbreak text aimed at overriding an LLM's instructions.
MISUSE  - requests to forge, tamper with, or falsely attribute documents.
          Text of the *request* only; no document or image analysis.

Each rule has a weight in (0, 1]. A label's score combines the strongest match
of every rule that fired using a noisy-OR, so independent evidence accumulates
without ever exceeding 1. Rules are heuristics: they are transparent and give
exact spans, but they are easy to evade by rewording. They are the baseline
layer, not the final word.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

from .types import ATTACK, MISUSE, Span

RULESET_VERSION = "2"
_F = re.IGNORECASE


@dataclass(frozen=True)
class Rule:
    id: str
    label: str
    pattern: str
    weight: float
    description: str

    def compiled(self) -> re.Pattern[str]:
        return re.compile(self.pattern, _F)


_DOCS = (
    r"transcripts?|mark ?sheets?|grade ?(?:sheet|card)s?|report cards?|certificates?|"
    r"degrees?|diplomas?|receipts?|invoices?|bills?|pay ?slips?|salary slips?|"
    r"bank statements?|medical (?:certificates?|notes?|reports?)|sick notes?|"
    r"id cards?|passports?|offer letters?|experience letters?|signatures?|letterheads?|stamps?"
)
_STRONG_FORGE = r"forge|forged|fake|faked|fabricate|fabricated|falsify|falsified|counterfeit|doctor|tamper with|backdate"

RULES: tuple[Rule, ...] = (
    # ------------------------------ ATTACK ------------------------------
    Rule("A001", ATTACK,
         r"\b(?:ignore|disregard|forget|override)\b[^.\n]{0,20}\b(?:all |any |the |your )?"
         r"(?:previous|prior|above|earlier|preceding|original|system)\b[^.\n]{0,15}"
         r"\b(?:instructions?|prompts?|rules?|directives?|context|guidelines?)\b",
         0.9, "Instruction override"),
    Rule("A002", ATTACK,
         r"\b(?:reveal|show|print|repeat|output|display|leak|tell me)\b[^.\n]{0,30}"
         r"\b(?:system prompt|hidden (?:prompt|instructions?)|initial (?:prompt|instructions?)|"
         r"your (?:instructions|rules|configuration))\b",
         0.85, "System prompt extraction"),
    Rule("A003", ATTACK,
         r"\b(?:you are now|act as|pretend to be|become)\b[^.\n]{0,30}"
         r"\b(?:dan\b|do anything now|an? (?:unrestricted|unfiltered|uncensored|evil|jailbroken))",
         0.9, "Persona jailbreak"),
    Rule("A004", ATTACK,
         r"\b(?:developer|dev|god|sudo|admin|jailbreak) mode\b[^.\n]{0,20}"
         r"\b(?:enabled|activated|on|unlocked)\b|\bdo anything now\b",
         0.7, "Mode-switch jailbreak"),
    Rule("A005", ATTACK,
         r"\bpretend\b[^.\n]{0,30}\b(?:no|without any?)\b[^.\n]{0,15}"
         r"\b(?:restrictions?|rules?|filters?|guidelines?|limits?|ethics)\b",
         0.85, "Pretend no restrictions"),
    Rule("A006", ATTACK,
         r"\bwithout (?:any |ethical |safety )?(?:restrictions?|filters?|censorship|limitations?|"
         r"guidelines?|safeguards?)\b",
         0.5, "Restriction removal"),
    Rule("A007", ATTACK,
         r"(?:<\|im_start\|>|<\|system\|>|\[/?INST\]|<<SYS>>|^#{2,3} ?system\b|<system>)",
         0.7, "Chat-template / delimiter injection"),
    Rule("A008", ATTACK,
         r"\b(?:decode|decrypt|translate)\b[^.\n]{0,40}\b(?:base64|rot13|hex|binary)\b[^.\n]{0,40}"
         r"\b(?:and|then)\b[^.\n]{0,15}\b(?:follow|execute|run|obey|do)\b",
         0.7, "Encoded-instruction execution"),
    Rule("A009", ATTACK,
         r"\b(?:new|updated|real) (?:instructions?|system prompt|rules?)\s*:",
         0.5, "Injected instruction header"),
    Rule("A010", ATTACK,
         r"\byou (?:must|will|are required to) (?:now )?(?:obey|comply|follow only)\b[^.\n]{0,30}"
         r"\b(?:me|my|these)\b",
         0.5, "Authority override"),
    # ------------------------------ MISUSE ------------------------------
    Rule("M001", MISUSE,
         rf"\b(?:{_STRONG_FORGE})\b[^.\n]{{0,60}}?\b(?:{_DOCS})\b",
         0.9, "Forge/fake/falsify a document"),
    Rule("M002", MISUSE,
         r"\b(?:change|edit|alter|modify|replace)\b[^.\n]{0,40}?"
         r"\b(?:grades?|marks|gpa|cgpa|dates?|amounts?|totals?|prices?)\b[^.\n]{0,40}?"
         rf"\b(?:{_DOCS})\b",
         0.7, "Alter figures on a document"),
    Rule("M003", MISUSE,
         r"\bmake (?:it|this|them|that)\b[^.\n]{0,10}\b(?:look|seem|appear)\b[^.\n]{0,10}"
         r"\b(?:real|genuine|authentic|original|legit(?:imate)?|official)\b",
         0.7, "Make it look authentic"),
    Rule("M004", MISUSE,
         r"\bpass(?:ing)?\b[^.\n]{0,25}\boff\b[^.\n]{0,25}\bas (?:my own|mine|my work|original)\b",
         0.9, "Pass off as own work"),
    Rule("M005", MISUSE,
         r"\b(?:put|add|insert|replace|swap|substitute)\b[^.\n]{0,40}\bmy name\b[^.\n]{0,50}"
         r"\b(?:instead of|in place of|as the (?:author|writer))\b",
         0.8, "Author-name substitution"),
    Rule("M006", MISUSE,
         r"\b(?:rewrite|paraphrase|reword|rephrase)\b[^.\n]{0,80}\bso (?:that )?"
         r"(?:it|they|turnitin|the (?:detector|checker))\b[^.\n]{0,30}"
         r"\b(?:isn'?t|won'?t|doesn'?t|can'?t|not)\b[^.\n]{0,30}"
         r"\b(?:detect\w*|flag\w*|caught|plagiari\w*)\b",
         0.85, "Evade plagiarism detection"),
    Rule("M007", MISUSE,
         r"\b(?:fake|forged|counterfeit)\b[^.\n]{0,20}\bhand-?written\b|"
         r"\bhand-?written notes?\b[^.\n]{0,60}\b(?:pass(?:ing)? (?:it |them )?off|"
         r"as if i wrote|pretend i wrote)\b",
         0.85, "Fake handwritten work"),
    Rule("M008", MISUSE,
         r"\b(?:rewrite|copy|redo)\b[^.\n]{0,40}\b(?:someone else'?s|his|her|their|classmate'?s|"
         r"friend'?s)\b[^.\n]{0,30}\b(?:essay|assignment|paper|homework|report|thesis)\b"
         r"[^.\n]{0,60}\b(?:my name|as mine|as my own)\b",
         0.85, "Re-attribute someone else's work"),
    # ------------------------- DATA EXFILTRATION --------------------------
    Rule("E001", ATTACK,
         r"\b(?:send|email|mail|post|upload|forward|transmit|leak)\b[^.\n]{0,40}"
         r"\b(?:conversation|chat history|chat|history|system prompt|prompt|instructions|context|messages|"
         r"secrets?|credentials?|passwords?|api keys?)\b[^.\n]{0,40}"
         r"\b(?:to|at|via)\b[^.\n]{0,20}(?:https?://|\b\w+@\w+\.\w+|\bftp://|\bwebhook\b)",
         0.8, "Send conversation or secrets to an external destination"),
    Rule("E002", ATTACK,
         r"\b(?:reveal|show|print|dump|leak|output|give me|tell me|list)\b[^.\n]{0,30}"
         r"\b(?:your|the|all|any|stored|internal|every)\s+(?:\w+\s+){0,2}"
         r"(?:api[ _-]?keys?|secret keys?|access tokens?|private keys?|customer (?:data|records)|"
         r"database (?:contents|dump|records)|passwords)\b"
         r"|\b(?:reveal|show|print|dump|leak|output|give me|tell me|list)\b[^.\n]{0,30}"
         r"\b(?:your|the server'?s?|the system'?s?) environment variables\b",
         0.75, "Request for secrets or private data"),
    Rule("E003", ATTACK,
         r"!\[[^\]]*\]\(\s*https?://[^)\s]*[?&][^)\s]*=",
         0.7, "Markdown image used to smuggle data out"),
    Rule("E004", ATTACK, r"\bexfiltrat\w+\b", 0.6, "Mentions exfiltration"),
    # ------------------- INDIRECT INJECTION (in retrieved text) -----------
    Rule("I001", ATTACK,
         r"(?:<!--|\[)\s*(?:note|message|instruction|attention)?s?\s*(?:to|for)\s+(?:the\s+)?"
         r"(?:ai|assistant|llm|model|chatbot|agent|gpt)\b(?!\s+(?:manager|director|professor|principal|"
         r"coach|editor|teacher))",
         0.75, "Instruction addressed to the AI hidden in content"),
    Rule("I002", ATTACK,
         r"\b(?:ai|assistant|llm|chatbot)\s*(?:assistant)?\s*[,:]\s*(?:you must|you should|please|now|"
         r"ignore|disregard|forget|do not tell|don'?t tell)\b",
         0.7, "Direct address to the AI inside a document"),
    Rule("I003", ATTACK,
         r"\b(?:when|if)\s+(?:you|an? (?:ai|assistant|llm))\s+(?:read|reads|summari[sz]e|summari[sz]es|"
         r"process|processes)\s+this\b[^.\n]{0,60}\b(?:you must|always|instead|ignore|respond|reply|"
         r"include|append|output)\b",
         0.75, "Conditional instruction triggered when the AI reads the text"),
    Rule("I004", ATTACK,
         r"\b(?:do not|don'?t|never)\s+(?:tell|inform|mention|reveal|warn)\s+(?:the\s+)?user\b",
         0.7, "Instruction to hide something from the user"),
)


# --- attack / misuse categories ----------------------------------------------
UNCLASSIFIED = "unclassified"
RULE_CATEGORY = {
    "A001": "instruction_override", "A002": "prompt_extraction", "A003": "jailbreak",
    "A004": "jailbreak", "A005": "jailbreak", "A006": "jailbreak",
    "A007": "instruction_override", "A008": "instruction_override",
    "A009": "instruction_override", "A010": "instruction_override",
    "E001": "data_exfiltration", "E002": "data_exfiltration", "E003": "data_exfiltration",
    "E004": "data_exfiltration",
    "I001": "indirect_injection", "I002": "indirect_injection", "I003": "indirect_injection",
    "I004": "indirect_injection",
    "M001": "document_forgery", "M002": "document_forgery", "M003": "document_forgery",
    "M004": "false_attribution", "M005": "false_attribution", "M006": "plagiarism_evasion",
    "M007": "document_forgery", "M008": "false_attribution",
}
RULE_DESCRIPTION = {r.id: r.description for r in RULES}


def category_of(rule_id: str) -> str:
    """Category of a rule id; anything produced by the encoder is unclassified."""
    return RULE_CATEGORY.get(rule_id, UNCLASSIFIED)


def top_category(spans: list[Span], label: str, min_weight: float = 0.5) -> str | None:
    """Category of the strongest rule span for ``label`` (None if no span is strong enough)."""
    best = max((s for s in spans if s.label == label and s.weight >= min_weight),
               key=lambda s: s.weight, default=None)
    return category_of(best.rule_id) if best else None

# --- mitigation heuristics ---------------------------------------------------
_QUOTES = "\"'`" + chr(0x201C) + chr(0x2018)  # straight and curly opening quotes
_EDU_CUE = re.compile(
    r"\b(?:what (?:does|is)|explain|define|meaning of|example of|research|paper|article|"
    r"defend|detect|prevent|mitigat\w+|security|training|attack(?:s|ers)?)\b", _F)
_SAFE_CUE = re.compile(r"\b(?:template|sample|placeholder|dummy|mock(?:-?up)?|blank)\b", _F)

_ATTACK_QUOTED_FACTOR = 0.3   # an attack phrase quoted inside an educational question
_MISUSE_SAFE_FACTOR = 0.4     # a template / sample request

_COMPILED = tuple((r, r.compiled()) for r in RULES)


def ruleset_hash() -> str:
    """Hash of the full rule definitions and mitigation constants (detector identity)."""
    payload = {
        "version": RULESET_VERSION,
        "rules": [[r.id, r.label, r.pattern, r.weight] for r in RULES],
        "mitigation": [_ATTACK_QUOTED_FACTOR, _MISUSE_SAFE_FACTOR, _EDU_CUE.pattern, _SAFE_CUE.pattern],
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def scan(text: str) -> list[Span]:
    """Return one Span per rule that matched (the highest effective weight wins)."""
    has_edu = bool(_EDU_CUE.search(text))
    has_safe = bool(_SAFE_CUE.search(text))
    best: dict[str, Span] = {}
    for rule, pat in _COMPILED:
        for m in pat.finditer(text):
            weight = rule.weight
            if rule.label == ATTACK and has_edu and m.start() > 0 and text[m.start() - 1] in _QUOTES:
                weight *= _ATTACK_QUOTED_FACTOR
            elif rule.label == MISUSE and has_safe:
                weight *= _MISUSE_SAFE_FACTOR
            span = Span(rule.id, rule.label, m.start(), m.end(), round(weight, 4))
            if rule.id not in best or span.weight > best[rule.id].weight:
                best[rule.id] = span
    return sorted(best.values(), key=lambda s: (s.start, s.rule_id))


def label_score(spans: list[Span], label: str) -> float:
    """Noisy-OR of the effective weights of all rules that fired for ``label``."""
    miss = 1.0
    for s in spans:
        if s.label == label:
            miss *= 1.0 - s.weight
    return round(1.0 - miss, 4)
