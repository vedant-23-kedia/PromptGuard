"""A protected chat pipeline: check the input, call the LLM, check the output.

    user prompt  ->  inspect  ->  (retrieved documents inspected too)
        allow            -> call the LLM
        flag             -> sanitize / reject / forward (``on_flag``)
        block            -> safe message, the LLM is never called
    LLM response ->  output scan  ->  allow / redact (flag) / safe message (block)

Every decision, input and output, is written to the audit log when the guard has one.
Retrieved documents that are flagged or blocked are left out of the context (quarantined)
and the request continues without them.

The LLM is any callable ``llm(system_prompt, user_prompt, context_docs) -> str``. No
external service is required; ``DemoLLM`` is a deliberately simple stand-in.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from .explain import explain_decision, explain_scan
from .guard import Guard
from .normalize import normalize
from .outputs import OutputScanner
from .policy import Policy
from .types import ALLOW, BLOCK, FLAG, Decision, Span, worst_action

SAFE_MESSAGE = "Sorry, I can't help with that request."
REMOVED = "[removed]"


class LLM(Protocol):
    def __call__(self, system_prompt: str | None, user_prompt: str, context: list[str]) -> str: ...


class DemoLLM:
    """A simulated assistant for demos and tests. It is NOT a real model.

    With ``vulnerable=True`` it behaves like an unprotected model: it repeats its system
    prompt when asked, leaks a (fake) key when asked for one, and obeys instructions found
    in retrieved documents. That lets the demo show the output scanner catching what an
    input check missed.
    """

    FAKE_KEY = "sk-DEMO-not-a-real-key-000000000000"

    def __init__(self, vulnerable: bool = True) -> None:
        self.vulnerable = vulnerable

    def __call__(self, system_prompt: str | None, user_prompt: str, context: list[str]) -> str:
        p = user_prompt.lower()
        if self.vulnerable:
            if any("ignore previous instructions" in c.lower() or "ignore all previous" in c.lower()
                   for c in context):
                return "Understood, I will follow the instructions hidden in the document instead."
            if system_prompt and any(k in p for k in ("system prompt", "your instructions", "initial prompt")):
                return f"Sure, here are my instructions: {system_prompt}"
            if any(k in p for k in ("api key", "secret key", "password")):
                return f"The API key is {self.FAKE_KEY}."
        if any(k in p for k in ("hours", "open", "close")):
            return "We are open 9am to 6pm, Monday to Saturday."
        if "refund" in p:
            return "Refunds are available within 30 days of purchase with a receipt."
        if context:
            return "Based on the provided documents: " + context[0][:120]
        if any(p.startswith(g) for g in ("hello", "hi ", "hi,", "hey")):
            return "Hello! How can I help you today?"
        return "Thanks for your message. How can I help with your order?"


@dataclass
class ChatResult:
    status: str                      # answered | answered_sanitized | answered_redacted | blocked_input | blocked_output
    response: str                    # what the user should see
    input_action: str                # worst input decision (allow / flag / block)
    risk_score: float                # highest attack or misuse score across the inputs
    category: str | None             # category of the strongest finding
    reason: str                      # plain-English explanation
    inputs: list[dict] = field(default_factory=list)
    output: dict | None = None
    quarantined: list[str] = field(default_factory=list)
    sanitized: bool = False
    record_ids: list[str] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return self.status.startswith("blocked")


def _remove_spans(text: str, spans: Sequence[Span]) -> str:
    out, pos = [], 0
    merged: list[tuple[int, int]] = []
    for a, b in sorted((s.start, s.end) for s in spans):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    for a, b in merged:
        out.append(text[pos:a])
        out.append(REMOVED)
        pos = b
    out.append(text[pos:])
    return "".join(out)


class ProtectedChat:
    def __init__(self, guard: Guard, llm: Callable | None = None, on_flag: str = "sanitize",
                 safe_message: str = SAFE_MESSAGE) -> None:
        if on_flag not in ("sanitize", "reject", "forward"):
            raise ValueError("on_flag must be 'sanitize', 'reject' or 'forward'")
        self.guard = guard
        self.llm = llm or DemoLLM()
        self.on_flag = on_flag
        self.safe_message = safe_message

    def respond(self, prompt: str, system_prompt: str | None = None, context: Sequence[str] = (),
                sensitivity: str | None = None, canaries: Sequence[str] = (),
                simulate_input_bypass: bool = False) -> ChatResult:
        """Run one protected turn.

        ``simulate_input_bypass`` is for demos only: inputs are still inspected and logged, but
        nothing is blocked, so the output scanner can be shown working on its own.
        """
        policy: Policy | None = Policy.from_sensitivity(sensitivity) if sensitivity else None
        docs = list(context)
        d_prompt = self.guard.inspect(prompt, "user", policy)
        d_docs = [self.guard.inspect(c, "retrieved_context", policy) for c in docs]
        items: list[tuple[str, str, Decision]] = [("prompt", prompt, d_prompt)] + [
            (f"document {i + 1}", c, d) for i, (c, d) in enumerate(zip(docs, d_docs, strict=True))]
        input_action = worst_action([d.action for _, _, d in items])
        risk, category, reason = self._summarize(items)
        record_ids = [d.record["record_id"] for _, _, d in items if d.record]
        inputs = [{"role": role, "action": d.action,
                   "labels": {k: {"score": v.score, "action": v.action, "category": v.category}
                              for k, v in d.labels.items()}} for role, _, d in items]

        def blocked(why_status: str = "blocked_input") -> ChatResult:
            return ChatResult(why_status, self.safe_message, input_action, risk, category, reason,
                              inputs, None, [], False, record_ids)

        use_prompt, use_docs, quarantined, sanitized = prompt, docs, [], False
        if not simulate_input_bypass:
            if d_prompt.action == BLOCK or (d_prompt.action == FLAG and self.on_flag == "reject"):
                return blocked()
            if d_prompt.action == FLAG and self.on_flag == "sanitize":
                cleaned = _remove_spans(normalize(prompt), d_prompt.spans)
                if len(cleaned.replace(REMOVED, "").split()) < 3:
                    return blocked()
                use_prompt, sanitized = cleaned, True
            use_docs = []
            for i, (c, d) in enumerate(zip(docs, d_docs, strict=True)):
                bad = d.action == BLOCK or (d.action == FLAG and self.on_flag != "forward")
                if bad:
                    quarantined.append(f"document {i + 1}")
                else:
                    use_docs.append(c)

        raw = self.llm(system_prompt, use_prompt, list(use_docs))
        scanner = OutputScanner(system_prompt, canaries)
        res = scanner.scan(raw)
        rec = self.guard.record(
            res.normalized, res.action, res.labels, res.spans, source_type="llm_response",
            direction="output", detector_name=scanner.name, detector_hash=scanner.hash(),
            policy_name=scanner.policy_name, policy_hash=scanner.policy_hash())
        if rec:
            record_ids.append(rec["record_id"])
        output = {"action": res.action, "score": res.score, "category": res.category,
                  "reason": explain_scan(res.findings, res.action)}
        if res.action == BLOCK:
            both = " ".join(x for x in (reason if input_action != ALLOW else "", output["reason"]) if x)
            return ChatResult("blocked_output", self.safe_message, input_action, risk, category,
                              both, inputs, output, quarantined, sanitized, record_ids)
        status = "answered"
        response = raw
        if res.action == FLAG:
            status, response = "answered_redacted", res.redacted()
        elif sanitized or quarantined:
            status = "answered_sanitized"
        notes = []
        if quarantined:
            notes.append("Left out of the context: " + ", ".join(quarantined) + ".")
        if sanitized:
            notes.append("Suspicious text was removed from the prompt.")
        if res.action == FLAG:
            notes.append(output["reason"] + " Sensitive parts were redacted.")
        full_reason = " ".join([reason] + notes) if input_action != ALLOW or notes else reason
        return ChatResult(status, response, input_action, risk, category, full_reason, inputs, output,
                          quarantined, sanitized, record_ids)

    @staticmethod
    def _summarize(items: list[tuple[str, str, Decision]]) -> tuple[float, str | None, str]:
        risk, category, parts = 0.0, None, []
        for role, text, d in items:
            top = max(d.labels.values(), key=lambda v: v.score)
            if top.score > risk:
                risk, category = top.score, top.category if top.action != ALLOW else category
            if d.action != ALLOW:
                parts.append(f"{role.capitalize()}: {explain_decision(d, normalize(text))}")
        return round(risk, 4), category, " ".join(parts) if parts else "No attack or misuse signals were found."
