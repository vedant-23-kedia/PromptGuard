"""Minimal HTTP wrapper (optional: ``pip install "promptguard[api]"``).

Run with::

    PROMPTGUARD_LOG=audit.jsonl uvicorn promptguard.service:app_from_env --factory

The API never logs the submitted text. Responses carry scores, the action, categories
and span offsets; the plain-English ``reason`` quotes a short snippet (at most about 70
characters) of the flagged text back to the caller who sent it, and is never stored.
There is no authentication here. Put it behind your own gateway and do not expose it
publicly.

Demo mode (``create_app(..., demo=True)``, used by ``scripts/serve_demo.py``) adds a
single-page UI, a recent-records endpoint, the normalized text for highlighting, and
endpoints that deliberately corrupt and restore the audit log so tamper detection
can be shown live. **Never enable demo mode on a service that holds real data.**
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import __version__
from .audit import AuditLog, head_anchor, verify_log
from .audit_index import AuditIndex
from .chat import ChatResult, DemoLLM, ProtectedChat
from .detectors import Detector, RulesDetector, load_detector
from .explain import explain_decision
from .guard import Guard
from .normalize import normalize
from .policy import Policy

MAX_TEXT_CHARS = 20_000
_STATIC = Path(__file__).parent / "static"


class InspectRequest(BaseModel):
    text: str = Field(max_length=MAX_TEXT_CHARS)
    source_type: str = Field(default="user", pattern="^(user|retrieved_context)$")
    sensitivity: str | None = Field(default=None, pattern="^(low|medium|high)$")


class SpanOut(BaseModel):
    rule_id: str
    label: str
    start: int
    end: int
    weight: float


class LabelOut(BaseModel):
    score: float
    action: str
    rule_score: float | None = None
    model_score: float | None = None
    category: str | None = None


class InspectResponse(BaseModel):
    action: str
    labels: dict[str, LabelOut]
    spans: list[SpanOut]
    record_id: str | None = None
    detector: str
    risk_score: float
    category: str | None = None
    reason: str
    normalized: str | None = None   # demo mode only (needed to highlight spans)


class ChatRequest(BaseModel):
    prompt: str = Field(max_length=MAX_TEXT_CHARS)
    system_prompt: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)
    context: list[str] = Field(default_factory=list, max_length=20)
    sensitivity: str | None = Field(default=None, pattern="^(low|medium|high)$")
    canaries: list[str] = Field(default_factory=list, max_length=20)
    simulate_input_bypass: bool = False   # honoured in demo mode only


class TamperRequest(BaseModel):
    seq: int = Field(ge=0)


def create_app(
    log_path: str | None = None,
    policy: Policy | None = None,
    key: bytes | None = None,
    store_raw: bool = False,
    detector: Detector | None = None,
    demo: bool = False,
    llm=None,
    on_flag: str = "sanitize",
) -> FastAPI:
    app = FastAPI(title="PromptGuard", version=__version__)
    guard = Guard(policy, log_path, detector=detector, key=key, store_raw=store_raw)
    chat = ProtectedChat(guard, llm or DemoLLM(), on_flag=on_flag)
    index = AuditIndex(f"{log_path}.index.db") if log_path else None

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__, "audit_enabled": log_path is not None}

    @app.post("/v1/inspect", response_model=InspectResponse)
    def inspect(req: InspectRequest) -> InspectResponse:
        pol = Policy.from_sensitivity(req.sensitivity) if req.sensitivity else None
        d = guard.inspect(req.text, source_type=req.source_type, policy=pol)
        top = max(d.labels.values(), key=lambda v: v.score)
        return InspectResponse(
            action=d.action,
            labels={k: LabelOut(score=v.score, action=v.action, rule_score=v.rule_score,
                                model_score=v.model_score, category=v.category) for k, v in d.labels.items()},
            spans=[SpanOut(**vars(s)) for s in d.spans],
            record_id=d.record["record_id"] if d.record else None,
            detector=guard.detector.name,
            risk_score=top.score,
            category=top.category if top.action != "allow" else None,
            reason=explain_decision(d, normalize(req.text)),
            normalized=normalize(req.text) if demo else None,
        )

    @app.post("/v1/chat")
    def chat_endpoint(req: ChatRequest) -> dict:
        """Protected chat: check the prompt and documents, call the LLM, check the response."""
        r = chat.respond(req.prompt, req.system_prompt, req.context, req.sensitivity, req.canaries,
                         simulate_input_bypass=req.simulate_input_bypass and demo)
        return _chat_dict(r)

    @app.get("/v1/audit/search")
    def audit_search(decision: str | None = None, direction: str | None = None, label: str | None = None,
                     category: str | None = None, rule: str | None = None, min_score: float | None = None,
                     since: str | None = None, until: str | None = None, q: str | None = None,
                     limit: int = 50, offset: int = 0) -> dict:
        if index is None or log_path is None:
            raise HTTPException(404, "audit logging is not enabled")
        index.sync(log_path)
        flt = {"decision": decision, "direction": direction, "label": label, "category": category,
               "rule": rule, "min_score": min_score, "since": since, "until": until, "q": q}
        try:
            return {"total": index.count(**flt), "records": index.search(limit=limit, offset=offset, **flt)}
        except ValueError as e:
            raise HTTPException(422, str(e)) from None

    @app.get("/v1/audit/stats")
    def audit_stats(bucket: str = "day") -> dict:
        if index is None or log_path is None:
            raise HTTPException(404, "audit logging is not enabled")
        index.sync(log_path)
        try:
            return index.stats(bucket=bucket)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None

    @app.get("/v1/audit/verify")
    def audit_verify(anchor: str | None = None) -> dict:
        if log_path is None:
            raise HTTPException(404, "audit logging is not enabled")
        try:
            r = verify_log(log_path, anchor=anchor)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        return {"ok": r.ok, "records": r.records, "head_hash": r.head_hash,
                "first_bad_seq": r.first_bad_seq, "reason": r.reason}

    @app.get("/v1/audit/head")
    def audit_head() -> dict:
        if log_path is None:
            raise HTTPException(404, "audit logging is not enabled")
        try:
            return {"anchor": head_anchor(log_path)}
        except ValueError as e:
            raise HTTPException(404, str(e)) from None

    if demo:
        _add_demo_routes(app, guard, log_path)
    return app


def _chat_dict(r: ChatResult) -> dict:
    return {"status": r.status, "blocked": r.blocked, "response": r.response, "action": r.input_action,
            "risk_score": r.risk_score, "category": r.category, "reason": r.reason, "inputs": r.inputs,
            "output": r.output, "quarantined": r.quarantined, "sanitized": r.sanitized,
            "record_ids": r.record_ids}


def _add_demo_routes(app: FastAPI, guard: Guard, log_path: str | None) -> None:
    clean_copy = Path(f"{log_path}.clean") if log_path else None

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (_STATIC / "demo.html").read_text(encoding="utf-8")

    @app.get("/v1/info")
    def info() -> dict:
        det = guard.detector
        return {
            "detector": det.name,
            "detector_hash": det.hash(),
            "policy": guard.policy.to_dict(),
            "policy_hash": guard.policy.hash(),
            "audit_enabled": log_path is not None,
            "stores_raw_input": guard.store_raw,
            "demo_mode": True,
            "version": __version__,
        }

    @app.get("/v1/audit/records")
    def records(limit: int = 15) -> dict:
        if log_path is None:
            raise HTTPException(404, "audit logging is not enabled")
        recs = list(AuditLog(log_path).records())
        return {"total": len(recs), "records": recs[-max(1, min(limit, 200)):][::-1]}

    @app.post("/demo/tamper")
    def tamper(req: TamperRequest) -> dict:
        """Silently change one record's decision WITHOUT recomputing its hash."""
        if log_path is None or clean_copy is None:
            raise HTTPException(404, "audit logging is not enabled")
        lines = Path(log_path).read_text(encoding="utf-8").splitlines()
        if req.seq >= len(lines):
            raise HTTPException(404, f"no record with seq {req.seq}")
        if not clean_copy.exists():
            shutil.copy(log_path, clean_copy)
        rec = json.loads(lines[req.seq])
        before = rec["decision"]
        rec["decision"] = "allow" if before != "allow" else "block"
        lines[req.seq] = json.dumps(rec, sort_keys=True, ensure_ascii=False)
        Path(log_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {"seq": req.seq, "decision_before": before, "decision_after": rec["decision"]}

    @app.post("/demo/restore")
    def restore() -> dict:
        if log_path is None or clean_copy is None or not clean_copy.exists():
            raise HTTPException(404, "nothing to restore")
        shutil.copy(clean_copy, log_path)
        clean_copy.unlink()
        return {"restored": True}


def app_from_env() -> FastAPI:
    """Factory for uvicorn: reads PROMPTGUARD_LOG, PROMPTGUARD_POLICY, PROMPTGUARD_MODEL_DIR from the environment."""
    policy_path = os.environ.get("PROMPTGUARD_POLICY")
    return create_app(
        log_path=os.environ.get("PROMPTGUARD_LOG"),
        policy=Policy.load(policy_path) if policy_path else None,
        store_raw=os.environ.get("PROMPTGUARD_STORE_RAW") == "1",
        detector=load_detector(),
    )


__all__ = ["RulesDetector", "app_from_env", "create_app"]
