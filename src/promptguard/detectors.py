"""Detectors: the rule baseline, and a cascade of rules plus a fine-tuned encoder.

A detector turns *normalized* text into a score per label (attack, misuse), a
list of triggering spans, and per-label detail (which layer produced the score).
Policy thresholds are applied elsewhere, so the same detector can be replayed
under different policies.

The encoder is an optional dependency (``pip install "promptguard[ml]"``):
ONNX Runtime plus the ``tokenizers`` library, CPU only. Weights are NOT part of
this repository; point ``--model-dir`` (or ``PROMPTGUARD_MODEL_DIR``) at a model
bundle. See ``training/build_bundle.py`` for how a bundle is produced.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Protocol

from . import rules
from .types import ATTACK, LABELS, MISUSE, Span

MODEL_DIR_ENV = "PROMPTGUARD_MODEL_DIR"
_LABEL_INDEX = {ATTACK: 0, MISUSE: 1}


class Detector(Protocol):
    name: str

    def hash(self) -> str: ...

    def detect(self, normalized: str) -> tuple[dict[str, float], list[Span], dict[str, dict]]:
        """Return (scores per label, spans, details per label)."""


class RulesDetector:
    """Transparent regex/heuristic baseline. No dependencies."""

    name = "rules"

    def hash(self) -> str:
        return rules.ruleset_hash()

    def detect(self, normalized: str) -> tuple[dict[str, float], list[Span], dict[str, dict]]:
        spans = rules.scan(normalized)
        scores = {lb: rules.label_score(spans, lb) for lb in LABELS}
        return scores, spans, {lb: {"rule_score": scores[lb], "category": rules.top_category(spans, lb)}
                               for lb in LABELS}


class OnnxClassifier:
    """Two-head sigmoid classifier served with ONNX Runtime (CPU).

    A bundle directory contains ``model.onnx``, ``tokenizer.json`` and ``bundle.json``.
    """

    def __init__(self, bundle_dir: str | os.PathLike[str], threads: int | None = None) -> None:
        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as e:  # pragma: no cover - exercised only without the extra
            raise ImportError(
                "the encoder needs the optional dependencies: pip install \"promptguard[ml]\"") from e
        self._np = np
        d = Path(bundle_dir)
        meta = json.loads((d / "bundle.json").read_text(encoding="utf-8"))
        self.max_len = int(meta.get("max_len", 128))
        self.meta = meta
        self._tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self._tok.enable_truncation(max_length=self.max_len)
        pad = meta.get("pad_token", "<pad>")
        pad_id = self._tok.token_to_id(pad)
        if pad_id is None:
            raise ValueError(f"pad token {pad!r} not found in tokenizer.json")
        self._tok.enable_padding(pad_id=pad_id, pad_token=pad)
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self._sess = ort.InferenceSession(str(d / "model.onnx"), so, providers=["CPUExecutionProvider"])
        h = hashlib.sha256()
        for name in ("model.onnx", "tokenizer.json", "bundle.json"):
            h.update((d / name).read_bytes())
        self.sha256 = h.hexdigest()

    def __call__(self, texts: list[str]):
        np = self._np
        enc = self._tok.encode_batch(list(texts))
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        logits = self._sess.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]
        return 1.0 / (1.0 + np.exp(-logits))


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


class CascadeDetector:
    """Rules plus encoder. Per label the final score is the larger of the two.

    Why ``max``: rules are precise but low-recall; the encoder adds recall. A
    rule hit is never suppressed by the encoder, so a transparent rule-based
    decision always survives. The cost is that rule false positives (for example
    on benign text that quotes an attack phrase) are not corrected by the encoder.

    Explanations: rules give exact spans. When the encoder drives a decision and
    no rule fired for that label, the span is found by sentence-level occlusion
    (remove each sentence, keep the one whose removal lowers the score most).
    """

    name = "cascade"
    EXPLAIN_FROM = 0.5       # explain model-driven labels scoring at least this
    MIN_DROP = 0.15          # smallest score drop that counts as "this sentence matters"

    def __init__(self, model) -> None:
        """``model`` is a callable: list[str] -> (n, 2) array of [attack, misuse] probabilities."""
        self.model = model

    @classmethod
    def from_bundle(cls, bundle_dir: str | os.PathLike[str], threads: int | None = None) -> CascadeDetector:
        return cls(OnnxClassifier(bundle_dir, threads=threads))

    def hash(self) -> str:
        model_id = getattr(self.model, "sha256", "unversioned-model")
        return hashlib.sha256(f"{rules.ruleset_hash()}|{model_id}|max".encode()).hexdigest()

    CHUNK_CHARS = 450        # longer text is scored in chunks: the encoder reads about 128 tokens

    def detect(self, normalized: str) -> tuple[dict[str, float], list[Span], dict[str, dict]]:
        rule_spans = rules.scan(normalized)
        chunks = _chunk(normalized, self.CHUNK_CHARS)
        probs = self.model([normalized[a:b] for a, b in chunks])
        scores: dict[str, float] = {}
        details: dict[str, dict] = {}
        spans = list(rule_spans)
        for lb in LABELS:
            col = [float(p[_LABEL_INDEX[lb]]) for p in probs]
            best = max(range(len(col)), key=col.__getitem__)   # the worst chunk decides
            r = rules.label_score(rule_spans, lb)
            m = round(col[best], 4)
            scores[lb] = max(r, m)
            cat = rules.top_category(rule_spans, lb)
            if cat is None and m >= self.EXPLAIN_FROM:
                cat = rules.UNCLASSIFIED   # the encoder detects but cannot say which type
            details[lb] = {"rule_score": r, "model_score": m, "category": cat}
            has_rule_span = any(s.label == lb for s in rule_spans)
            if m >= self.EXPLAIN_FROM and m > r and not has_rule_span:
                a, b = chunks[best]
                spans.append(self._attribute(normalized, lb, m, a, b))
        return scores, sorted(spans, key=lambda s: (s.start, s.rule_id)), details

    def _attribute(self, text: str, label: str, base: float, start: int = 0,
                   end: int | None = None) -> Span:
        """Sentence-level occlusion inside text[start:end]; offsets are returned for ``text``."""
        end = len(text) if end is None else end
        region = text[start:end]
        k = _LABEL_INDEX[label]
        pieces, pos = [], 0
        for m in _SENTENCE_SPLIT.finditer(region):
            if m.start() > pos:
                pieces.append((pos, m.start()))
            pos = m.end()
        if pos < len(region):
            pieces.append((pos, len(region)))
        whole = Span(f"MODEL-{label.upper()}", label, start, end, base)
        if len(pieces) <= 1:
            return whole
        variants = [region[:a] + " " + region[b:] for a, b in pieces]
        drops = [base - float(p[k]) for p in self.model(variants)]
        best = max(range(len(pieces)), key=drops.__getitem__)
        if drops[best] < self.MIN_DROP:
            return whole
        a, b = pieces[best]
        return Span(f"MODEL-{label.upper()}", label, start + a, start + b, base)


def _chunk(text: str, max_chars: int) -> list[tuple[int, int]]:
    """Split text into (start, end) chunks of about ``max_chars``, preferring sentence boundaries."""
    if len(text) <= max_chars:
        return [(0, len(text))]
    pieces, pos = [], 0
    for m in _SENTENCE_SPLIT.finditer(text):
        if m.start() > pos:
            pieces.append((pos, m.start()))
        pos = m.end()
    if pos < len(text):
        pieces.append((pos, len(text)))
    sized = []
    for a, b in pieces:
        while b - a > max_chars:                      # a very long sentence: cut at a space
            cut = text.rfind(" ", a, a + max_chars)
            cut = cut if cut > a else a + max_chars
            sized.append((a, cut))
            a = cut + 1 if text[cut:cut + 1] == " " else cut
        if b > a:
            sized.append((a, b))
    chunks: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = None
    for a, b in sized:
        if cur is None:
            cur = (a, b)
        elif b - cur[0] <= max_chars:
            cur = (cur[0], b)
        else:
            chunks.append(cur)
            cur = (a, b)
    if cur is not None:
        chunks.append(cur)
    return chunks or [(0, len(text))]


def load_detector(model_dir: str | os.PathLike[str] | None = None) -> Detector:
    """Rules-only unless a model bundle is given (argument or PROMPTGUARD_MODEL_DIR)."""
    model_dir = model_dir or os.environ.get(MODEL_DIR_ENV)
    return CascadeDetector.from_bundle(model_dir) if model_dir else RulesDetector()
