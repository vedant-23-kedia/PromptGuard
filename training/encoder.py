"""Fine-tune and run a small encoder with two independent sigmoid heads (attack, misuse)."""

from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

LABELS = ("attack", "misuse")


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _batches(rows, tok, bs, max_len, shuffle):
    idx = list(range(len(rows)))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), bs):
        chunk = [rows[j] for j in idx[i:i + bs]]
        enc = tok([r["text"] for r in chunk], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt")
        y = torch.tensor([[float(r[lb]) for lb in LABELS] for r in chunk])
        yield enc, y


@torch.no_grad()
def _scores(model, tok, texts, bs=64, max_len=128) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], truncation=True, max_length=max_len, padding=True,
                  return_tensors="pt").to(dev)
        out.append(torch.sigmoid(model(**enc).logits.float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 2))


def train(train_rows, val_rows, base_model, out_dir, epochs=4, lr=5e-5, bs=16, max_len=128,
          seed=0, log=print) -> dict:
    """Train with early stopping on mean validation average precision across the two heads."""
    _seed(seed)
    dev = _device()
    tok = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=2, problem_type="multi_label_classification").to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(train_rows) + bs - 1) // bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best, best_state, history = -1.0, None, []
    for ep in range(epochs):
        model.train()
        total = 0.0
        for enc, y in _batches(train_rows, tok, bs, max_len, True):
            enc, y = enc.to(dev), y.to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits = model(**enc).logits
            loss = loss_fn(logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            total += float(loss)
        s = _scores(model, tok, [r["text"] for r in val_rows], max_len=max_len)
        aps = []
        for k, lb in enumerate(LABELS):
            y = np.array([r[lb] for r in val_rows])
            if y.sum() and y.sum() < len(y):
                aps.append(average_precision_score(y, s[:, k]))
        score = float(np.mean(aps)) if aps else 0.0
        history.append({"epoch": ep + 1, "train_loss": total, "val_ap": score})
        log(f"  epoch {ep + 1}/{epochs} loss={total:.2f} val_ap={score:.4f}")
        if score > best:
            best, best_state = score, copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    model.load_state_dict(best_state)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    return {"best_val_ap": best, "history": history, "base_model": base_model, "seed": seed}


class Scorer:
    """Load a saved model and score texts. Returns an (n, 2) array: [attack, misuse]."""

    def __init__(self, model_dir, device=None, max_len=128):
        self.dev = torch.device(device) if device else _device()
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.dev)
        self.max_len = max_len

    def __call__(self, texts: list[str]) -> np.ndarray:
        return _scores(self.model, self.tok, list(texts), max_len=self.max_len)
