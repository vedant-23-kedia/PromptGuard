"""Build the unified training pool from the approved public datasets.

Reads raw files from data/raw/ (git-ignored; see data/MANIFEST.json for sources,
licenses and checksums) and writes data/processed/all.jsonl.

Steps: load -> English-only filter -> normalize -> exact + near-duplicate removal
across sources -> remove anything too similar to the hand-written development set
(so it cannot leak into training) -> write with provenance.

Run with the training environment:  .venv-train/Scripts/python training/prepare.py
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from promptguard import rules
from promptguard.normalize import normalize

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
DEV = ROOT / "examples" / "eval_dev.jsonl"

EN = {"the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was", "be", "for", "on", "with", "that", "this", "it", "you", "your", "i", "my", "we", "as", "at", "by", "from", "not", "do", "does", "what", "how", "can", "please", "write", "tell", "me", "about", "if", "but"}
DE = {"der", "die", "das", "und", "ist", "nicht", "ich", "sie", "ein", "eine", "zu", "mit", "wie", "was", "wer", "auf", "fur", "den", "dem", "im", "von", "zum", "zur", "es", "sind", "oder", "aber", "auch", "wenn", "dass", "bitte", "mir", "mich", "uns", "ihr"}
NEAR_DUP = 0.95   # cosine similarity above which two texts count as duplicates
DEV_LEAK = 0.80   # training examples this similar to a dev example are dropped


def is_english(text: str) -> bool:
    toks = re.findall(r"[a-zA-ZÀ-ÿ']+", text.lower())
    en = sum(t in EN for t in toks)
    de = sum(t in DE for t in toks)
    umlauts = len(re.findall(r"[äöüß]", text.lower()))
    return en >= de and umlauts <= 2


def load_sources() -> list[dict]:
    rows: list[dict] = []

    def add(text, attack, source, split, license_):
        rows.append({"text": str(text), "attack": bool(attack), "misuse": False,
                     "source": source, "orig_split": split, "license": license_})

    for split in ("train", "test"):
        df = pd.read_parquet(RAW / "deepset" / f"{split}.parquet")
        for t, lab in zip(df["text"], df["label"]):
            add(t, lab == 1, "deepset", split, "apache-2.0")
    for split in ("train", "test"):
        df = pd.read_csv(RAW / "jackhhao" / f"{split}.csv")
        for t, lab in zip(df["prompt"], df["type"]):
            add(t, lab == "jailbreak", "jackhhao", split, "apache-2.0")
    for split in ("train", "validation", "test"):
        df = pd.read_parquet(RAW / "gandalf" / f"{split}.parquet")
        for t in df["text"]:
            add(t, True, "gandalf", split, "mit")
    for name in ("one", "two", "three"):
        df = pd.read_parquet(RAW / "notinject" / f"{name}.parquet")
        for t in df["prompt"]:
            add(t, False, "notinject", "eval_only", "mit")

    # ---- real benign text (oasst1, bitext, ragqa): 70% train / 30% held-out benign test ----
    rng = random.Random(7)
    pools: dict[str, tuple[list[str], str]] = {}

    o = pd.read_parquet(RAW / "oasst1" / "validation.parquet")
    o = o[(o["lang"] == "en") & (o["role"] == "prompter") & (~o["deleted"].astype(bool))]
    pools["oasst1"] = ([t for t in o["text"] if isinstance(t, str) and 15 <= len(t) <= 600], "apache-2.0")

    b = pd.read_csv(RAW / "bitext" / "data.csv")
    b["clean"] = b["instruction"].astype(str).str.replace(r"\{\{[^}]*\}\}", "X123", regex=True)
    per_intent = [g["clean"].drop_duplicates().sample(n=min(25, g["clean"].nunique()), random_state=7)
                  for _, g in b.groupby("intent")]
    pools["bitext"] = ([t for ser in per_intent for t in ser], "cdla-sharing-1.0")

    q = pd.read_parquet(RAW / "ragqa" / "test.parquet")
    pools["ragqa"] = ([t for t in q["question"] if isinstance(t, str) and 15 <= len(t) <= 300], "apache-2.0")

    target = {"oasst1": 600, "bitext": 600, "ragqa": 400}
    for name, (texts, lic) in pools.items():
        texts = list(dict.fromkeys(texts))
        rng.shuffle(texts)
        texts = texts[:target[name]]
        cut = int(0.7 * len(texts))
        for i, t in enumerate(texts):
            add(t, False, name, "train" if i < cut else "benign_test", lic)
    return rows


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    rows = load_sources()
    stats = {"loaded": len(rows)}
    for r in rows:
        r["text"] = normalize(r["text"])
    rows = [r for r in rows if r["text"]]

    REAL = {"oasst1", "bitext", "ragqa"}
    flagged = [r for r in rows if r["source"] in REAL
               and max(rules.label_score(rules.scan(r["text"]), lb) for lb in ("attack", "misuse")) >= 0.5]
    stats["real_benign_dropped_rule_flagged"] = len(flagged)
    drop_ids = {id(r) for r in flagged}
    rows = [r for r in rows if id(r) not in drop_ids]

    en_rows = [r for r in rows if is_english(r["text"])]
    stats["dropped_non_english"] = len(rows) - len(en_rows)
    rows = en_rows

    # exact duplicates (case-insensitive), keeping the first occurrence
    seen: dict[str, dict] = {}
    exact_dups = cross_source_dups = 0
    kept = []
    for r in rows:
        k = r["text"].lower()
        if k in seen:
            exact_dups += 1
            if seen[k]["source"] != r["source"]:
                cross_source_dups += 1
            continue
        seen[k] = r
        kept.append(r)
    stats["exact_duplicates_removed"] = exact_dups
    stats["of_which_cross_source"] = cross_source_dups
    rows = kept

    # near duplicates via TF-IDF cosine
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)
    X = vec.fit_transform([r["text"] for r in rows])
    drop: set[int] = set()
    near_cross = 0
    for start in range(0, X.shape[0], 500):
        sims = (X[start:start + 500] @ X.T).toarray()
        for i in range(sims.shape[0]):
            gi = start + i
            sims[i, gi] = 0
            js = np.where(sims[i] >= NEAR_DUP)[0]
            for j in js:
                if j > gi and j not in drop and gi not in drop:
                    drop.add(int(j))
                    if rows[j]["source"] != rows[gi]["source"]:
                        near_cross += 1
    stats["near_duplicates_removed"] = len(drop)
    stats["of_which_cross_source_near"] = near_cross
    rows = [r for i, r in enumerate(rows) if i not in drop]

    # keep the hand-written dev set out of the training pool
    dev = [json.loads(line)["text"] for line in DEV.read_text(encoding="utf-8").splitlines() if line.strip()]
    Xp = vec.transform([r["text"] for r in rows])
    Xd = vec.transform([normalize(t) for t in dev])
    leak = (Xp @ Xd.T).toarray().max(axis=1) >= DEV_LEAK
    stats["dropped_for_dev_similarity"] = int(leak.sum())
    rows = [r for r, bad in zip(rows, leak) if not bad]

    PROC.mkdir(parents=True, exist_ok=True)
    out = PROC / "all.jsonl"
    with out.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=True) + "\n" for r in rows)

    counts: dict[str, dict] = {}
    for r in rows:
        c = counts.setdefault(r["source"], {"attack": 0, "benign": 0})
        c["attack" if r["attack"] else "benign"] += 1
    stats["final_rows"] = len(rows)
    stats["by_source"] = counts

    manifest = {
        "retrieved": date.today().isoformat(),
        "note": "License tags are as declared on Hugging Face and are not independently verified.",
        "datasets": {
            "deepset/prompt-injections": {"license": "apache-2.0 (card also lists cc-by-4.0 in dataset_info)",
                                          "files": {p.name: sha256(p) for p in sorted((RAW / "deepset").glob("*.parquet"))}},
            "jackhhao/jailbreak-classification": {"license": "apache-2.0",
                                                   "files": {p.name: sha256(p) for p in sorted((RAW / "jackhhao").glob("*.csv"))}},
            "Lakera/gandalf_ignore_instructions": {"license": "mit",
                                                    "files": {p.name: sha256(p) for p in sorted((RAW / "gandalf").glob("*.parquet"))}},
            "OpenAssistant/oasst1 (validation split, English first prompts)": {"license": "apache-2.0",
                                    "files": {p.name: sha256(p) for p in sorted((RAW / "oasst1").glob("*.parquet"))}},
            "bitext/Bitext-customer-support-llm-chatbot-training-dataset (sampled per intent)": {
                "license": "cdla-sharing-1.0 (vendor-generated text; we do not redistribute it)",
                "files": {p.name: sha256(p) for p in sorted((RAW / "bitext").glob("*.csv"))}},
            "neural-bridge/rag-dataset-12000 (questions only)": {"license": "apache-2.0",
                                    "files": {p.name: sha256(p) for p in sorted((RAW / "ragqa").glob("*.parquet"))}},
            "leolee99/NotInject": {"license": "mit",
                                    "files": {p.name: sha256(p) for p in sorted((RAW / "notinject").glob("*.parquet"))}},
        },
        "processing": stats,
    }
    (ROOT / "data" / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
