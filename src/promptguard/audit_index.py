"""A SQLite index over the audit log, for searching and statistics.

The JSON Lines log (hash-chained) is the source of truth. The index is derived data: it is
filled incrementally from the log, and rebuilt from scratch whenever it no longer matches
the log (records changed, the log was truncated or replaced). It stores metadata only
(decision, scores, categories, rule ids, hashes, timestamps). The log never contains the
prompt text, so you can search by *what happened*, not by what was typed.

The index does not verify the chain. Call ``verify_log`` for integrity.
"""

from __future__ import annotations

import sqlite3
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from .audit import AuditLog

SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    seq INTEGER PRIMARY KEY, record_id TEXT, ts TEXT, direction TEXT, source_type TEXT,
    decision TEXT, detector TEXT, policy_name TEXT,
    attack_score REAL, attack_action TEXT, attack_category TEXT,
    misuse_score REAL, misuse_action TEXT, misuse_category TEXT,
    leak_score REAL, leak_action TEXT, leak_category TEXT,
    top_score REAL, rule_ids TEXT, input_length INTEGER, record_hash TEXT, prev_hash TEXT
);
CREATE INDEX IF NOT EXISTS ix_decision ON records(decision);
CREATE INDEX IF NOT EXISTS ix_ts ON records(ts);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""

COLUMNS = ("seq", "record_id", "ts", "direction", "source_type", "decision", "detector", "policy_name",
           "attack_score", "attack_action", "attack_category", "misuse_score", "misuse_action",
           "misuse_category", "leak_score", "leak_action", "leak_category", "top_score", "rule_ids",
           "input_length", "record_hash", "prev_hash")
_LABEL_COL = {"attack": "attack_action", "misuse": "misuse_action", "leak": "leak_action"}


def _row(rec: dict) -> tuple:
    labels = rec.get("labels", {})

    def lab(name: str, key: str):
        return labels.get(name, {}).get(key)

    scores = [labels[n]["score"] for n in labels if "score" in labels[n]]
    rule_ids = ",".join(dict.fromkeys(e["rule_id"] for e in rec.get("explanation", [])))
    return (
        rec["seq"], rec.get("record_id"), rec.get("timestamp"), rec.get("direction", "input"),
        rec.get("source_type"), rec.get("decision"), rec.get("detector"), rec.get("policy_name"),
        lab("attack", "score"), lab("attack", "action"), lab("attack", "category"),
        lab("misuse", "score"), lab("misuse", "action"), lab("misuse", "category"),
        lab("leak", "score"), lab("leak", "action"), lab("leak", "category"),
        max(scores) if scores else 0.0, rule_ids, rec.get("input_length"),
        rec.get("record_hash"), rec.get("prev_hash"),
    )


class AuditIndex:
    def __init__(self, db_path: str | Path) -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path)
        c.row_factory = sqlite3.Row
        return c

    # ------------------------------------------------------------------ sync
    def sync(self, log_path: str | Path) -> dict:
        """Bring the index up to date with the log. Returns {"indexed": n, "rebuilt": bool, "total": n}."""
        records = list(AuditLog(log_path).records())
        with self._conn() as c:
            row = c.execute("SELECT value FROM meta WHERE key='last_seq'").fetchone()
            last = int(row["value"]) if row else -1
            rebuilt = False
            if last >= 0:
                stored = c.execute("SELECT record_hash FROM records WHERE seq=?", (last,)).fetchone()
                consistent = (last < len(records) and stored is not None
                              and records[last].get("record_hash") == stored["record_hash"])
                n_stored = c.execute("SELECT COUNT(*) AS n FROM records").fetchone()["n"]
                if not consistent or n_stored != last + 1:
                    c.execute("DELETE FROM records")
                    last, rebuilt = -1, True
            new = [r for r in records if r["seq"] > last]
            c.executemany(f"INSERT OR REPLACE INTO records ({','.join(COLUMNS)}) "
                          f"VALUES ({','.join('?' * len(COLUMNS))})", [_row(r) for r in new])
            c.execute("INSERT OR REPLACE INTO meta VALUES ('last_seq', ?)",
                      (str(records[-1]["seq"]) if records else "-1",))
            if not records:
                c.execute("DELETE FROM records")
            return {"indexed": len(new), "rebuilt": rebuilt, "total": len(records)}

    # ---------------------------------------------------------------- search
    @staticmethod
    def _where(decision: str | Sequence[str] | None = None, direction: str | None = None,
               label: str | None = None, category: str | None = None, rule: str | None = None,
               min_score: float | None = None, since: str | None = None, until: str | None = None,
               q: str | None = None, source_type: str | None = None,
               detector: str | None = None) -> tuple[str, list]:
        cond: list[str] = []
        args: list = []
        if decision:
            ds = [decision] if isinstance(decision, str) else list(decision)
            cond.append(f"decision IN ({','.join('?' * len(ds))})")
            args += ds
        if direction:
            cond.append("direction = ?")
            args.append(direction)
        if label:
            if label not in _LABEL_COL:
                raise ValueError(f"label must be one of {sorted(_LABEL_COL)}")
            cond.append(f"{_LABEL_COL[label]} IS NOT NULL AND {_LABEL_COL[label]} != 'allow'")
        if category:
            cond.append("(attack_category = ? OR misuse_category = ? OR leak_category = ?)")
            args += [category] * 3
        if rule:
            cond.append("(',' || rule_ids || ',') LIKE ?")
            args.append(f"%,{rule},%")
        if min_score is not None:
            cond.append("top_score >= ?")
            args.append(float(min_score))
        if since:
            cond.append("ts >= ?")
            args.append(since)
        if until:
            cond.append("ts <= ?")
            args.append(until)
        if q:
            cond.append("(record_id LIKE ? OR record_hash LIKE ?)")
            args += [f"{q}%", f"{q}%"]
        if source_type:
            cond.append("source_type = ?")
            args.append(source_type)
        if detector:
            cond.append("detector = ?")
            args.append(detector)
        return (" WHERE " + " AND ".join(cond)) if cond else "", args

    def search(self, limit: int = 50, offset: int = 0, **filters) -> list[dict]:
        """Newest first. Filters: decision, direction, label, category, rule, min_score,
        since, until (ISO timestamps), q (record id / hash prefix), source_type, detector."""
        where, args = self._where(**filters)
        limit = max(1, min(int(limit), 1000))
        with self._conn() as c:
            rows = c.execute(f"SELECT * FROM records{where} ORDER BY seq DESC LIMIT ? OFFSET ?",
                             [*args, limit, max(0, int(offset))]).fetchall()
        return [dict(r) for r in rows]

    def count(self, **filters) -> int:
        where, args = self._where(**filters)
        with self._conn() as c:
            return c.execute(f"SELECT COUNT(*) AS n FROM records{where}", args).fetchone()["n"]

    # ----------------------------------------------------------------- stats
    def stats(self, bucket: str = "day", **filters) -> dict:
        """Counts for dashboards: totals, by decision/category/detector, timeline, top rules, scores."""
        if bucket not in ("day", "hour"):
            raise ValueError("bucket must be 'day' or 'hour'")
        width = 10 if bucket == "day" else 13
        where, args = self._where(**filters)
        with self._conn() as c:
            rows = [dict(r) for r in c.execute(f"SELECT * FROM records{where} ORDER BY seq", args)]
        decisions = Counter(r["decision"] for r in rows)
        cats: Counter = Counter()
        for r in rows:
            for k in ("attack_category", "misuse_category", "leak_category"):
                if r[k] and r[f"{k.split('_')[0]}_action"] != "allow":
                    cats[r[k]] += 1
        rule_counts: Counter = Counter()
        for r in rows:
            rule_counts.update(x for x in (r["rule_ids"] or "").split(",") if x)
        timeline: Counter = Counter(((r["ts"] or "")[:width], r["decision"]) for r in rows)
        bins = [0] * 10
        for r in rows:
            bins[min(9, int((r["top_score"] or 0.0) * 10))] += 1
        total = len(rows)
        blocked = decisions.get("block", 0)
        return {
            "total": total,
            "decisions": {k: decisions.get(k, 0) for k in ("allow", "flag", "block")},
            "block_rate": (blocked / total) if total else 0.0,
            "categories": dict(cats.most_common()),
            "detectors": dict(Counter(r["detector"] for r in rows)),
            "directions": dict(Counter(r["direction"] for r in rows)),
            "top_rules": rule_counts.most_common(10),
            "timeline": [{"bucket": b, "decision": d, "count": n} for (b, d), n in sorted(timeline.items())],
            "score_histogram": [{"low": i / 10, "high": (i + 1) / 10, "count": n} for i, n in enumerate(bins)],
        }
