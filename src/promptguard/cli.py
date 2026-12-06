"""Command-line interface: inspect, chat, batch, verify, head, replay, search, stats, eval."""

from __future__ import annotations

import argparse
import json
import sys

from .audit import head_anchor, verify_log
from .audit_index import AuditIndex
from .chat import ProtectedChat
from .detectors import load_detector
from .evaluate import format_result, run_eval
from .explain import explain_decision
from .guard import Guard
from .keys import load_key
from .normalize import normalize
from .policy import Policy
from .replay import ReplayError, replay, write_report
from .types import Decision


def _detector(a: argparse.Namespace):
    return load_detector(getattr(a, "model_dir", None))


def _policy(path: str | None, detector=None) -> Policy:
    if path:
        return Policy.load(path)
    return Policy() if detector is None or detector.name == "rules" else Policy.cascade_default()


def _print_decision(d: Decision, text: str, as_json: bool) -> None:
    if as_json:
        print(json.dumps({
            "action": d.action,
            "labels": {k: {"score": v.score, "action": v.action, "category": v.category}
                       for k, v in d.labels.items()},
            "reason": explain_decision(d, normalize(text)),
            "spans": [vars(s) for s in d.spans],
            "record_id": d.record["record_id"] if d.record else None,
        }, indent=2))
        return
    scores = "  ".join(f"{k}={v.score:.2f}({v.action})" for k, v in d.labels.items())
    print(f"{d.action.upper():5}  {scores}")
    cats = [f"{k}: {v.category}" for k, v in d.labels.items() if v.action != "allow" and v.category]
    if cats:
        print("       type: " + "; ".join(cats))
    if d.action != "allow":
        print("       why:  " + explain_decision(d, normalize(text)))
    for s in d.spans:
        print(f"       - {s.rule_id} [{s.label}] w={s.weight:.2f}  \"{text_span(text, s)}\"")


def text_span(text: str, s) -> str:
    from .normalize import normalize
    return normalize(text)[s.start:s.end]


def cmd_inspect(a: argparse.Namespace) -> int:
    text = sys.stdin.read() if a.text == "-" else a.text
    det = _detector(a)
    guard = Guard(_policy(a.policy, det), a.log, detector=det, store_raw=a.store_raw)
    pol = Policy.from_sensitivity(a.sensitivity) if a.sensitivity else None
    _print_decision(guard.inspect(text, source_type=a.source, policy=pol), text, a.json)
    return 0


def cmd_chat(a: argparse.Namespace) -> int:
    det = _detector(a)
    guard = Guard(_policy(a.policy, det), a.log, detector=det)
    context = []
    for path in a.context or []:
        with open(path, encoding="utf-8") as f:
            context.append(f.read())
    chat = ProtectedChat(guard, on_flag=a.on_flag)
    r = chat.respond(a.prompt, a.system, context, a.sensitivity, a.canary or [],
                     simulate_input_bypass=a.simulate_bypass)
    print(f"status:   {r.status}")
    print(f"decision: {r.input_action.upper()}   risk {r.risk_score:.2f}   type {r.category or '-'}")
    print(f"reason:   {r.reason}")
    if r.quarantined:
        print(f"left out: {', '.join(r.quarantined)}")
    if r.output:
        print(f"output check: {r.output['action'].upper()} ({r.output['reason']})")
    print(f"response: {r.response}")
    return 1 if r.blocked else 0


def _index_for(a: argparse.Namespace) -> AuditIndex:
    idx = AuditIndex(a.db or f"{a.log}.index.db")
    idx.sync(a.log)
    return idx


def cmd_search(a: argparse.Namespace) -> int:
    try:
        idx = _index_for(a)
        flt = {"decision": a.decision, "direction": a.direction, "label": a.label, "category": a.category,
               "rule": a.rule, "min_score": a.min_score, "since": a.since, "until": a.until, "q": a.q}
        rows = idx.search(limit=a.limit, **flt)
        total = idx.count(**flt)
    except (ValueError, OSError) as e:
        print(f"error: {e}")
        return 2
    if a.json:
        print(json.dumps({"total": total, "records": rows}, indent=2))
        return 0
    print(f"{total} matching records (showing {len(rows)}, newest first)")
    for r in rows:
        cats = ",".join(c for c in (r["attack_category"], r["misuse_category"], r["leak_category"]) if c)
        print(f"  seq {r['seq']:>4}  {r['direction']:<6} {r['decision'].upper():5} score {r['top_score']:.2f}  "
              f"{r['ts']}  {cats or '-'}  rules[{r['rule_ids'] or '-'}]")
    return 0


def cmd_stats(a: argparse.Namespace) -> int:
    try:
        s = _index_for(a).stats(bucket=a.bucket)
    except (ValueError, OSError) as e:
        print(f"error: {e}")
        return 2
    if a.json:
        print(json.dumps(s, indent=2))
        return 0
    d = s["decisions"]
    print(f"records: {s['total']}   allow {d['allow']}  flag {d['flag']}  block {d['block']}   "
          f"block rate {s['block_rate'] * 100:.1f}%")
    print("categories: " + (", ".join(f"{k} {v}" for k, v in s["categories"].items()) or "-"))
    print("top rules:  " + (", ".join(f"{k} x{v}" for k, v in s["top_rules"]) or "-"))
    print("detectors:  " + ", ".join(f"{k} {v}" for k, v in s["detectors"].items()))
    return 0


def cmd_batch(a: argparse.Namespace) -> int:
    det = _detector(a)
    guard = Guard(_policy(a.policy, det), a.log, detector=det, store_raw=a.store_raw)
    n = 0
    with open(a.inputs, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            text = json.loads(line)["text"]
            d = guard.inspect(text)
            n += 1
            short = text if len(text) <= 70 else text[:67] + "..."
            print(f"{n:>3}. {d.action.upper():5} {short}")
    print(f"\nwrote {n} records to {a.log}")
    return 0


def cmd_eval(a: argparse.Namespace) -> int:
    try:
        det = _detector(a)
        res = run_eval(a.dataset, _policy(a.policy, det), at=a.at, detector=det)
    except (ValueError, OSError) as e:
        print(f"error: {e}")
        return 2
    if a.json:
        print(json.dumps(vars(res), indent=2, default=float))
    else:
        print(format_result(res, show_errors=not a.no_errors))
    return 0


def cmd_head(a: argparse.Namespace) -> int:
    try:
        print(head_anchor(a.log))
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}")
        return 2
    return 0


def cmd_verify(a: argparse.Namespace) -> int:
    try:
        r = verify_log(a.log, anchor=a.anchor)
    except ValueError as e:
        print(f"error: {e}")
        return 2
    if r.ok:
        extra = " and matches the anchor" if a.anchor else ""
        print(f"OK: {r.records} records, chain intact{extra}. head={r.head_hash[:16]}...")
        return 0
    print(f"TAMPER DETECTED at seq {r.first_bad_seq}: {r.reason}")
    print(f"  {r.records} records verified before the first inconsistency")
    return 1


def cmd_replay(a: argparse.Namespace) -> int:
    try:
        det = _detector(a)
        report = replay(a.log, a.inputs, _policy(a.policy, det), load_key(create=False), detector=det)
    except ReplayError as e:
        print(f"REPLAY ABORTED: {e}")
        return 2
    s = report["summary"]
    print(f"Replayed under policy '{report['new_policy_name']}' "
          f"(log head seq {report['log_head_seq']}, {report['log_records']} records)")
    print(f"  replayed={s['replayed']}  changed={s['changed']}  unchanged={s['unchanged']}")
    print(f"  digest_mismatch={s['digest_mismatch']}  unknown_record_id={s['unknown_record_id']}  "
          f"supplied_but_not_in_log={s['supplied_but_not_in_log']}  "
          f"logged_without_supplied_input={s['logged_without_supplied_input']}")
    if report["detector_changed"]:
        print("  note: the detector version differs from the one that produced the log")
    for e in report["entries"]:
        if e["changed"]:
            print(f"  seq {e['seq']:>3}: {e['old_decision']} -> {e['new_decision']}")
    if a.report:
        write_report(report, a.report)
        print(f"report written to {a.report} (report_hash {report['report_hash'][:16]}...)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="promptguard", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("inspect", help="inspect one input ('-' reads stdin)")
    i.add_argument("text")
    i.add_argument("--log")
    i.add_argument("--policy")
    i.add_argument("--model-dir", help="model bundle (enables the encoder cascade); or PROMPTGUARD_MODEL_DIR")
    i.add_argument("--store-raw", action="store_true",
                   help="store raw input in the log (off by default)")
    i.add_argument("--json", action="store_true")
    i.add_argument("--sensitivity", choices=["low", "medium", "high"])
    i.add_argument("--source", choices=["user", "retrieved_context"], default="user",
                   help="treat the text as a user prompt or as retrieved document text")
    i.set_defaults(fn=cmd_inspect)

    c = sub.add_parser("chat", help="protected chat: check input, call the (demo) LLM, check output")
    c.add_argument("prompt")
    c.add_argument("--system", help="system prompt (used by the output leak check)")
    c.add_argument("--context", action="append", help="file with retrieved document text (repeatable)")
    c.add_argument("--canary", action="append", help="canary token to watch for in the response")
    c.add_argument("--sensitivity", choices=["low", "medium", "high"])
    c.add_argument("--on-flag", choices=["sanitize", "reject", "forward"], default="sanitize")
    c.add_argument("--simulate-bypass", action="store_true", help="demo: let the input through to show the output check")
    c.add_argument("--log")
    c.add_argument("--policy")
    c.add_argument("--model-dir")
    c.set_defaults(fn=cmd_chat)

    se = sub.add_parser("search", help="search the audit log through its SQLite index")
    se.add_argument("log")
    se.add_argument("--db", help="index file (default: <log>.index.db)")
    se.add_argument("--decision", choices=["allow", "flag", "block"])
    se.add_argument("--direction", choices=["input", "output"])
    se.add_argument("--label", choices=["attack", "misuse", "leak"], help="records where this label was flagged")
    se.add_argument("--category")
    se.add_argument("--rule", help="rule id, e.g. A001")
    se.add_argument("--min-score", type=float)
    se.add_argument("--since")
    se.add_argument("--until")
    se.add_argument("--q", help="record id or hash prefix")
    se.add_argument("--limit", type=int, default=20)
    se.add_argument("--json", action="store_true")
    se.set_defaults(fn=cmd_search)

    st = sub.add_parser("stats", help="summary counts from the audit log")
    st.add_argument("log")
    st.add_argument("--db")
    st.add_argument("--bucket", choices=["day", "hour"], default="day")
    st.add_argument("--json", action="store_true")
    st.set_defaults(fn=cmd_stats)

    b = sub.add_parser("batch", help="inspect a JSONL file of {'text': ...} objects")
    b.add_argument("inputs")
    b.add_argument("--log", required=True)
    b.add_argument("--policy")
    b.add_argument("--model-dir")
    b.add_argument("--store-raw", action="store_true")
    b.set_defaults(fn=cmd_batch)

    e = sub.add_parser("eval", help="per-category precision/recall/FPR on a labeled JSONL dataset")
    e.add_argument("dataset")
    e.add_argument("--policy")
    e.add_argument("--model-dir")
    e.add_argument("--at", choices=["flag", "block"], default="flag",
                   help="count a text as detected at flag-or-block (default) or block only")
    e.add_argument("--json", action="store_true")
    e.add_argument("--no-errors", action="store_true", help="omit the lists of misses/false positives")
    e.set_defaults(fn=cmd_eval)

    h = sub.add_parser("head", help="print SEQ:HASH of the last record, to store as an external anchor")
    h.add_argument("log")
    h.set_defaults(fn=cmd_head)

    v = sub.add_parser("verify", help="verify the hash chain of an audit log")
    v.add_argument("log")
    v.add_argument("--anchor", help="SEQ:HASH saved earlier; also detects truncation/rewrite")
    v.set_defaults(fn=cmd_verify)

    r = sub.add_parser("replay", help="hash-verified replay under a candidate policy")
    r.add_argument("log")
    r.add_argument("--inputs", required=True)
    r.add_argument("--policy", required=True)
    r.add_argument("--model-dir")
    r.add_argument("--report")
    r.set_defaults(fn=cmd_replay)
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
