"""Run the PromptGuard web demo on http://127.0.0.1:8000

    python scripts/serve_demo.py            # uses the encoder cascade if a model bundle is available
    python scripts/serve_demo.py --rules    # rules only
    python scripts/serve_demo.py --no-browser

Demo mode adds endpoints that deliberately corrupt the audit log so tamper detection can
be shown live. It binds to localhost only. Never run it against real data. Everything it
writes goes under demo_run/ (git-ignored); the log is recreated on every start.
"""

from __future__ import annotations

import importlib.util
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "demo_run"
BUNDLE = ROOT / "models" / "promptguard-distilroberta-int8"
PORT = 8000


def main() -> int:
    from promptguard.detectors import RulesDetector, load_detector
    from promptguard.keys import load_key
    from promptguard.service import create_app

    RUN.mkdir(exist_ok=True)
    os.environ["PROMPTGUARD_KEY_FILE"] = str(RUN / "web.key")
    os.environ.pop("PROMPTGUARD_KEY", None)
    log = RUN / "web_audit.jsonl"
    for stale in (log, Path(f"{log}.clean")):
        stale.unlink(missing_ok=True)

    use_model = "--rules" not in sys.argv and BUNDLE.exists() and all(
        importlib.util.find_spec(m) is not None for m in ("onnxruntime", "tokenizers"))
    detector = load_detector(BUNDLE) if use_model else RulesDetector()
    print(f"detector: {detector.name}" + ("" if use_model else "  (rules only; see the README to enable the encoder)"))

    app = create_app(log_path=str(log), key=load_key(), detector=detector, demo=True)
    url = f"http://127.0.0.1:{PORT}"
    if _port_open():
        print(f"ERROR: something is already listening on port {PORT}. Close the other copy of the demo "
              "(or whatever uses that port) and try again.")
        return 1
    print(f"starting server on {url} ... keep this window open; press Ctrl+C to stop", flush=True)
    threading.Thread(target=_open_when_ready, args=(url, "--no-browser" not in sys.argv), daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
    return 0


def _port_open() -> bool:
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", PORT)) == 0


def _open_when_ready(url: str, open_browser: bool) -> None:
    """Wait until the server accepts connections, then announce it and open the browser."""
    for _ in range(300):
        if _port_open():
            print(f"READY: open {url} in your browser", flush=True)
            if open_browser:
                webbrowser.open(url)
            return
        time.sleep(0.2)


if __name__ == "__main__":
    raise SystemExit(main())
