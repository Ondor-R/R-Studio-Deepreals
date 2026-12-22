#!/usr/bin/env python3
"""Launch Tool 4: Deepreals Studio local web app (100% offline, 127.0.0.1:7870)."""

from __future__ import annotations

import argparse
import json
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

SETTINGS_FILE = Path(__file__).resolve().parent / "settings.json"


def _should_auto_open(no_browser_flag: bool) -> bool:
    if no_browser_flag:
        return False
    if SETTINGS_FILE.is_file():
        try:
            data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            return bool(data.get("auto_open_browser", True))
        except Exception:
            pass
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch Deepreals Studio local web interface.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7870, help="Bind port (default: 7870)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print("=" * 60)
    print(f"Deepreals Studio (100% Offline) -> {url}")
    print("Press Ctrl+C to stop.")
    print("=" * 60)

    if _should_auto_open(args.no_browser):
        def _open() -> None:
            time.sleep(1.2)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run("app:app", host=args.host, port=args.port, reload=False, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
