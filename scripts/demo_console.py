"""Demo console: one web page with buttons for the live demo (make demo-console).

http://127.0.0.1:8090 runs on the host, next to the Compose stack. Each button runs one fixed
command from ACTIONS below and streams its output to the page; the page sends only the action's
name, never a command. One action at a time. Standard library only.

Safety: it listens on 127.0.0.1 only, accepts only Host: localhost/127.0.0.1 (DNS rebinding), and
needs the X-Demo header on POST, which a page from another site cannot send without a CORS
preflight this server never answers.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).with_suffix(".html")
PORT = int(os.environ.get("DEMO_PORT", "8090"))
API = os.environ.get("BASE_URL", "http://localhost:8000")
PY = str(ROOT / ".venv/bin/python")

# name -> (title, commands run in order with bash -c; stop at the first failure)
ACTIONS: dict[str, tuple[str, list[str]]] = {
    "registry": ("Model registry", ["make registry"]),
    "retrain_pass": (
        "Retrain: 500 new customers (seed 12, passes the gate)",
        [f"{PY} scripts/make_incoming_sample.py --n 500 --seed 12", "make retrain FORCE=1"],
    ),
    "retrain_reject": (
        "Retrain: 500 new customers (seed 11, rejected on fairness)",
        [f"{PY} scripts/make_incoming_sample.py --n 500 --seed 11", "make retrain FORCE=1"],
    ),
    "promote_challenger": ("Promote the challenger to champion", ["__promote_challenger__"]),
    "promote_v5": (
        "Promote v5 back to champion",
        ['make promote MV=5 REASON="demo: back to v5"'],
    ),
    "update_model": ("Serve the champion (deploy agent)", ["make update-model"]),
    "smoke": ("Smoke test", ["make smoke"]),
    "api_stop": ("Stop the API (ApiDown alert)", ["docker compose stop api"]),
    "api_start": ("Start the API", ["docker compose start api", "make smoke"]),
    "alert_test": ("Send a test alert to Telegram", ["make alert-test"]),
    "drift": ("Send drifted traffic (600 requests)", ["make drift-demo MODE=drift N=600"]),
    "normal": ("Send normal traffic (600 requests)", ["make drift-demo MODE=normal N=600"]),
}

_busy = threading.Lock()


def _stream(cmd: str, write) -> int:
    write(f"$ {cmd}\n")
    proc = subprocess.Popen(
        ["bash", "-c", cmd],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=os.environ | {"PYTHONUNBUFFERED": "1", "COMPOSE_PROGRESS": "plain"},
    )
    assert proc.stdout is not None
    for line in iter(proc.stdout.readline, b""):
        write(line.decode("utf-8", "replace"))
    return proc.wait()


def _challenger(write) -> str | None:
    out = subprocess.run(
        ["make", "registry"], cwd=ROOT, capture_output=True, text=True, check=False
    ).stdout
    for line in out.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 5 and re.fullmatch(r"\d+", cells[0]) and "challenger" in cells[4]:
            return cells[0]
    write("No version has the challenger alias: run a retrain that passes the gate first.\n")
    return None


def run_action(name: str, write) -> int:
    for cmd in ACTIONS[name][1]:
        if cmd == "__promote_challenger__":
            mv = _challenger(write)
            if mv is None:
                return 1
            cmd = f'make promote MV={mv} REASON="demo: challenger passed the quality gate"'
        code = _stream(cmd, write)
        if code != 0:
            write(f"\nexit code {code}\n")
            return code
    write("\ndone\n")
    return 0


def status() -> dict:
    out: dict = {}
    try:
        with urllib.request.urlopen(f"{API}/ready", timeout=2) as r:
            out["api"] = json.load(r)
    except OSError:
        out["api"] = None
    for task in ("retrain", "deploy"):
        path = ROOT / "ops/status" / f"{task}.json"
        out[task] = json.loads(path.read_text()) if path.is_file() else None
    out["busy"] = _busy.locked()
    return out


class Handler(BaseHTTPRequestHandler):
    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        return host in ("localhost", "127.0.0.1")

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if not self._host_ok():
            return self._send(403, b"forbidden", "text/plain")
        if self.path == "/":
            actions = {k: v[0] for k, v in ACTIONS.items()}
            html = PAGE.read_text().replace("__ACTIONS__", json.dumps(actions))
            return self._send(200, html.encode(), "text/html; charset=utf-8")
        if self.path == "/status":
            return self._send(200, json.dumps(status()).encode(), "application/json")
        self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        name = self.path.removeprefix("/run/")
        if not self._host_ok() or self.headers.get("X-Demo") != "1":
            return self._send(403, b"forbidden", "text/plain")
        if name not in ACTIONS:
            return self._send(404, b"unknown action", "text/plain")
        if not _busy.acquire(blocking=False):
            return self._send(409, b"another action is running", "text/plain")
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

            def write(text: str) -> None:
                self.wfile.write(text.encode())
                self.wfile.flush()

            run_action(name, write)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the page was closed; the command has still finished
        finally:
            _busy.release()

    def log_message(self, fmt: str, *args) -> None:
        if self.command == "POST":
            sys.stderr.write(f"{self.address_string()} {fmt % args}\n")


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"demo console on http://127.0.0.1:{PORT} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
