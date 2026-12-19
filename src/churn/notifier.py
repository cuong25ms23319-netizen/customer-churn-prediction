"""Alert inbox: receives alerts from Prometheus and shows them as messages on a web page.

Prometheus is pointed at this service as its Alertmanager (`alerting:` in prometheus.yml) and
posts the active alerts to `/api/v2/alerts`, repeating them about once a minute. The inbox turns
that stream into one message when an alert starts firing and one when it is resolved, adds what
the operator should do (the table of docs/ALERT_RUNBOOK.md), and serves:

- `/`              the inbox page (api/static/alerts.html)
- `/api/messages`  the messages as JSON, newest first
- `/api/test`      POST: add a message marked as a test, to check the page without an incident

It is a small stand-in for Alertmanager plus a chat channel: no grouping, silences or retries.
It runs as its own container so that an `ApiDown` message can still be delivered.

    python -m churn.notifier --port 9094
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).resolve().parents[2] / "api/static/alerts.html"
MAX_MESSAGES = 200
MAX_BODY = 1 << 20

# What the machine already did and what a person should do: docs/ALERT_RUNBOOK.md.
PLAYBOOK = {
    "ApiDown": {
        "title": "API không phản hồi",
        "auto": "Không",
        "todo": "Xem log (docker compose logs api), rồi bật lại API.",
    },
    "HighErrorRate": {
        "title": "Tỉ lệ lỗi 5xx cao",
        "auto": "Không",
        "todo": "Xem log. Nếu lỗi bắt đầu sau khi đổi model thì quay về model cũ (make switch).",
    },
    "FeatureDrift": {
        "title": "Dữ liệu đầu vào lệch so với lúc huấn luyện",
        "auto": "Không",
        "todo": "Tìm cột bị lệch ở bảng Drift. Lỗi nhập liệu thì sửa nguồn; thay đổi thật thì "
        "thu thập dữ liệu có nhãn rồi huấn luyện lại.",
    },
    "ScoreDrift": {
        "title": "Phân bố điểm churn thay đổi",
        "auto": "Không",
        "todo": "Xem FeatureDrift có kêu cùng không và model có vừa đổi không; tạm xem lại danh "
        "sách khách rủi ro cao bằng tay.",
    },
    "RetrainFailed": {
        "title": "Huấn luyện lại không thành công",
        "auto": "Giữ model đang chạy, bỏ model không đạt",
        "todo": "Đọc lý do trong tin nhắn, sửa dữ liệu, chạy lại make retrain.",
    },
    "DeployFailed": {
        "title": "Tự động deploy lỗi",
        "auto": "Đã thử quay về bản cũ",
        "todo": "Kiểm tra API trước (/ready), rồi sửa image hoặc model.",
    },
}


def _parse(ts: str | None) -> datetime | None:
    if not ts or ts.startswith("0001-"):
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


class Inbox:
    """Turns repeated alert posts into one message per state change."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.active: dict[str, str] = {}  # alert fingerprint -> start time
        self.messages: list[dict] = []
        self.next_id = 1
        if path and path.exists():
            try:
                saved = json.loads(path.read_text())
                self.active, self.messages = saved["active"], saved["messages"]
                self.next_id = max((m["id"] for m in self.messages), default=0) + 1
            except (ValueError, KeyError, TypeError):
                pass  # a damaged file only loses history

    def _add(self, status: str, alert: dict, now: datetime, test: bool = False) -> dict:
        labels = alert.get("labels") or {}
        notes = alert.get("annotations") or {}
        name = labels.get("alertname", "unknown")
        play = PLAYBOOK.get(name, {})
        start = _parse(alert.get("startsAt"))
        message = {
            "id": self.next_id,
            "time": now.isoformat(timespec="seconds"),
            "status": status,
            "name": name,
            "title": play.get("title", name),
            "severity": labels.get("severity", "none"),
            "summary": notes.get("summary", ""),
            "auto": play.get("auto", ""),
            "todo": notes.get("runbook") or play.get("todo", ""),
            "started": start.isoformat(timespec="seconds") if start else None,
            "minutes": round((now - start).total_seconds() / 60, 1) if start else None,
            "labels": {k: v for k, v in labels.items() if k not in ("alertname", "severity")},
            "test": test,
        }
        self.next_id += 1
        self.messages.insert(0, message)
        del self.messages[MAX_MESSAGES:]
        return message

    def receive(self, alerts: list[dict], now: datetime | None = None) -> list[dict]:
        """Record a post from Prometheus; returns the messages it produced."""
        now = now or datetime.now(UTC)
        new = []
        with self.lock:
            for alert in alerts:
                labels = alert.get("labels") or {}
                key = json.dumps(sorted(labels.items()))
                end = _parse(alert.get("endsAt"))
                resolved = end is not None and end <= now
                if resolved and key in self.active:
                    del self.active[key]
                    new.append(self._add("resolved", alert, now))
                elif not resolved and key not in self.active:
                    self.active[key] = alert.get("startsAt") or now.isoformat()
                    new.append(self._add("firing", alert, now))
            if new:
                self._save()
        return new

    def test_message(self, now: datetime | None = None) -> dict:
        now = now or datetime.now(UTC)
        alert = {
            "labels": {"alertname": "ApiDown", "severity": "critical"},
            "annotations": {"summary": "Tin thử từ trang hộp thư, không có sự cố nào."},
            "startsAt": now.isoformat(),
        }
        with self.lock:
            message = self._add("firing", alert, now, test=True)
            self._save()
        return message

    def snapshot(self) -> dict:
        with self.lock:
            return {"firing": len(self.active), "messages": list(self.messages)}

    def _save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"active": self.active, "messages": self.messages}))
            tmp.replace(self.path)


def make_handler(inbox: Inbox, page: Path = PAGE):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, kind: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")  # read by the /ui page
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, body) -> None:
            self._send(code, json.dumps(body, ensure_ascii=False).encode())

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path == "/api/messages":
                self._json(200, inbox.snapshot())
            elif path in ("/healthz", "/-/healthy", "/-/ready"):
                self._json(200, {"status": "ok"})
            elif path in ("/", "/index.html"):
                self._send(200, page.read_bytes(), "text/html; charset=utf-8")
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            path = self.path.split("?")[0]
            if path == "/api/test":
                self._json(200, inbox.test_message())
                return
            if path not in ("/api/v2/alerts", "/api/v1/alerts"):
                self._json(404, {"error": "not found"})
                return
            size = int(self.headers.get("Content-Length") or 0)
            if size > MAX_BODY:
                self._json(413, {"error": "body too large"})
                return
            try:
                alerts = json.loads(self.rfile.read(size) or b"[]")
                if not isinstance(alerts, list):
                    raise ValueError("expected a list of alerts")
                new = inbox.receive([a for a in alerts if isinstance(a, dict)])
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
                return
            for m in new:
                print(f"{m['status']} {m['name']} ({m['severity']}): {m['summary']}", flush=True)
            self._json(200, {"received": len(alerts), "messages": len(new)})

        def log_message(self, *args) -> None:  # the message lines above are the log
            pass

    return Handler


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - runs forever
    parser = argparse.ArgumentParser(description="Alert inbox for Prometheus alerts")
    parser.add_argument("--port", type=int, default=9094)
    parser.add_argument("--store", default=os.environ.get("ALERT_INBOX", "ops/alerts/inbox.json"))
    args = parser.parse_args(argv)
    inbox = Inbox(Path(args.store) if args.store else None)
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(inbox))
    print(f"alert inbox on :{args.port}, store {args.store or 'memory'}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
