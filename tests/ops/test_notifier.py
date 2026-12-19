import json
import threading
import urllib.request
from datetime import UTC, datetime, timedelta
from http.server import ThreadingHTTPServer

import pytest

from churn import notifier

NOW = datetime(2026, 12, 19, 10, 0, tzinfo=UTC)


def _alert(name="ApiDown", severity="critical", start=NOW, end=None, **notes):
    end = end or start + timedelta(minutes=4)  # Prometheus sets a future end while firing
    return {
        "labels": {"alertname": name, "severity": severity, "job": "churn-api"},
        "annotations": {"summary": "churn-api target is down"} | notes,
        "startsAt": start.isoformat(),
        "endsAt": end.isoformat(),
    }


def test_one_message_per_state_change():
    inbox = notifier.Inbox()
    assert [m["status"] for m in inbox.receive([_alert()], NOW)] == ["firing"]
    assert inbox.receive([_alert()], NOW + timedelta(minutes=1)) == []  # the repeat is ignored
    done = inbox.receive([_alert(end=NOW + timedelta(minutes=3))], NOW + timedelta(minutes=3))
    assert [m["status"] for m in done] == ["resolved"]
    assert done[0]["minutes"] == 3.0
    snap = inbox.snapshot()
    assert snap["firing"] == 0
    assert [m["status"] for m in snap["messages"]] == ["resolved", "firing"]  # newest first


def test_message_carries_what_to_do():
    inbox = notifier.Inbox()
    (m,) = inbox.receive([_alert()], NOW)
    assert m["title"] == "API không phản hồi" and "bật lại API" in m["todo"]
    assert m["labels"] == {"job": "churn-api"} and m["test"] is False
    (d,) = inbox.receive([_alert("FeatureDrift", "warning", runbook="Check the Drift panel")], NOW)
    assert d["todo"] == "Check the Drift panel"  # the rule's own runbook wins
    (u,) = inbox.receive([_alert("SomethingNew", "info")], NOW)
    assert u["title"] == "SomethingNew" and u["todo"] == ""


def test_resolved_without_a_firing_message_is_ignored():
    inbox = notifier.Inbox()
    assert inbox.receive([_alert(end=NOW - timedelta(minutes=1))], NOW) == []


def test_history_survives_a_restart_and_is_capped(tmp_path):
    path = tmp_path / "alerts/inbox.json"
    inbox = notifier.Inbox(path)
    inbox.receive([_alert()], NOW)
    again = notifier.Inbox(path)
    assert again.snapshot()["firing"] == 1
    assert again.receive([_alert()], NOW + timedelta(minutes=1)) == []  # still known as firing
    assert again.test_message(NOW)["id"] == 2
    for i in range(notifier.MAX_MESSAGES + 5):
        again.receive([_alert(f"A{i}")], NOW)
    assert len(again.snapshot()["messages"]) == notifier.MAX_MESSAGES
    path.write_text("not json")
    assert notifier.Inbox(path).snapshot() == {"firing": 0, "messages": []}


@pytest.fixture()
def server(tmp_path):
    page = tmp_path / "alerts.html"
    page.write_text("<!DOCTYPE html><title>inbox</title>")
    inbox = notifier.Inbox()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), notifier.make_handler(inbox, page))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _call(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


def test_http_endpoints(server):
    future = datetime.now(UTC) + timedelta(minutes=4)
    code, body = _call(f"{server}/api/v2/alerts", [_alert(start=datetime.now(UTC), end=future)])
    assert code == 200 and json.loads(body) == {"received": 1, "messages": 1}
    code, body = _call(f"{server}/api/messages")
    snap = json.loads(body)
    assert code == 200 and snap["firing"] == 1 and snap["messages"][0]["name"] == "ApiDown"
    assert _call(f"{server}/")[1].startswith(b"<!DOCTYPE html>")
    assert _call(f"{server}/-/healthy")[0] == 200
    assert _call(f"{server}/api/v2/alerts", {"not": "a list"})[0] == 400
    assert _call(f"{server}/nope")[0] == 404
    code, body = _call(f"{server}/api/test", {})
    assert code == 200 and json.loads(body)["test"] is True
