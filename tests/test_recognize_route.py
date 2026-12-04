"""The /api/people/recognize-sync route: the 'sync names to Nextcloud' button.
The host-side forced command is mocked; these prove the gate, the enable guard,
the one-at-a-time lock, and that preview/sync invoke the right verbs."""
import importlib
import json
import sys
import time
import types

import pytest
from fastapi.testclient import TestClient

WRITE = {"Origin": "http://testserver", "X-Photosweep": "1", "Content-Type": "application/json"}
WHO = {"Tailscale-User-Login": "me"}


def _app(tmp_path, monkeypatch, **env):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("PICS_ROOT", str(tmp_path / "pics"))
    monkeypatch.setenv("AUTH_MODE", "header")
    monkeypatch.setenv("OPERATORS", "me")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    for name in [m for m in sys.modules if m.startswith("photosweep")]:
        del sys.modules[name]
    web = importlib.import_module("photosweep.web")
    return web, TestClient(web.app)


def _on(tmp_path, monkeypatch):
    (tmp_path / "recognize-sync.key").write_text("KEY")
    return _app(tmp_path, monkeypatch, RECOGNIZE_SYNC="yes", RECOGNIZE_HOST="root@h")


def _reply(**kw):
    return types.SimpleNamespace(stdout=json.dumps(kw), stderr="", returncode=0)


def test_requires_sign_in(tmp_path, monkeypatch):
    _, client = _app(tmp_path, monkeypatch)
    assert client.get("/api/people/recognize-sync").status_code == 401


def test_disabled_by_default(tmp_path, monkeypatch):
    _, client = _app(tmp_path, monkeypatch)
    r = client.get("/api/people/recognize-sync", headers=WHO)
    assert r.status_code == 200 and r.json() == {"enabled": False}


def test_off_route_404s_on_post(tmp_path, monkeypatch):
    _, client = _app(tmp_path, monkeypatch)
    r = client.post("/api/people/recognize-sync", headers={**WRITE, **WHO},
                    content=json.dumps({"action": "preview"}))
    assert r.status_code == 404 and r.json()["code"] == "RECOGNIZE_SYNC_OFF"


def test_enabled_needs_key_present(tmp_path, monkeypatch):
    # RECOGNIZE_SYNC=yes but no key file -> still disabled
    _, client = _app(tmp_path, monkeypatch, RECOGNIZE_SYNC="yes", RECOGNIZE_HOST="root@h")
    assert client.get("/api/people/recognize-sync", headers=WHO).json() == {"enabled": False}


def test_preview_runs_dry(tmp_path, monkeypatch):
    web, client = _on(tmp_path, monkeypatch)
    from photosweep import recognize
    calls = []
    monkeypatch.setattr(recognize.subprocess, "run",
                        lambda cmd, **kw: calls.append(cmd[-1]) or _reply(
                            status="ok", verb="dry", matched=10, unmatched=2,
                            new_clusters=3, reuse_clusters=1))
    r = client.post("/api/people/recognize-sync", headers={**WRITE, **WHO},
                    content=json.dumps({"action": "preview"}))
    assert r.status_code == 200 and r.json()["matched"] == 10
    assert calls == ["dry"]


def test_bad_action(tmp_path, monkeypatch):
    web, client = _on(tmp_path, monkeypatch)
    r = client.post("/api/people/recognize-sync", headers={**WRITE, **WHO},
                    content=json.dumps({"action": "nope"}))
    assert r.status_code == 400 and r.json()["code"] == "BAD_ACTION"


def test_cross_origin_refused(tmp_path, monkeypatch):
    web, client = _on(tmp_path, monkeypatch)
    bad = {"Origin": "http://evil.example", "X-Photosweep": "1",
           "Content-Type": "application/json", **WHO}
    r = client.post("/api/people/recognize-sync", headers=bad,
                    content=json.dumps({"action": "preview"}))
    assert r.status_code == 403


def test_sync_runs_apply_then_cleanup_and_locks(tmp_path, monkeypatch):
    web, client = _on(tmp_path, monkeypatch)
    from photosweep import recognize
    hold = __import__("threading").Event()

    def fake(cmd, **kw):
        verb = cmd[-1]
        if verb == "apply":
            hold.wait(5)
            return _reply(status="ok", verb="apply", named_total=5, matched=10, unmatched=0)
        if verb == "cleanup":
            return _reply(status="ok", verb="cleanup", deleted=2)
        return _reply(status="ok", verb="status")

    monkeypatch.setattr(recognize.subprocess, "run", fake)
    r = client.post("/api/people/recognize-sync", headers={**WRITE, **WHO},
                    content=json.dumps({"action": "sync"}))
    assert r.status_code == 200 and r.json()["status"] == "started"
    # a second sync while the first runs is refused
    r2 = client.post("/api/people/recognize-sync", headers={**WRITE, **WHO},
                     content=json.dumps({"action": "sync"}))
    assert r2.status_code == 409 and r2.json()["code"] == "SYNC_RUNNING"
    # GET reports running without touching the host
    assert client.get("/api/people/recognize-sync", headers=WHO).json()["running"] is True
    hold.set()
    for _ in range(50):
        if not recognize._state["running"]:
            break
        time.sleep(0.1)
    assert recognize._state["running"] is False
    assert recognize._state["result"]["named_total"] == 5
    assert recognize._state["result"]["cleaned"] == 2
    # the lock is free again: a preview now succeeds
    assert client.post("/api/people/recognize-sync", headers={**WRITE, **WHO},
                       content=json.dumps({"action": "preview"})).status_code == 200


def test_error_output_surfaces(tmp_path, monkeypatch):
    web, client = _on(tmp_path, monkeypatch)
    from photosweep import recognize
    monkeypatch.setattr(recognize.subprocess, "run",
                        lambda cmd, **kw: types.SimpleNamespace(
                            stdout="", stderr="boom", returncode=1))
    r = client.post("/api/people/recognize-sync", headers={**WRITE, **WHO},
                    content=json.dumps({"action": "preview"}))
    assert r.status_code == 200 and r.json()["status"] == "error"
