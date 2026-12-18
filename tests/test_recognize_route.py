"""The /api/people/recognize-sync route: the 'sync names to Nextcloud' button.
The host-side forced command is mocked; these prove the gate, the enable guard,
the one-at-a-time lock, that preview/sync invoke the right verbs, that a sync
needs the preview the user saw, and how every exit status of the host engine is
shown. The engine's status lines and messages come from recognize_engine_cases."""
import importlib
import json
import subprocess
import sys
import time
import types

import pytest
from fastapi.testclient import TestClient

import recognize_engine_cases as cases

SHA = "ab" * 32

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


def _raw(rc, stdout="", stderr=""):
    return types.SimpleNamespace(stdout=stdout + "\n", stderr=stderr, returncode=rc)


def _dry_ok(sha=SHA, matched=2):
    return _reply(**{**json.loads(cases.DRY_OK % sha), "matched": matched})


def _post(client, body):
    return client.post("/api/people/recognize-sync", headers={**WRITE, **WHO}, content=json.dumps(body))


def _wait_idle(recognize):
    for _ in range(50):
        if not recognize._state["running"]:
            return
        time.sleep(0.1)
    raise AssertionError("the sync never finished")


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
                        lambda cmd, **kw: calls.append(cmd[-1]) or _dry_ok(matched=10))
    r = client.post("/api/people/recognize-sync", headers={**WRITE, **WHO},
                    content=json.dumps({"action": "preview"}))
    d = r.json()
    assert r.status_code == 200 and d["matched"] == 10
    # what the user confirms: the counts, the caps, and the map's hash
    assert (d["changes"], d["new_clusters"], d["max_changes"], d["max_new_clusters"]) == (2, 2, 1000, 25)
    assert d["map_sha256"] == SHA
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
        if verb == "dry":
            return _dry_ok()
        return _reply(status="ok", verb="status")

    monkeypatch.setattr(recognize.subprocess, "run", fake)
    monkeypatch.setattr(recognize, "_preview", {"sha": SHA, "at": time.time(), "matched": 10})
    r = client.post("/api/people/recognize-sync", headers={**WRITE, **WHO},
                    content=json.dumps({"action": "sync", "map_sha256": SHA}))
    assert r.status_code == 200 and r.json()["status"] == "started"
    # a second sync while the first runs is refused
    r2 = client.post("/api/people/recognize-sync", headers={**WRITE, **WHO},
                     content=json.dumps({"action": "sync", "map_sha256": SHA}))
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
    # a failed preview is an error the user sees, never a summary with a Sync button
    web, client = _on(tmp_path, monkeypatch)
    from photosweep import recognize
    monkeypatch.setattr(recognize.subprocess, "run",
                        lambda cmd, **kw: types.SimpleNamespace(
                            stdout="", stderr="boom", returncode=1))
    r = client.post("/api/people/recognize-sync", headers={**WRITE, **WHO},
                    content=json.dumps({"action": "preview"}))
    assert r.status_code == 502 and r.json()["code"] == "HOST_FAILED" and "boom" in r.json()["message"]
    assert recognize._preview is None


# ---- a sync needs the preview the user saw ------------------------------------

def _host(monkeypatch, recognize, replies):
    """Fake the host: each verb answers from `replies` (a reply or a list used in
    turn). Returns the verbs called, in order."""
    calls = []

    def fake(cmd, **kw):
        verb = cmd[-1]
        calls.append(verb)
        r = replies.get(verb, _reply(status="ok", verb=verb))
        return r.pop(0) if isinstance(r, list) else r

    monkeypatch.setattr(recognize.subprocess, "run", fake)
    return calls


def test_sync_without_a_preview_is_refused_and_calls_nothing(tmp_path, monkeypatch):
    web, client = _on(tmp_path, monkeypatch)
    from photosweep import recognize
    calls = _host(monkeypatch, recognize, {})
    r = _post(client, {"action": "sync", "map_sha256": SHA})
    assert r.status_code == 409 and r.json()["code"] == "PREVIEW_REQUIRED"
    assert calls == []


def test_sync_must_name_the_map_it_previewed(tmp_path, monkeypatch):
    web, client = _on(tmp_path, monkeypatch)
    from photosweep import recognize
    calls = _host(monkeypatch, recognize, {"dry": _dry_ok()})
    assert _post(client, {"action": "preview"}).status_code == 200
    for body in ({"action": "sync"}, {"action": "sync", "map_sha256": "cd" * 32},
                 {"action": "sync", "map_sha256": SHA.upper()}, {"action": "sync", "map_sha256": 5}):
        r = _post(client, body)
        assert r.status_code == 409 and r.json()["code"] == "PREVIEW_MISMATCH", body
    assert calls == ["dry"]


def test_one_preview_serves_one_sync(tmp_path, monkeypatch):
    web, client = _on(tmp_path, monkeypatch)
    from photosweep import recognize
    calls = _host(monkeypatch, recognize, {"dry": _dry_ok(),
                                           "apply": _raw(0, cases.APPLY_OK),
                                           "cleanup": _reply(status="ok", verb="cleanup", deleted=0)})
    _post(client, {"action": "preview"})
    assert _post(client, {"action": "sync", "map_sha256": SHA}).json() == {"status": "started"}
    _wait_idle(recognize)
    assert recognize._state["result"]["updated"] == 2 and recognize._state["error"] is None
    r = _post(client, {"action": "sync", "map_sha256": SHA})
    assert r.status_code == 409 and r.json()["code"] == "PREVIEW_REQUIRED"
    assert calls == ["dry", "apply", "cleanup"]


def test_an_old_preview_is_refused_before_the_host(tmp_path, monkeypatch):
    web, client = _on(tmp_path, monkeypatch)
    from photosweep import recognize
    calls = _host(monkeypatch, recognize, {"dry": _dry_ok()})
    _post(client, {"action": "preview"})
    recognize._preview["at"] -= recognize.PREVIEW_MAX_AGE + 1
    r = _post(client, {"action": "sync", "map_sha256": SHA})
    assert r.status_code == 409 and r.json()["code"] == "PREVIEW_EXPIRED"
    assert calls == ["dry"]
    assert recognize.PREVIEW_MAX_AGE < 3600   # inside the engine's hour, with room for its re-match


def test_an_empty_preview_cannot_be_synced(tmp_path, monkeypatch):
    web, client = _on(tmp_path, monkeypatch)
    from photosweep import recognize
    calls = _host(monkeypatch, recognize, {"dry": _dry_ok(matched=0)})
    _post(client, {"action": "preview"})
    r = _post(client, {"action": "sync", "map_sha256": SHA})
    assert r.status_code == 409 and r.json()["code"] == "NOTHING_TO_SYNC"
    assert calls == ["dry"]


@pytest.mark.parametrize("sha", [None, "", "xyz", "AB" * 32, "ab" * 31])
def test_a_preview_without_a_valid_hash_arms_nothing(tmp_path, monkeypatch, sha):
    web, client = _on(tmp_path, monkeypatch)
    from photosweep import recognize
    line = json.loads(cases.DRY_OK % "x")
    if sha is None:
        del line["map_sha256"]
    else:
        line["map_sha256"] = sha
    _host(monkeypatch, recognize, {"dry": _reply(**line)})
    r = _post(client, {"action": "preview"})
    assert r.status_code == 502 and r.json()["code"] == "HOST_FAILED"
    assert recognize._preview is None


def test_a_failed_preview_disarms_the_one_before(tmp_path, monkeypatch):
    web, client = _on(tmp_path, monkeypatch)
    from photosweep import recognize
    _host(monkeypatch, recognize, {"dry": [_dry_ok(), _raw(*cases.ENGINE_BUSY)]})
    _post(client, {"action": "preview"})
    assert _post(client, {"action": "preview"}).status_code == 409
    r = _post(client, {"action": "sync", "map_sha256": SHA})
    assert r.status_code == 409 and r.json()["code"] == "PREVIEW_REQUIRED"


# ---- every exit status of the host, as the user sees it ------------------------

def _err(msg, verb="apply"):
    return cases.engine_error(msg, verb)


EXITS = [
    # (name, rc, stdout, stderr, http, code, text the message must carry)
    ("busy", *cases.ENGINE_BUSY, "", 409, "HOST_BUSY", "try again"),
    ("daily limit", 1, _err(cases.MSG_DAILY_LIMIT), "", 409, "DAILY_LIMIT", "the daily limit"),
    ("change cap", 1, _err(cases.MSG_CAP_CHANGES, "dry"), "", 409, "OVER_CAP", "over the cap of 1000"),
    ("cluster cap", 1, _err(cases.MSG_CAP_CLUSTERS, "dry"), "", 409, "OVER_CAP", "over the cap of 25"),
    ("no dry run", 1, _err(cases.MSG_NO_DRY), "", 409, "PREVIEW_STALE", "run dry first"),
    ("another map", 1, _err(cases.MSG_OTHER_MAP), "", 409, "PREVIEW_STALE", "previewed"),
    ("dry run too old", 1, _err(cases.MSG_DRY_OLD), "", 409, "PREVIEW_STALE", "older than"),
    ("empty map", 1, _err(cases.MSG_EMPTY), "", 409, "NOTHING_TO_SYNC", "nothing to apply"),
    ("bad map line", 1, _err(cases.MSG_BAD_LINE, "dry"), "", 409, "MAP_REFUSED", "line 2"),
    ("a name refused here", 1, _err(cases.MSG_MATCH_EXIT.format(rc=65), "dry"), "", 409, "MAP_REFUSED", "name"),
    ("matcher crashed", 1, _err(cases.MSG_MATCH_EXIT.format(rc=1), "dry"), "", 502, "HOST_FAILED", "exit 1"),
    ("denied", *cases.ENGINE_DENIED, "", 502, "HOST_FAILED", "verb takes no arguments"),
    ("unknown verb", *cases.ENGINE_UNKNOWN_VERB, "", 502, "HOST_FAILED", "unknown verb"),
    ("killed", 143, _err(cases.MSG_STOPPED, "dry"), "", 502, "HOST_FAILED", "stopped during"),
    ("ssh failed", 255, "", "ssh: connect to host h port 22: Connection refused", 502, "HOST_UNREACHABLE", "Connection refused"),
    ("any other exit", 7, "", "", 502, "HOST_FAILED", "exit 7"),
    ("exit 0, no status line", 0, "garbage", "", 502, "HOST_FAILED", "garbage"),
    ("exit 0, an error line", 0, _err("odd", "dry"), "", 502, "HOST_FAILED", "odd"),
    ("non-zero exit, an ok line", 1, cases.DRY_OK % SHA, "", 502, "HOST_FAILED", "exit 1"),
]


@pytest.mark.parametrize("name,rc,out,err,http,code,text", EXITS, ids=[e[0] for e in EXITS])
def test_every_exit_status_of_a_preview(tmp_path, monkeypatch, name, rc, out, err, http, code, text):
    web, client = _on(tmp_path, monkeypatch)
    from photosweep import recognize
    calls = _host(monkeypatch, recognize, {"dry": _raw(rc, out, err)})
    r = _post(client, {"action": "preview"})
    assert r.status_code == http and r.json()["code"] == code, r.json()
    assert text in r.json()["message"]
    assert r.json()["retryable"] is False          # nothing here retries on its own
    assert calls == ["dry"]                        # exactly one call: no retry loop
    assert recognize._preview is None


def test_a_preview_that_times_out(tmp_path, monkeypatch):
    web, client = _on(tmp_path, monkeypatch)
    from photosweep import recognize

    def slow(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))

    monkeypatch.setattr(recognize.subprocess, "run", slow)
    r = _post(client, {"action": "preview"})
    assert r.status_code == 504 and r.json()["code"] == "TIMED_OUT"


@pytest.mark.parametrize("name,rc,out,err,http,code,text", EXITS, ids=[e[0] for e in EXITS])
def test_every_exit_status_of_a_sync(tmp_path, monkeypatch, name, rc, out, err, http, code, text):
    web, client = _on(tmp_path, monkeypatch)
    from photosweep import recognize
    calls = _host(monkeypatch, recognize, {"dry": _dry_ok(), "apply": _raw(rc, out, err)})
    _post(client, {"action": "preview"})
    assert _post(client, {"action": "sync", "map_sha256": SHA}).status_code == 200
    _wait_idle(recognize)
    st = client.get("/api/people/recognize-sync", headers=WHO).json()
    assert st["code"] == code and text in st["error"], st
    assert calls[:2] == ["dry", "apply"] and calls.count("apply") == 1   # never retried
    assert "cleanup" not in calls                                        # no write after a failed one


def test_the_hosts_message_is_stripped_and_capped(tmp_path, monkeypatch):
    web, client = _on(tmp_path, monkeypatch)
    from photosweep import recognize
    nasty = "\u001b[31mred\r\nnext\u0000\u202edone " + "x" * 2000
    _host(monkeypatch, recognize, {"dry": _raw(1, json.dumps({"status": "error", "message": nasty}))})
    msg = _post(client, {"action": "preview"}).json()["message"]
    assert len(msg) <= recognize.MESSAGE_MAX
    assert all(c.isprintable() for c in msg), repr(msg[:60])
    assert "red" in msg and "next" in msg and "done" in msg
