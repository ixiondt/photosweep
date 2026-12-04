"""The "Sync names to Nextcloud" button.

Pushes the people named in photosweep into Nextcloud Recognize (its People /
faces) by invoking a forced command on a trusted host over SSH. The host runs
only `dry|apply|cleanup|status` (no shell, no arguments); it does the matching
and the database write, so this guest needs no database reach of its own. Off
unless RECOGNIZE_SYNC=yes and the key is present; every route then 404s.

Never touches a photo. One sync at a time: a lock claimed before the work is
handed to a background thread (preview is quick and runs in the request).
"""
import json
import os
import subprocess
import threading
import time

from fastapi import APIRouter, Request

from . import config, gate

router = APIRouter()

PREVIEW_TIMEOUT = 180   # dry: extract + match
SYNC_TIMEOUT = 600      # apply + cleanup, with the pg_dump backup

_lock = threading.Lock()
_state = {"running": False, "action": None, "started": 0.0, "result": None, "error": None}


def _enabled():
    return bool(config.RECOGNIZE_SYNC and config.RECOGNIZE_HOST
                and os.path.exists(config.RECOGNIZE_KEY))


def _run(verb, timeout):
    """Invoke one forced-command verb; return the last JSON line it printed."""
    cmd = ["ssh", "-i", config.RECOGNIZE_KEY,
           "-o", "BatchMode=yes",
           "-o", "StrictHostKeyChecking=accept-new",
           "-o", f"UserKnownHostsFile={config.RECOGNIZE_KNOWN_HOSTS}",
           "-o", "ConnectTimeout=15",
           config.RECOGNIZE_HOST, verb]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"status": "error", "message": f"{verb} timed out"}
    out = (p.stdout or "").strip()
    for line in reversed(out.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                break
    return {"status": "error", "message": (p.stderr or out or "no output")[:200].strip()}


def _worker():
    """Apply then tidy; both are host-side writes. Releases the lock at the end."""
    try:
        res = _run("apply", SYNC_TIMEOUT)
        if res.get("status") == "ok":
            tidy = _run("cleanup", SYNC_TIMEOUT)
            if tidy.get("status") == "ok":
                res = {**res, "cleaned": tidy.get("deleted", 0)}
            else:
                res = {**res, "cleanup_error": tidy.get("message", "cleanup failed")}
        _state["result"], _state["error"] = res, (None if res.get("status") == "ok" else res.get("message"))
    except Exception as e:  # never leave the lock held on an unexpected error
        _state["error"] = str(e)
    finally:
        _state["running"] = False
        _lock.release()


@router.get("/api/people/recognize-sync")
def sync_status(request: Request):
    gate.operator(request)
    if not _enabled():
        return {"enabled": False}
    out = {"enabled": True, "running": _state["running"],
           "result": _state["result"], "error": _state["error"]}
    if not _state["running"]:
        out["host"] = _run("status", 30)   # the last run the host remembers
    return out


@router.post("/api/people/recognize-sync")
async def sync_start(request: Request):
    who, body = await gate.mutation(request)
    if not _enabled():
        return gate.api_error(404, "RECOGNIZE_SYNC_OFF", "name syncing is not enabled")
    action = body.get("action")
    if action not in ("preview", "sync"):
        return gate.api_error(400, "BAD_ACTION", "action must be 'preview' or 'sync'")
    if not _lock.acquire(blocking=False):
        return gate.api_error(409, "SYNC_RUNNING", "a sync is already running", retryable=True)
    if action == "preview":
        try:
            return _run("dry", PREVIEW_TIMEOUT)
        finally:
            _lock.release()
    # sync: hand the held lock to the background worker, which releases it.
    _state.update(running=True, action="sync", started=time.time(), result=None, error=None)
    threading.Thread(target=_worker, name="recognize-sync", daemon=True).start()
    return {"status": "started"}
