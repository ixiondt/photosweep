"""The "Sync names to Nextcloud" button.

Pushes the people named in photosweep into Nextcloud Recognize (its People /
faces) by invoking a forced command on a trusted host over SSH. The host runs
only `dry|apply|cleanup|status` (no shell, no arguments); it does the matching
and the database write, so this guest needs no database reach of its own. Off
unless RECOGNIZE_SYNC=yes and the key is present; every route then 404s.

Never touches a photo. One sync at a time: a lock claimed before the work is
handed to a background thread (preview is quick and runs in the request).

A sync is always preview first, then the user's confirmation. The preview is the
host's `dry`, which records the hash of the map it checked; its counts and caps
are shown, and only a sync naming that hash may start, once, within
PREVIEW_MAX_AGE. The host's `apply` re-matches and refuses unless its map has
the same hash, so what is written is what was previewed. Each verb is called
once: a busy host, a limit or any failure is shown to the user, never retried.
"""
import json
import os
import re
import subprocess
import threading
import time
import unicodedata

from fastapi import APIRouter, Request

from . import config, gate

router = APIRouter()

PREVIEW_TIMEOUT = 180   # dry: extract + match
SYNC_TIMEOUT = 600      # apply + cleanup, with the pg_dump backup
# The host refuses an apply more than an hour after its dry run, measured when
# the apply reaches its gate, after it has re-extracted and re-matched. Refusing
# here at 50 minutes leaves that re-match its time.
PREVIEW_MAX_AGE = 3000
MESSAGE_MAX = 300       # the most of a host message shown to the user

# The host engine's exit statuses (recognize-sync-run and its forced-command
# wrapper): 0 done; 75 busy, another run holds the lock, nothing was touched;
# 1 refused or failed, with a JSON line saying why (fail(), or the wrapper's
# DENIED); 2 unknown verb; 129/130/143 stopped by a signal; any other non-zero
# is a step that died, reported as "stopped during". ssh itself exits 255 when
# it cannot connect. The engine gives no code for its refusals, so the ones the
# user can act on are told apart by the engine's own wording.
EXIT_BUSY = 75
EXIT_SSH = 255
_REFUSALS = [  # (engine wording, code, what the user is told first)
    (re.compile(r"the daily limit"), "DAILY_LIMIT",
     "The host's daily limit on syncs is reached; it resets at midnight on the host."),
    (re.compile(r"over the cap of"), "OVER_CAP",
     "This sync would change more than the host allows in one go; the host's operator can raise it for one sync."),
    (re.compile(r"run dry (first|again)"), "PREVIEW_STALE",
     "The host no longer holds this preview (or the names changed since); preview again."),
    (re.compile(r"nothing to apply"), "NOTHING_TO_SYNC", "There is nothing to sync."),
    (re.compile(r"apply map refused|match failed on \S+ \(exit 65\)"), "MAP_REFUSED",
     "A name would be refused by the sync (only A-Z a-z 0-9, space, . _ -, 1-80 characters). "
     "Rename the person, or map the name to such a title in the host's family map."),
]
_HEX64 = re.compile(r"[0-9a-f]{64}")

_lock = threading.Lock()
_state = {"running": False, "action": None, "started": 0.0, "result": None, "error": None, "code": None}
# The last clean preview: the map's hash the host recorded, when, and its row
# count. Only a sync naming this hash may start, and it consumes it. Guarded by
# _lock, which a preview holds while it runs and a sync holds until it ends.
_preview = None


def _enabled():
    return bool(config.RECOGNIZE_SYNC and config.RECOGNIZE_HOST
                and os.path.exists(config.RECOGNIZE_KEY))


def _clean(text):
    """A host message fit to show: control and format characters gone, runs of
    space collapsed, at most MESSAGE_MAX characters."""
    text = "".join(" " if unicodedata.category(c)[0] == "C" else c for c in str(text or ""))
    return " ".join(text.split())[:MESSAGE_MAX]


def _status_line(stdout):
    """The last JSON object the host printed, or None."""
    for line in reversed((stdout or "").strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                d = json.loads(line)
            except ValueError:
                return None
            return d if isinstance(d, dict) else None
    return None


def classify(verb, rc, stdout, stderr):
    """(ok, data) for one answer from the host. ok: data is the host's status
    line. Not ok: data is {http, code, message}, the message the host's own
    words, cleaned, after a line saying what it means. Never retried here."""
    line = _status_line(stdout)
    if rc == 0 and line is not None and (line.get("status") == "ok" or verb == "status"):
        return True, line
    said = _clean((line or {}).get("message") or stderr or stdout or "no output")
    if rc == EXIT_BUSY:
        return False, {"http": 409, "code": "HOST_BUSY",
                       "message": _clean(f"The host is busy with another sync; try again when it has finished. ({said})")}
    if rc == EXIT_SSH and line is None:
        return False, {"http": 502, "code": "HOST_UNREACHABLE",
                       "message": _clean(f"Could not reach the host (ssh exit {rc}): {said}")}
    if rc == 1 and line is not None:
        for pattern, code, lead in _REFUSALS:
            if pattern.search(said):
                return False, {"http": 409, "code": code, "message": _clean(f"{lead} Host: {said}")}
    return False, {"http": 502, "code": "HOST_FAILED",
                   "message": _clean(f"The host's {verb} failed (exit {rc}): {said}")}


def _run(verb, timeout):
    """Invoke one forced-command verb once; (ok, data) as classify() gives."""
    cmd = ["ssh", "-i", config.RECOGNIZE_KEY,
           "-o", "BatchMode=yes",
           "-o", "StrictHostKeyChecking=accept-new",
           "-o", f"UserKnownHostsFile={config.RECOGNIZE_KNOWN_HOSTS}",
           "-o", "ConnectTimeout=15",
           config.RECOGNIZE_HOST, verb]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, {"http": 504, "code": "TIMED_OUT",
                       "message": f"The host's {verb} did not answer within {timeout} seconds."}
    return classify(verb, p.returncode, p.stdout, p.stderr)


def _worker():
    """Apply then tidy; both are host-side writes, each tried once. Releases the lock."""
    try:
        ok, res = _run("apply", SYNC_TIMEOUT)
        if ok:
            tok, tidy = _run("cleanup", SYNC_TIMEOUT)
            res = {**res, "cleaned": tidy.get("deleted", 0)} if tok else {**res, "cleanup_error": tidy["message"]}
            _state.update(result=res, error=None, code=None)
        else:
            _state.update(result=None, error=res["message"], code=res["code"])
    except Exception as e:  # never leave the lock held on an unexpected error
        _state.update(error=_clean(f"The sync stopped: {type(e).__name__}"), code="SYNC_FAILED")
    finally:
        _state["running"] = False
        _lock.release()


@router.get("/api/people/recognize-sync")
def sync_status(request: Request):
    gate.operator(request)
    if not _enabled():
        return {"enabled": False}
    out = {"enabled": True, "running": _state["running"],
           "result": _state["result"], "error": _state["error"], "code": _state["code"]}
    if not _state["running"]:
        ok, host = _run("status", 30)   # the last run the host remembers
        out["host"] = host if ok else {"status": "error", "code": host["code"], "message": host["message"]}
    return out


def _preview_run():
    """The dry run. A clean one with a well-formed hash becomes the preview a
    sync may confirm; anything else clears it. Caller holds _lock."""
    global _preview
    _preview = None
    ok, d = _run("dry", PREVIEW_TIMEOUT)
    if not ok:
        return gate.api_error(d["http"], d["code"], d["message"])
    sha, matched = d.get("map_sha256"), d.get("matched")
    if not (isinstance(sha, str) and _HEX64.fullmatch(sha)) or not isinstance(matched, int):
        return gate.api_error(502, "HOST_FAILED",
                              "The host's preview carried no map hash; its sync engine needs updating.")
    _preview = {"sha": sha, "at": time.time(), "matched": matched}
    return d


def _claim_preview(sha):
    """Check the sync names the live preview, and consume it. Caller holds _lock.
    Returns an error response, or None to go ahead."""
    global _preview
    pv = _preview
    if pv is None:
        return gate.api_error(409, "PREVIEW_REQUIRED", "Preview the sync first, then confirm it.")
    if not (isinstance(sha, str) and sha == pv["sha"]):
        return gate.api_error(409, "PREVIEW_MISMATCH",
                              "This is not the preview the host made last; preview again.")
    if time.time() - pv["at"] > PREVIEW_MAX_AGE:
        _preview = None
        return gate.api_error(409, "PREVIEW_EXPIRED", "The preview is too old; preview again.")
    if pv["matched"] <= 0:
        _preview = None
        return gate.api_error(409, "NOTHING_TO_SYNC", "The preview found nothing to sync.")
    _preview = None   # one preview serves one sync, whatever the sync's outcome
    return None


@router.post("/api/people/recognize-sync")
async def sync_start(request: Request):
    who, body = await gate.mutation(request)
    if not _enabled():
        return gate.api_error(404, "RECOGNIZE_SYNC_OFF", "name syncing is not enabled")
    action = body.get("action")
    if action not in ("preview", "sync"):
        return gate.api_error(400, "BAD_ACTION", "action must be 'preview' or 'sync'")
    if not _lock.acquire(blocking=False):
        return gate.api_error(409, "SYNC_RUNNING", "a sync is already running")
    if action == "preview":
        try:
            return _preview_run()
        finally:
            _lock.release()
    # sync: only the confirmed preview, then the held lock goes to the worker.
    refused = _claim_preview(body.get("map_sha256"))
    if refused is not None:
        _lock.release()
        return refused
    _state.update(running=True, action="sync", started=time.time(), result=None, error=None, code=None)
    threading.Thread(target=_worker, name="recognize-sync", daemon=True).start()
    return {"status": "started"}
