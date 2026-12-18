"""A delete batch killed part-way (a restart, an OOM kill, a reboot) must not
hide the photos it claimed. On the next start each row it left `deleting` is
settled: recorded deleted when its file has evidently left the library (the
trash took it before the outcome was written), otherwise put back exactly
where it was so it shows again. Module reset per test so config picks up each
test's environment."""
import contextlib
import importlib
import os
import subprocess
import sys
import threading

import pytest
from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OP = "owner@example.com"
T = "2020-01-01T00:00:00+00:00"

# Runs one real delete batch in a child process and kills it, with os._exit,
# just after the fake Nextcloud took `kill_at` and before the outcome is
# written: the same state a restart mid-batch leaves.
CHILD = r"""
import contextlib, os, sys
from photosweep import nextcloud, writes
kill_at, table, ids = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
pics = os.environ["PICS_ROOT"]

def fake_delete(_c, _b, _u, _p, rel):
    os.remove(os.path.join(pics, rel))   # Nextcloud moved it to its trash
    if rel == kill_at:
        os._exit(9)                       # killed before the outcome is written
    return "deleted"

nextcloud.client = lambda *_a: contextlib.nullcontext(None)
nextcloud.delete = fake_delete
writes._delete_batch("owner@example.com", ids, "pw", table)
"""


def _fresh():
    for name in [m for m in sys.modules if m.startswith("photosweep")]:
        del sys.modules[name]
    return importlib.import_module("photosweep.web")


@pytest.fixture
def env(tmp_path, monkeypatch):
    pics = tmp_path / "pics"
    (pics / "2020").mkdir(parents=True)
    for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg"):
        (pics / "2020" / name).write_bytes(b"\xff\xd8\xff\xd9")  # a tiny synthetic file, never decoded
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("PICS_ROOT", str(pics))
    monkeypatch.setenv("OPERATORS", OP)
    monkeypatch.setenv("AUTH_MODE", "header")
    monkeypatch.setenv("NC_BASE", "https://cloud.example.com")
    monkeypatch.setenv("NC_USER", "alice")
    web = _fresh()
    from photosweep import db
    return {"web": web, "db": db, "pics": pics, "conn": db.connect(web.config.DB_PATH)}


def _seed(c, table):
    """a and b labelled, c in Errors, d waiting for a label."""
    if table == "files":
        c.executemany("INSERT INTO files (rel, size, mtime, status, category) VALUES (?,?,?,?,?)",
                      [("2020/a.jpg", 4, T, "done", "photo"), ("2020/b.jpg", 4, T, "done", "photo"),
                       ("2020/c.jpg", 4, T, "error", None), ("2020/d.jpg", 4, T, "pending", None)])
    else:
        c.executemany("INSERT INTO videos (rel, size, mtime, status, duration) VALUES (?,?,?,?,?)",
                      [("2020/a.jpg", 4, T, "done", 3.0), ("2020/b.jpg", 4, T, "done", 3.0),
                       ("2020/c.jpg", 4, T, "error", None), ("2020/d.jpg", 4, T, "pending", None)])
    return {r["rel"][5:6]: r["id"] for r in c.execute(f"SELECT id, rel FROM {table}")}


def _status(c, table):
    return {r["rel"][5:6]: r["status"] for r in c.execute(f"SELECT rel, status FROM {table}")}


@pytest.mark.parametrize("table", ["files", "videos"])
def test_a_restart_mid_delete_brings_every_claimed_row_back(env, table):
    c = env["conn"]
    ids = _seed(c, table)
    child = subprocess.run(
        [sys.executable, "-c", CHILD, "2020/b.jpg", table, ",".join(str(ids[k]) for k in "abcd")],
        env={**os.environ, "PYTHONPATH": ROOT}, capture_output=True, text=True, timeout=60)
    assert child.returncode == 9, child.stderr
    # what the kill left: a recorded, b taken by the trash but unrecorded, c and d never reached
    assert _status(c, table) == {"a": "deleted", "b": "deleting", "c": "deleting", "d": "deleting"}

    web = _fresh()                       # the restart
    with TestClient(web.app):            # start-up runs
        pass
    assert _status(c, table) == {
        "a": "deleted",                  # the batch recorded it before the kill
        "b": "deleted",                  # its file left the library: the delete reached the trash
        "c": "error",                    # back to Errors, exactly where it was
        "d": "pending",                  # back in the queue, its file untouched
    }
    assert (env["pics"] / "2020" / "c.jpg").exists() and (env["pics"] / "2020" / "d.jpg").exists()
    from photosweep import db
    assert db.verify_audit(c) == (True, None)
    action = "delete" if table == "files" else "video-delete"
    recorded = [r["detail"] for r in c.execute("SELECT detail FROM audit WHERE action=? ORDER BY id", (action,))]
    assert len(recorded) == 2 and '"recovered":true' in recorded[1] and "b.jpg" in recorded[1]
    # a second start finds nothing left to settle and writes nothing
    n = c.execute("SELECT count(*) FROM audit").fetchone()[0]
    with TestClient(_fresh().app):
        pass
    assert c.execute("SELECT count(*) FROM audit").fetchone()[0] == n


def test_with_the_library_unmounted_nothing_is_called_deleted(env, tmp_path, monkeypatch):
    """A missing mount makes every file look gone; that is no evidence of a
    delete, so every claimed row goes back and the walk decides later."""
    c = env["conn"]
    ids = _seed(c, "files")
    c.execute("UPDATE files SET status='deleting', delete_prev=status, delete_owner='a-dead-process'")
    monkeypatch.setenv("PICS_ROOT", str(tmp_path / "not-mounted"))
    with TestClient(_fresh().app):
        pass
    assert _status(c, "files") == {"a": "done", "b": "done", "c": "error", "d": "pending"}
    assert ids  # seeded


def test_a_claim_from_before_the_upgrade_goes_back_to_its_nearest_live_state(env):
    """Rows claimed by a version that did not note where they came from."""
    c = env["conn"]
    _seed(c, "files")
    c.execute("UPDATE files SET status='deleting'")
    with TestClient(_fresh().app):
        pass
    assert _status(c, "files") == {"a": "done", "b": "done", "c": "pending", "d": "pending"}


def test_recovery_never_touches_a_delete_this_process_is_still_making(env, monkeypatch):
    from photosweep import config, db, nextcloud, writes
    c = env["conn"]
    ids = _seed(c, "files")
    seen = {}

    def fake_delete(_c, _b, _u, _p, rel):
        if not seen:   # mid-batch, a recovery pass runs in the same process
            seen["settled"] = writes.recover_deletes(db.connect(config.DB_PATH))
            seen["status"] = _status(c, "files")
        return "deleted"
    monkeypatch.setattr(nextcloud, "client", lambda *_a: contextlib.nullcontext(None))
    monkeypatch.setattr(nextcloud, "delete", fake_delete)
    res = writes._delete_batch(OP, [ids[k] for k in "abcd"], "pw")
    assert seen["settled"] == {"restored": 0, "deleted": 0}
    assert seen["status"] == {"a": "deleting", "b": "deleting", "c": "deleting", "d": "deleting"}
    assert res["deleted"] == 4 and set(_status(c, "files").values()) == {"deleted"}


def test_two_processes_starting_together_settle_each_row_once(env):
    from photosweep import config, db, writes
    c = env["conn"]
    _seed(c, "files")
    os.remove(env["pics"] / "2020" / "a.jpg")
    c.execute("UPDATE files SET status='deleting', delete_prev=status, delete_owner='a-dead-process'")
    gate = threading.Barrier(2)
    out = []

    def start():
        mine = db.connect(config.DB_PATH)
        gate.wait()
        out.append(writes.recover_deletes(mine))
    threads = [threading.Thread(target=start) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(o["restored"] for o in out) == [0, 3] and sorted(o["deleted"] for o in out) == [0, 1]
    assert _status(c, "files") == {"a": "deleted", "b": "done", "c": "error", "d": "pending"}
    assert c.execute("SELECT count(*) FROM audit WHERE action='delete-recovered'").fetchone()[0] == 1
    assert c.execute("SELECT count(*) FROM audit WHERE action='delete'").fetchone()[0] == 1
    assert db.verify_audit(c) == (True, None)
