"""Video copies (vidcopies.py): the frame prints, which videos are compared,
the groups and their best copy, and the routes, including that the Copies
delete can never take a group's best copy. The last tests run real ffmpeg
when it is installed: a clip re-encoded at another size is found, a
different clip of the same length is not."""
import importlib
import shutil
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

OP = "owner@example.com"
HOST = "testserver"
WRITE = {"Origin": f"http://{HOST}", "X-Photosweep": "1", "Content-Type": "application/json"}
HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
WHO = {"Tailscale-User-Login": OP}


@pytest.fixture
def env(tmp_path, monkeypatch):
    pics = tmp_path / "pics"
    pics.mkdir()
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("PICS_ROOT", str(pics))
    monkeypatch.setenv("OPERATORS", OP)
    monkeypatch.setenv("AUTH_MODE", "header")
    monkeypatch.setenv("NC_BASE", "https://cloud.example.com")
    monkeypatch.setenv("NC_USER", "alice")
    for name in [m for m in sys.modules if m.startswith("photosweep")]:
        del sys.modules[name]
    web = importlib.import_module("photosweep.web")
    from photosweep import db, vidcopies, videos
    videos._tools = True
    return {"web": web, "pics": pics, "db": db, "vc": vidcopies, "videos": videos,
            "conn": db.connect(web.config.DB_PATH), "client": TestClient(web.app)}


# a print: five frames, each (hash, mean, spread)
SCENE = [(0x0F0F0F0F0F0F0F0F + k * 0x1111, 120.0 + k, 40.0) for k in range(5)]
OTHER = [(0xF0F0F0F0F0F0F0F0 - k * 0x1111, 100.0 + k, 35.0) for k in range(5)]
BLANK = [(0, 8.0, 1.0)] * 5


def flip(frames, frame, bits):
    """A copy of `frames` with `bits` low bits of one frame's hash turned over."""
    out = list(frames)
    h, m, s = out[frame]
    out[frame] = (h ^ ((1 << bits) - 1), m, s)
    return out


def add(conn, vc, rel, duration=18.149, w=592, h=1296, size=7_000_000, prints=SCENE, **kw):
    cols = {"rel": rel, "size": size, "mtime": "2025-07-30T00:00:00+00:00", "status": "done",
            "duration": duration, "width": w, "height": h, "audio": 1, "poster": 1,
            "vprint": vc.encode(prints) if prints is not None else None, **kw}
    conn.execute(f"INSERT INTO videos ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", list(cols.values()))
    return conn.execute("SELECT id FROM videos WHERE rel=?", (rel,)).fetchone()[0]


# --------------------------------------------------------------- prints ----

def test_frame_print_hash_mean_and_spread(env):
    vc = env["vc"]
    rising = bytes(range(0, 72 * 3, 3))  # every pixel brighter than its left neighbour
    h, mean, spread = vc.frame_print(rising)
    assert h == 0 and mean == pytest.approx(106.5) and spread > 50
    falling = bytes(reversed(rising))
    assert vc.frame_print(falling)[0] == (1 << 64) - 1
    with pytest.raises(ValueError):
        vc.frame_print(b"\x00" * 71)


def test_encode_decode_round_trip_and_damage(env):
    vc = env["vc"]
    assert vc.decode(vc.encode(SCENE)) == [(h, round(m, 1), round(s, 1)) for h, m, s in SCENE]
    for bad in (None, "", "zz:1:1", "0:1:1", vc.encode(SCENE[:4])):
        assert vc.decode(bad) is None


def test_same_needs_every_frame_to_agree(env):
    vc = env["vc"]
    assert vc.same(SCENE, SCENE)
    assert vc.same(SCENE, flip(SCENE, 2, vc.FRAME_BITS))          # re-encoding noise
    assert not vc.same(SCENE, flip(SCENE, 2, vc.FRAME_BITS + 1))  # one frame differs
    assert not vc.same(SCENE, OTHER)
    darker = [(h, m - vc.LUMA_TOL - 1, s) for h, m, s in SCENE]
    assert not vc.same(SCENE, darker)


def test_blank_frames_are_not_evidence(env):
    vc = env["vc"]
    assert not vc.same(BLANK, BLANK)  # two pocket recordings are not copies
    two_blank = BLANK[:3] + SCENE[3:]
    assert not vc.same(two_blank, two_blank)  # two frames with detail are not enough
    assert vc.same(BLANK[:2] + SCENE[2:], BLANK[:2] + SCENE[2:])  # three are
    assert not vc.same(SCENE, BLANK[:1] + SCENE[1:])  # blank against detail disagrees


# ----------------------------------------------------------- candidates ----

def test_candidates_need_the_same_length_and_shape(env):
    conn, vc = env["conn"], env["vc"]
    a = add(conn, vc, "a.mp4", 18.149, 392, 848, prints=None)
    b = add(conn, vc, "b.mp4", 18.149, 592, 1296, prints=None)         # the same clip, larger
    add(conn, vc, "c.mp4", 18.149, 1296, 592, prints=None)             # landscape: not a partner
    add(conn, vc, "d.mp4", 18.9, 592, 1296, prints=None)               # 0.75 s longer
    e = add(conn, vc, "e.mp4", 100.0, 720, 1280, prints=None)
    f = add(conn, vc, "f.mp4", 100.9, 720, 1280, prints=None)          # within 1% of 100.9
    add(conn, vc, "g.mp4", 18.149, 592, 1296, prints=None, live_of="g.heic")  # a Live Photo
    add(conn, vc, "h.mp4", 0.5, 592, 1296, prints=None)
    add(conn, vc, "i.mp4", 0.5, 592, 1296, prints=None)                # too short to compare
    assert vc.candidates(vc._eligible(conn)) == {a, b, e, f}


def test_print_batch_prints_candidates_once_and_marks_failures(env, monkeypatch):
    conn, vc, pics, videos = env["conn"], env["vc"], env["pics"], env["videos"]
    for rel in ("a.mp4", "b.mp4", "lone.mp4"):
        (pics / rel).write_bytes(b"x")
    a = add(conn, vc, "a.mp4", prints=None, poster=0)
    b = add(conn, vc, "b.mp4", prints=None)
    lone = add(conn, vc, "lone.mp4", 50.0, prints=None)
    calls = []

    def fake(full, duration):
        calls.append(full)
        if full.endswith("b.mp4"):
            raise ValueError("no frame")
        return SCENE
    monkeypatch.setattr(vc, "fingerprint", fake)
    monkeypatch.setattr(videos, "make_poster", lambda full, d, out: None)
    assert vc.print_batch(conn) == 2
    row = {r["id"]: r for r in conn.execute("SELECT id, vprint, poster FROM videos")}
    assert vc.decode(row[a]["vprint"]) and row[a]["poster"] == 1
    assert row[b]["vprint"] == vc.UNPRINTABLE
    assert row[lone]["vprint"] is None  # nothing of its length: never printed
    assert vc.print_batch(conn) == 0 and len(calls) == 2


# --------------------------------------------------------------- groups ----

def test_groups_best_copy_is_the_most_pixels_and_kept_is_never_an_extra(env):
    conn, vc = env["conn"], env["vc"]
    small = add(conn, vc, "VID-20250730-WA0002.mp4", w=392, h=848, size=4_096_763)
    big = add(conn, vc, "VID-20250730-WA0003.mp4", w=592, h=1296, size=7_580_132)
    kept = add(conn, vc, "VID-20250730-WA0009.mp4", w=392, h=848, size=4_000_000, kept=1)
    add(conn, vc, "other.mp4", prints=OTHER)  # same length and shape, a different clip
    gs = vc.groups(conn)
    assert len(gs) == 1
    g = gs[0]
    # kept sorts first, as in Duplicates: the one the owner kept stays
    assert g["best"]["id"] == kept
    assert sorted(x["id"] for x in g["extras"]) == sorted([small, big]) and g["kept"] == []
    conn.execute("UPDATE videos SET kept=0 WHERE id=?", (kept,))
    g = vc.groups(conn)[0]
    assert g["best"]["id"] == big and {x["id"] for x in g["extras"]} == {small, kept}
    assert vc.extras(vc.groups(conn)) and big not in vc.extras(vc.groups(conn))


def test_a_group_with_only_kept_members_offers_nothing(env):
    conn, vc = env["conn"], env["vc"]
    add(conn, vc, "a.mp4", kept=1)
    add(conn, vc, "b.mp4", w=392, h=848, kept=1)
    assert vc.groups(conn) == []


def xor(frames, frame, mask):
    out = list(frames)
    h, m, s = out[frame]
    out[frame] = (h ^ mask, m, s)
    return out


def test_a_chain_of_near_misses_does_not_join_the_best_copy(env):
    conn, vc = env["conn"], env["vc"]
    near = xor(SCENE, 1, 0x00FF)    # 8 bits from SCENE
    far = xor(near, 1, 0xFF00)      # 8 bits from near, 16 from SCENE
    assert vc.same(SCENE, near) and vc.same(near, far) and not vc.same(SCENE, far)
    best = add(conn, vc, "best.mp4", w=1080, h=2364)
    mid = add(conn, vc, "near.mp4", prints=near)
    chained = add(conn, vc, "far.mp4", w=392, h=848, prints=far)
    g = vc.groups(conn)
    assert len(g) == 1 and g[0]["best"]["id"] == best
    assert [x["id"] for x in g[0]["extras"]] == [mid] and chained not in vc.extras(g)


def test_gone_deleted_and_unprintable_are_left_out(env):
    conn, vc = env["conn"], env["vc"]
    add(conn, vc, "a.mp4")
    add(conn, vc, "b.mp4", status="deleted")
    add(conn, vc, "c.mp4", w=392, h=848, prints=None, vprint="")
    assert vc.groups(conn) == []


def test_summary_counts_extras_bytes_and_what_is_left_to_print(env):
    conn, vc = env["conn"], env["vc"]
    add(conn, vc, "a.mp4", size=10)
    add(conn, vc, "b.mp4", w=392, h=848, size=4)
    add(conn, vc, "c.mp4", 40.0, prints=None)
    add(conn, vc, "d.mp4", 40.0, prints=None)
    assert vc.summary(conn) == {"groups": 1, "extras": 1, "bytes": 4, "printing": 2}


# --------------------------------------------------------------- routes ----

def test_copies_routes_need_an_operator(env):
    c = env["client"]
    for path in ("/api/videos/copies", "/api/videos/copies/extras"):
        assert c.get(path).status_code == 401


def test_copies_list_and_extras(env):
    conn, vc, c = env["conn"], env["vc"], env["client"]
    small = add(conn, vc, "s.mp4", w=392, h=848, size=4)
    big = add(conn, vc, "b.mp4", size=10)
    r = c.get("/api/videos/copies", headers=WHO).json()
    assert r["total"] == 1 and r["extras"] == 1 and r["bytes"] == 4
    g = r["groups"][0]
    assert g["best"]["id"] == big and [x["id"] for x in g["extras"]] == [small]
    assert "vprint" not in g["best"] and g["best"]["live_of"] is None
    assert c.get("/api/videos/copies/extras", headers=WHO).json() == {"ids": [small], "count": 1}
    assert c.get("/api/videos", headers=WHO).json()["total"] == 0  # 18 s: not a short clip


def test_copies_delete_never_takes_a_best_copy(env, monkeypatch):
    conn, vc, c, web = env["conn"], env["vc"], env["client"], env["web"]
    from photosweep import nextcloud
    small = add(conn, vc, "s.mp4", w=392, h=848, size=4)
    big = add(conn, vc, "b.mp4", size=10)
    with open(web.config.NC_SECRET_FILE, "w") as f:
        f.write("app-password-for-tests-only\n")
    asked = []
    monkeypatch.setattr(nextcloud, "delete", lambda _c, _b, _u, _p, rel: asked.append(rel) or "deleted")
    r = c.post("/api/videos/delete", headers={**WHO, **WRITE}, json={"ids": [small, big], "kind": "copies"}).json()
    assert r["deleted"] == 1 and r["skippedIds"] == [big] and asked == ["s.mp4"]
    assert conn.execute("SELECT status FROM videos WHERE id=?", (big,)).fetchone()[0] == "done"
    # with its extra gone the group is finished; the best copy is no extra of anything
    r = c.post("/api/videos/delete", headers={**WHO, **WRITE}, json={"ids": [big], "kind": "copies"}).json()
    assert r["deleted"] == 0 and r["skippedIds"] == [big] and asked == ["s.mp4"]
    actions = [a for (a,) in conn.execute("SELECT action FROM audit ORDER BY id")]
    assert actions.count("video-delete-copies") == 2
    assert env["db"].verify_audit(conn) == (True, None)
    bad = c.post("/api/videos/delete", headers={**WHO, **WRITE}, json={"ids": [big], "kind": "everything"})
    assert bad.status_code == 400


def test_summary_carries_copies(env):
    conn, vc, c = env["conn"], env["vc"], env["client"]
    add(conn, vc, "a.mp4")
    add(conn, vc, "b.mp4", w=392, h=848)
    assert c.get("/api/summary", headers=WHO).json()["videos"]["copies"]["extras"] == 1


# --------------------------------------------------------- real ffmpeg ----

def _clip(path, source, size, seconds=6, extra=()):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", f"{source}=size={size}:rate=25:duration={seconds}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", *extra, "-y", str(path)], check=True, capture_output=True)


@pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg not installed")
def test_real_ffmpeg_finds_a_reencoded_copy_and_not_a_different_clip(env):
    pics, vc, videos, conn = env["pics"], env["vc"], env["videos"], env["conn"]
    _clip(pics / "orig.mp4", "testsrc2", "640x360")
    # the forward: smaller, re-encoded at a low quality, a different frame rate
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(pics / "orig.mp4"), "-vf", "scale=320:180",
                    "-r", "15", "-c:v", "libx264", "-crf", "35", "-y", str(pics / "forward.mp4")],
                   check=True, capture_output=True)
    _clip(pics / "other.mp4", "testsrc", "640x360")  # another pattern, same length and shape
    videos._tools = None
    assert videos.available()
    videos.walk(conn)
    videos.probe_batch(conn)
    while vc.print_batch(conn):
        pass
    gs = vc.groups(conn)
    assert len(gs) == 1
    rel = {r["id"]: r["rel"] for r in conn.execute("SELECT id, rel FROM videos")}
    assert rel[gs[0]["best"]["id"]] == "orig.mp4"
    assert [rel[x["id"]] for x in gs[0]["extras"]] == ["forward.mp4"]
    assert conn.execute("SELECT count(*) FROM videos WHERE poster=1").fetchone()[0] == 3
