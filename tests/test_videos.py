"""Videos: the walk, the ffprobe reading, stills, playable copies, and the
Videos tab's routes. Module reset per test so config picks up each test's
environment. The last tests run real ffmpeg when it is installed."""
import importlib
import json
import os
import shutil
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

OP = "owner@example.com"
HOST = "testserver"
WRITE = {"Origin": f"http://{HOST}", "X-Photosweep": "1", "Content-Type": "application/json"}
HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def who():
    return {"Tailscale-User-Login": OP}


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
    from photosweep import db, videos
    videos._tools = True  # the walk and routes do not need the real tools; the ffmpeg tests do
    return {"web": web, "pics": pics, "db": db, "videos": videos,
            "conn": db.connect(web.config.DB_PATH), "client": TestClient(web.app)}


def put(pics, rel, data=b"x"):
    p = pics / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def add(conn, rel, duration, **kw):
    cols = {"rel": rel, "size": 10, "mtime": "2024-01-01T00:00:00+00:00", "status": "done",
            "duration": duration, "poster": 1, **kw}
    names = ",".join(cols)
    conn.execute(f"INSERT INTO videos ({names}) VALUES ({','.join('?' * len(cols))})", list(cols.values()))
    return conn.execute("SELECT id FROM videos WHERE rel=?", (rel,)).fetchone()[0]


# ---------------------------------------------------------------- probe ----

def test_parse_probe_reads_length_rotation_sound_and_year(env):
    data = {"format": {"duration": "2.5016", "tags": {"com.apple.quicktime.creationdate": "2023-06-01T10:00:00+0100"}},
            "streams": [{"codec_type": "video", "codec_name": "hevc", "pix_fmt": "yuv420p10le", "width": 1920,
                         "height": 1080, "side_data_list": [{"rotation": -90}]},
                        {"codec_type": "audio", "codec_name": "aac"}]}
    got = env["videos"].parse_probe(data)
    assert got == {"duration": 2.502, "width": 1080, "height": 1920, "vcodec": "hevc", "pix_fmt": "yuv420p10le",
                   "audio": 1, "created_year": 2023}


def test_parse_probe_falls_back_to_stream_length_and_skips_cover_art(env):
    data = {"format": {"duration": "N/A"},
            "streams": [{"codec_type": "video", "codec_name": "mjpeg", "disposition": {"attached_pic": 1}},
                        {"codec_type": "video", "codec_name": "h264", "width": 640, "height": 480,
                         "duration": "1.2", "tags": {"rotate": "180"}}]}
    got = env["videos"].parse_probe(data)
    assert got["duration"] == 1.2 and got["vcodec"] == "h264" and (got["width"], got["height"]) == (640, 480)
    assert got["audio"] == 0 and got["created_year"] is None


@pytest.mark.parametrize("data", [
    {"format": {"duration": "3"}, "streams": [{"codec_type": "audio"}]},          # sound only
    {"format": {"duration": "nan"}, "streams": [{"codec_type": "video"}]},        # no usable length
    {"format": {}, "streams": [{"codec_type": "video", "duration": "-1"}]},
    {},
])
def test_parse_probe_refuses_what_is_not_a_video(env, data):
    with pytest.raises(ValueError):
        env["videos"].parse_probe(data)


# ----------------------------------------------------------------- walk ----

def test_walk_finds_videos_pairs_live_photos_and_skips_dot_folders(env):
    pics, videos, conn = env["pics"], env["videos"], env["conn"]
    put(pics, "2023/IMG_0001.HEIC")
    put(pics, "2023/IMG_0001.MOV")
    put(pics, "2023/clip.mp4")
    put(pics, "2023/photo.jpg")
    put(pics, ".hidden/x.mp4")
    assert videos.walk(conn) == (2, 2, 0)
    rows = {r["rel"]: r["live_of"] for r in conn.execute("SELECT rel, live_of FROM videos")}
    assert rows == {"2023/IMG_0001.MOV": "2023/IMG_0001.HEIC", "2023/clip.mp4": None}
    assert conn.execute("SELECT count(*) FROM files").fetchone()[0] == 0  # never a photo row


def test_walk_marks_gone_and_brings_back_the_same_file(env):
    pics, videos, conn = env["pics"], env["videos"], env["conn"]
    p = put(pics, "a/clip.mp4")
    put(pics, "a/keep.jpg")
    videos.walk(conn)
    vid = conn.execute("SELECT id FROM videos").fetchone()[0]
    conn.execute("UPDATE videos SET status='done', duration=2 WHERE id=?", (vid,))
    st = p.stat()
    p.rename(pics / "a" / "moved.tmp")
    assert videos.walk(conn)[2] == 1
    assert conn.execute("SELECT status FROM videos WHERE id=?", (vid,)).fetchone()[0] == "gone"
    (pics / "a" / "moved.tmp").rename(p)
    os.utime(p, (st.st_atime, st.st_mtime))
    videos.walk(conn)
    assert conn.execute("SELECT status FROM videos WHERE id=?", (vid,)).fetchone()[0] == "done"


def test_a_different_file_at_a_deleted_path_gets_a_new_id(env):
    pics, videos, conn, db = env["pics"], env["videos"], env["conn"], env["db"]
    put(pics, "a/clip.mp4")
    videos.walk(conn)
    old = conn.execute("SELECT id FROM videos").fetchone()[0]
    conn.execute("UPDATE videos SET status='deleted', deleted_at='2000-01-01T00:00:00+00:00' WHERE id=?", (old,))
    put(pics, "a/clip.mp4", b"a new recording")
    videos.walk(conn)
    rows = conn.execute("SELECT id, rel, status FROM videos ORDER BY id").fetchall()
    assert rows[0]["id"] == old and rows[0]["rel"].startswith(".retired/") and rows[0]["status"] == "deleted"
    assert rows[1]["rel"] == "a/clip.mp4" and rows[1]["status"] == "pending" and rows[1]["id"] != old


def test_probe_batch_records_and_gives_up_after_three_tries(env, monkeypatch):
    pics, videos, conn, config = env["pics"], env["videos"], env["conn"], env["web"].config
    put(pics, "2021/ok.mp4")
    put(pics, "x/bad.mp4")
    videos.walk(conn)

    def fake(full):
        if full.endswith("bad.mp4"):
            raise ValueError("moov atom not found")
        return {"duration": 1.5, "width": 640, "height": 480, "vcodec": "h264", "pix_fmt": "yuv420p",
                "audio": 1, "created_year": 2019}
    monkeypatch.setattr(videos, "probe", fake)
    for _ in range(config.MAX_ATTEMPTS):
        videos.probe_batch(conn)
    ok = conn.execute("SELECT * FROM videos WHERE rel='2021/ok.mp4'").fetchone()
    bad = conn.execute("SELECT * FROM videos WHERE rel='x/bad.mp4'").fetchone()
    assert (ok["status"], ok["duration"], ok["year"]) == ("done", 1.5, 2021)  # the folder outranks the tag
    assert (bad["status"], bad["attempts"], bad["error"]) == ("error", 3, "moov atom not found")


def test_posters_only_for_short_videos_and_a_failure_is_marked(env, monkeypatch):
    videos, conn = env["videos"], env["conn"]
    short = add(conn, "s.mp4", 3.0, poster=0)
    broken = add(conn, "b.mp4", 1.0, poster=0)
    long_ = add(conn, "l.mp4", 60.0, poster=0)
    made = []

    def fake(full, duration, out):
        if full.endswith("b.mp4"):
            raise ValueError("no frame")
        made.append(full)
    monkeypatch.setattr(videos, "make_poster", fake)
    videos.poster_batch(conn)
    flags = dict(conn.execute("SELECT id, poster FROM videos").fetchall())
    assert flags == {short: 1, broken: -1, long_: 0} and len(made) == 1


def test_step_survives_an_unexpected_error(env, monkeypatch):
    videos, conn = env["videos"], env["conn"]

    def boom(_conn, batch=20):
        raise RuntimeError("database is locked")
    monkeypatch.setattr(videos, "probe_batch", boom)
    assert videos.step(conn) == 0
    assert videos.step(conn) == 0  # waiting now, not retrying every turn
    assert videos._resume_at > 0


# ---------------------------------------------------------------- clips ----

def test_clip_command_copies_plain_h264_and_reencodes_the_rest(env):
    from photosweep import clips
    copy = clips.command("in.mov", "out.mp4", "h264", "yuv420p", 1)
    assert copy[copy.index("-c:v") + 1] == "copy" and "-an" not in copy and "aac" in copy
    hevc = clips.command("in.mov", "out.mp4", "hevc", "yuv420p10le", 0)
    assert hevc[hevc.index("-c:v") + 1] == "libx264" and "-an" in hevc and "yuv420p" in hevc
    assert copy[-1] == "out.mp4" and "+faststart" in copy


def test_trim_removes_least_recently_played_first(env):
    from photosweep import clips
    paths = []
    for i, age in enumerate((300, 100, 200)):
        p = clips.clip_path(i + 1)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(b"\0" * 600_000)
        os.utime(p, (1_000_000 + age, 1_000_000 + age))
        paths.append(p)
    assert clips.trim(cap_mb=1) == 2
    assert [os.path.exists(p) for p in paths] == [True, False, False]


# --------------------------------------------------------------- routes ----

def test_every_video_route_needs_an_operator(env):
    c = env["client"]
    for path in ("/api/videos", "/vposter/1", "/video/1"):
        assert c.get(path).status_code == 401, path
    for path in ("/api/videos/keep", "/api/videos/delete"):
        assert c.post(path, headers={**WRITE}, json={"ids": [1]}).status_code == 401, path
    # a signed-in write without the same-origin header is refused too
    assert c.post("/api/videos/keep", headers={**who(), "Content-Type": "application/json"},
                  json={"ids": [1]}).status_code == 403


def test_list_is_short_ones_shortest_first_with_counts(env):
    conn, c = env["conn"], env["client"]
    add(conn, "2023/IMG_1.MOV", 2.9, live_of="2023/IMG_1.HEIC", year=2023)
    add(conn, "2023/oops.mp4", 0.4, year=2023)
    add(conn, "2022/b.mp4", 4.9, year=2022)
    add(conn, "long.mp4", 30.0)
    add(conn, "kept.mp4", 1.0, kept=1)
    add(conn, "gone.mp4", 1.0, status="gone")
    add(conn, "new.mp4", None, status="pending")
    body = c.get("/api/videos", headers=who()).json()
    assert [i["rel"] for i in body["items"]] == ["2023/oops.mp4", "2023/IMG_1.MOV", "2022/b.mp4"]
    assert body["kinds"] == {"all": 3, "live": 1, "clip": 2} and body["years"] == {"2023": 2, "2022": 1}
    assert [i["rel"] for i in c.get("/api/videos?kind=live", headers=who()).json()["items"]] == ["2023/IMG_1.MOV"]
    assert [i["rel"] for i in c.get("/api/videos?max_s=1", headers=who()).json()["items"]] == ["2023/oops.mp4"]
    assert [i["rel"] for i in c.get("/api/videos?kept=1", headers=who()).json()["items"]] == ["kept.mp4"]
    assert c.get("/api/videos?year=2022", headers=who()).json()["total"] == 1
    # a cut above the setting is held to it; never the long ones
    assert c.get("/api/videos?max_s=999", headers=who()).json()["cut"] == env["web"].config.VIDEO_MAX_S
    s = c.get("/api/summary", headers=who()).json()
    assert s["counts"]["videos"] == 3 and s["videos"]["pending"] == 1 and s["videos"]["enabled"] is True


@pytest.mark.parametrize("q", ["max_s=0", "max_s=-1", "max_s=nan", "max_s=abc", "kind=all;--", "year=20x4"])
def test_list_refuses_bad_filters(env, q):
    assert env["client"].get(f"/api/videos?{q}", headers=who()).status_code == 400


def test_keep_moves_a_video_out_of_review_and_audits(env):
    conn, c = env["conn"], env["client"]
    vid = add(conn, "a.mp4", 1.0)
    r = c.post("/api/videos/keep", headers={**who(), **WRITE}, json={"ids": [vid]})
    assert r.json() == {"updated": 1}
    assert c.get("/api/videos", headers=who()).json()["total"] == 0
    assert conn.execute("SELECT action FROM audit ORDER BY id DESC").fetchone()[0] == "video-keep"


def test_delete_trashes_the_video_and_never_the_photo_with_the_same_id(env, monkeypatch):
    conn, c, web = env["conn"], env["client"], env["web"]
    from photosweep import nextcloud
    vid = add(conn, "2023/clip.mp4", 1.0)
    conn.execute("INSERT INTO files (id, rel, size, mtime, status, category, confidence) "
                 "VALUES (?, '2023/photo.jpg', 1, 'x', 'done', 'photo', 90)", (vid,))
    with open(web.config.NC_SECRET_FILE, "w") as f:
        f.write("app-password-for-tests-only\n")
    asked = []
    monkeypatch.setattr(nextcloud, "delete", lambda _c, _b, _u, _p, rel: asked.append(rel) or "deleted")
    r = c.post("/api/videos/delete", headers={**who(), **WRITE}, json={"ids": [vid]})
    assert r.json()["deleted"] == 1 and asked == ["2023/clip.mp4"]
    assert conn.execute("SELECT status FROM videos WHERE id=?", (vid,)).fetchone()[0] == "deleted"
    assert conn.execute("SELECT status FROM files WHERE id=?", (vid,)).fetchone()[0] == "done"
    assert conn.execute("SELECT action FROM audit ORDER BY id DESC").fetchone()[0] == "video-delete"
    assert env["db"].verify_audit(conn) == (True, None)


def test_play_serves_the_playable_copy_with_ranges(env, monkeypatch):
    conn, c, pics = env["conn"], env["client"], env["pics"]
    from photosweep import clips
    put(pics, "a/clip.mov")
    vid = add(conn, "a/clip.mov", 1.0)
    made = clips.clip_path(vid)
    os.makedirs(os.path.dirname(made), exist_ok=True)
    with open(made, "wb") as f:
        f.write(b"0123456789")
    monkeypatch.setattr(clips, "ensure", lambda row, full: made)
    r = c.get(f"/video/{vid}", headers={**who(), "Range": "bytes=2-4"})
    assert r.status_code == 206 and r.content == b"234" and r.headers["content-type"] == "video/mp4"
    assert "media-src 'self'" in r.headers["content-security-policy"]


def test_play_refuses_unknown_deleted_and_unplayable(env, monkeypatch):
    conn, c, pics = env["conn"], env["client"], env["pics"]
    from photosweep import clips
    gone = add(conn, "d.mp4", 1.0, status="deleted")
    assert c.get("/video/999", headers=who()).status_code == 404
    assert c.get(f"/video/{gone}", headers=who()).status_code == 404
    put(pics, "bad.mp4")
    bad = add(conn, "bad.mp4", 1.0)

    def fail(row, full):
        raise clips.ClipError("this video could not be made playable")
    monkeypatch.setattr(clips, "ensure", fail)
    r = c.get(f"/video/{bad}", headers=who())
    assert r.status_code == 422 and r.json()["code"] == "VIDEO_UNPLAYABLE"


# --------------------------------------------------------- real ffmpeg ----

def _make(path, codec_args, seconds="2"):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size=320x240:rate=10:duration={seconds}",
                    "-f", "lavfi", "-i", f"sine=duration={seconds}", *codec_args, "-shortest", "-y", str(path)],
                   check=True, capture_output=True)


@pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg not installed")
def test_real_ffmpeg_probe_poster_and_copy(env):
    pics, videos, conn = env["pics"], env["videos"], env["conn"]
    from photosweep import clips
    (pics / "2024").mkdir()
    _make(pics / "2024" / "a.mov", ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"])
    videos._tools = None
    assert videos.available()
    videos.walk(conn)
    videos.probe_batch(conn)
    row = conn.execute("SELECT * FROM videos").fetchone()
    assert row["status"] == "done" and 1.8 < row["duration"] < 2.3 and row["audio"] == 1
    assert (row["width"], row["height"], row["vcodec"], row["year"]) == (320, 240, "h264", 2024)
    videos.poster_batch(conn)
    assert conn.execute("SELECT poster FROM videos").fetchone()[0] == 1
    assert open(videos.poster_path(row["id"]), "rb").read(2) == b"\xff\xd8"  # a JPEG
    out = clips.ensure(dict(row), str(pics / "2024" / "a.mov"))
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", out],
                                      capture_output=True, check=True).stdout)
    assert {s["codec_name"] for s in probe["streams"]} == {"h264", "aac"}


@pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg not installed")
def test_real_ffmpeg_reencodes_what_a_browser_cannot_play(env):
    pics = env["pics"]
    from photosweep import clips
    src = pics / "b.mkv"
    try:
        _make(src, ["-c:v", "mpeg4", "-c:a", "libopus"], seconds="1")
    except subprocess.CalledProcessError:
        pytest.skip("this ffmpeg lacks the encoders for the source clip")
    out = clips.ensure({"id": 7, "vcodec": "mpeg4", "pix_fmt": "yuv420p", "audio": 1}, str(src))
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", out],
                                      capture_output=True, check=True).stdout)
    v = next(s for s in probe["streams"] if s["codec_type"] == "video")
    assert v["codec_name"] == "h264" and v["pix_fmt"] == "yuv420p"
