"""The nightly run: what is due, in what order, what a made or failed video
records, and the upload to Nextcloud."""
from datetime import date, datetime

import httpx
import pytest

from photosweep import compile as comp
from photosweep import config, db, montage, music, nextcloud, plans


def _plan(key, kind, created, n=3):
    ps = [plans.Photo(i, f"{i}.jpg", f"2024-03-04 10:0{i}:00", 1.0) for i in range(n)]
    return plans.Plan(key=key, kind=kind, title="T", subtitle="", out_rel=f"{kind}/{key}.mp4",
                      created=created, photos=ps)


@pytest.fixture
def conn(tmp_path):
    c = db.connect(str(tmp_path / "t.db"))
    music.ensure_schema(c)
    return c


def _row(c, key, kind, status="done", made="2026-01-01T00:00:00+00:00", picks="x", attempts=0):
    c.execute("INSERT INTO compilations (key, kind, title, status, made_at, picks, attempts) VALUES (?,?,?,?,?,?,?)",
              (key, kind, "T", status, made, picks, attempts))


def test_due_rules_and_order(conn):
    today = date(2026, 12, 13)
    otd = _plan("otd:12-13", "otd", "2026-12-13T09:00:00")
    recent = _plan("event:2026-12-01:2026-12-02", "event", "2026-12-02T20:00:00")
    old = _plan("event:2019-05-01:2019-05-01", "event", "2019-05-01T20:00:00")
    older = _plan("event:2010-05-01:2010-05-01", "event", "2010-05-01T20:00:00")
    person = _plan("person:1", "person", "2026-12-13T09:00:00")
    done = _plan("month:2026-10", "month", "2026-10-31T20:00:00")
    _row(conn, done.key, "month")
    failed = _plan("year:2020", "year", "2020-12-31T20:00:00")
    _row(conn, failed.key, "year", status="error", attempts=3)
    got = comp.due(conn, [older, person, old, done, failed, recent, otd], today)
    assert [p.key for p in got] == [otd.key, recent.key, person.key, old.key, older.key]


def test_otd_again_each_year_and_people_after_thirty_days(conn):
    today = date(2026, 12, 13)
    otd = _plan("otd:12-13", "otd", "2026-12-13T09:00:00")
    _row(conn, otd.key, "otd", made="2025-12-13T03:30:00+00:00")
    assert comp.due(conn, [otd], today) == [otd]
    conn.execute("UPDATE compilations SET made_at='2026-12-13T03:30:00+00:00'")
    assert comp.due(conn, [otd], today) == []
    p = _plan("person:1", "person", "2026-12-13T09:00:00")
    _row(conn, p.key, "person", made="2026-12-01T00:00:00+00:00", picks="old")
    assert comp.due(conn, [p], today) == []                      # changed, but made 12 days ago
    conn.execute("UPDATE compilations SET made_at='2026-11-01T00:00:00+00:00' WHERE key='person:1'")
    assert comp.due(conn, [p], today) == [p]
    conn.execute("UPDATE compilations SET picks=? WHERE key='person:1'", (p.picks_hash(),))
    assert comp.due(conn, [p], today) == []                      # unchanged: left alone


def test_slides_merge_clips_in_time_and_zoom_to_the_person(tmp_path):
    a = plans.Photo(1, "a.jpg", "2024-03-04 10:00:00", 1.0, faces=[(None, 0.09, 0.2, 0.2), (7, 0.01, 0.8, 0.3)])
    b = plans.Photo(2, "b.jpg", "2024-03-04 12:00:00", 1.0)
    clip = plans.Clip(9, "v.mp4", datetime(2024, 3, 4, 11), 20.0)
    p = plans.Plan("person:7", "person", "Ana", "", "People/Ana.mp4", "2024-03-04T09:00:00",
                   [a, b], clips=[clip], captions={2: "2024"}, focus_person=7)
    s = comp.slides_for(p, str(tmp_path))
    assert [x.kind for x in s] == ["photo", "video", "photo"]
    assert s[0].focus == (0.8, 0.3)                    # the person, though another face is larger
    assert s[1].start == pytest.approx(10 - config.COMPILE_SLIDE_S / 2)
    assert s[2].caption == "2024" and s[2].chapter


def test_make_records_success_and_failure(conn, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "COMPILE_WORK", str(tmp_path / "work"))
    uploads = []
    monkeypatch.setattr(montage, "render", lambda slides, out, work, **kw: open(out, "wb").close() or 12.5)
    monkeypatch.setattr(comp, "_upload", lambda local, rel: uploads.append(rel))
    p = _plan("month:2026-11", "month", "2026-11-30T20:00:00")
    assert comp.make(conn, p)
    row = conn.execute("SELECT * FROM compilations WHERE key=?", (p.key,)).fetchone()
    assert row["status"] == "done" and row["seconds"] == 12.5 and row["picks"] == p.picks_hash()
    assert uploads == ["month/month:2026-11.mp4"]
    assert conn.execute("SELECT action FROM audit").fetchall()[-1]["action"] == "compilation"
    assert db.verify_audit(conn) == (True, None)

    def boom(*a, **k):
        raise montage.RenderError("ffmpeg exit 1")
    monkeypatch.setattr(montage, "render", boom)
    q = _plan("year:2025", "year", "2025-12-31T20:00:00")
    assert not comp.make(conn, q) and not comp.make(conn, q)
    row = conn.execute("SELECT * FROM compilations WHERE key=?", (q.key,)).fetchone()
    assert row["status"] == "error" and row["attempts"] == 2 and "ffmpeg exit 1" in row["error"]


def test_off_unless_yes(monkeypatch, capsys):
    monkeypatch.setattr(config, "COMPILE", False)
    assert comp.main([]) == 0
    assert "off" in capsys.readouterr().out


def test_upload_makes_folders_and_puts(tmp_path):
    seen = []

    def handler(req):
        seen.append((req.method, req.url.path))
        if req.method == "MKCOL":
            return httpx.Response(405 if req.url.path.endswith("/Compilations") else 201)
        if req.method == "PUT":
            assert req.headers["content-length"] == "5"
            return httpx.Response(201)
        return httpx.Response(500)

    f = tmp_path / "v.mp4"
    f.write_bytes(b"video")
    c = httpx.Client(transport=httpx.MockTransport(handler))
    nextcloud.make_folders(c, "https://nc", "u", "Compilations/On this day")
    assert nextcloud.upload(c, "https://nc", "u", "Compilations", "On this day/12-13.mp4", str(f)) == 201
    assert seen == [("MKCOL", "/remote.php/dav/files/u/Compilations"),
                    ("MKCOL", "/remote.php/dav/files/u/Compilations/On this day"),
                    ("PUT", "/remote.php/dav/files/u/Compilations/On this day/12-13.mp4")]
    bad = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(403)))
    with pytest.raises(RuntimeError):
        nextcloud.make_folders(bad, "https://nc", "u", "Compilations")


@pytest.mark.parametrize("prefix, cdir, want", [
    ("Pics", "Pics/Compilations", "Compilations"),
    ("Pics", "Compilations", None),
    ("Pics", "Pics", None),
    ("Photos", "Photos/Family/Compilations", "Family/Compilations"),
    ("Pics", "Pictures/Compilations", None),
])
def test_compile_dir_in_library(monkeypatch, prefix, cdir, want):
    monkeypatch.setattr(config, "NC_PREFIX", prefix)
    monkeypatch.setattr(config, "COMPILE_DIR", cdir)
    assert config.compile_dir_in_library() == want


def test_walks_skip_the_compilations_folder(tmp_path, monkeypatch):
    from photosweep import videos   # other test files re-import photosweep: patch its own config
    monkeypatch.setattr(videos.config, "NC_PREFIX", "Pics")
    monkeypatch.setattr(videos.config, "COMPILE_DIR", "Pics/Compilations")
    (tmp_path / "2024").mkdir()
    (tmp_path / "2024" / "a.mp4").write_bytes(b"x")
    (tmp_path / "Compilations" / "Events").mkdir(parents=True)
    (tmp_path / "Compilations" / "Events" / "e.mp4").write_bytes(b"x")
    (tmp_path / "2024" / "Compilations").mkdir()                       # same name elsewhere: walked
    (tmp_path / "2024" / "Compilations" / "b.mp4").write_bytes(b"x")
    assert sorted(videos._list(str(tmp_path))) == ["2024/Compilations/b.mp4", "2024/a.mp4"]


def test_creation_time_is_local_turned_utc(monkeypatch):
    monkeypatch.setattr(comp.taken.config, "COMPILE_TZ", "America/New_York")
    assert comp.utc("2026-12-13T09:00:00") == "2026-12-13T14:00:00Z"      # EST
    assert comp.utc("2026-07-04T20:00:00") == "2026-07-05T00:00:00Z"      # EDT


def test_estimated_length_follows_the_slide_count():
    p = _plan("event:2024-03-04:2024-03-04", "event", "2024-03-04T20:00:00", n=5)
    beat = montage.Beat()
    assert comp._est_seconds(p) == pytest.approx(sum(montage.holds(5, beat)) + montage.XFADE)
    p.photos = []
    assert comp._est_seconds(p) == 0.0
