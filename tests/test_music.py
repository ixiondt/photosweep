"""Music: the tempo of a click track, which track a video gets, and the
owner's folder read over WebDAV."""
import os

import httpx
import numpy as np

from photosweep import db, music


def _clicks(period, first, seconds=30, sr=music.SR):
    x = np.zeros(int(seconds * sr), dtype=np.float32)
    t = np.arange(int(0.05 * sr)) / sr
    click = (np.sin(2 * np.pi * 880 * t) * np.exp(-60 * t)).astype(np.float32)
    k = first
    while k < seconds - 0.1:
        i = int(k * sr)
        x[i:i + click.size] += click
        k += period
    return x


def test_tempo_of_click_tracks():
    for period, first in ((0.45, 0.3), (0.5, 0.2), (0.6, 0.55), (0.75, 0.1), (0.9, 0.4)):
        p, off = music.tempo(_clicks(period, first))
        assert abs(p - period) < 0.01
        assert min(abs(off - first), period - abs(off - first)) < 0.02


def test_tempo_of_silence_is_the_default():
    assert music.tempo(np.zeros(music.SR * 20, dtype=np.float32)) == (0.75, 0.0)


def _db(tmp_path):
    c = db.connect(str(tmp_path / "t.db"))
    music.ensure_schema(c)
    return c


def _track(c, tmp_path, name, source, mood=None, duration=120.0, used=0):
    p = tmp_path / name
    p.write_bytes(b"x")
    c.execute("INSERT INTO music (path, source, name, mood, duration, period, offset, used) "
              "VALUES (?, ?, ?, ?, ?, 0.5, 0, ?)", (str(p), source, name, mood, duration, used))
    return str(p)


def test_choose_prefers_own_then_mood_then_least_used(tmp_path):
    c = _db(tmp_path)
    bright = _track(c, tmp_path, "b.mp3", "starter", "bright")
    warm = _track(c, tmp_path, "w.mp3", "starter", "warm")
    assert music.choose(c, "event", 60)["path"] == bright
    assert music.choose(c, "otd", 60)["path"] == warm
    music.mark_used(c, warm)
    warm2 = _track(c, tmp_path, "w2.mp3", "starter", "warm")
    assert music.choose(c, "person", 60)["path"] == warm2
    short = _track(c, tmp_path, "short.mp3", "starter", "warm", duration=30, used=-1)
    assert music.choose(c, "year", 90)["path"] != short     # long enough first
    own = _track(c, tmp_path, "mine.mp3", "own")
    assert music.choose(c, "event", 60)["path"] == own     # the owner's own, for every kind
    os.remove(own)
    assert music.choose(c, "event", 60)["path"] == bright  # a missing file is never chosen


PROPFIND = b"""<?xml version="1.0"?>
<d:multistatus xmlns:d="DAV:">
 <d:response><d:href>/remote.php/dav/files/u/Compilations/Music/</d:href>
  <d:propstat><d:prop><d:resourcetype><d:collection/></d:resourcetype></d:prop></d:propstat></d:response>
 <d:response><d:href>/remote.php/dav/files/u/Compilations/Music/Our%20Song.mp3</d:href>
  <d:propstat><d:prop><d:getetag>"e1"</d:getetag><d:getcontentlength>5</d:getcontentlength>
  <d:resourcetype/></d:prop></d:propstat></d:response>
 <d:response><d:href>/remote.php/dav/files/u/Compilations/Music/notes.txt</d:href>
  <d:propstat><d:prop><d:getetag>"e2"</d:getetag><d:getcontentlength>5</d:getcontentlength>
  <d:resourcetype/></d:prop></d:propstat></d:response>
</d:multistatus>"""


def test_sync_own_copies_new_tracks_and_forgets_removed_ones(tmp_path):
    c = _db(tmp_path)
    state = {"listing": PROPFIND, "gets": 0}

    def handler(req):
        if req.method == "PROPFIND":
            return httpx.Response(207, content=state["listing"])
        if req.method == "GET":
            state["gets"] += 1
            return httpx.Response(200, content=b"audio")
        return httpx.Response(405)

    nc = httpx.Client(transport=httpx.MockTransport(handler))
    dest = tmp_path / "own"
    assert music.sync_own(c, nc, "https://nc", "u", "Compilations/Music", str(dest)) == (1, 0)
    assert (dest / "Our Song.mp3").read_bytes() == b"audio"
    assert music.sync_own(c, nc, "https://nc", "u", "Compilations/Music", str(dest)) == (0, 0)
    assert state["gets"] == 1                       # unchanged ETag: not copied again
    state["listing"] = PROPFIND.replace(b"Our%20Song.mp3", b"gone.txt")
    assert music.sync_own(c, nc, "https://nc", "u", "Compilations/Music", str(dest)) == (0, 1)
    assert not (dest / "Our Song.mp3").exists()
    assert c.execute("SELECT count(*) FROM music").fetchone()[0] == 0


def test_absent_music_folder_is_empty(tmp_path):
    nc = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(404)))
    assert music.list_own(nc, "https://nc", "u", "Compilations/Music") == []
