"""Music for compilations: the owner's own tracks, a free starter set, the
tempo of each, and which one a video gets.

Two sources, the owner's first:

    own      audio files in COMPILE_MUSIC_DIR in the user's Nextcloud, copied
             here over WebDAV (only new or changed ones) into the work folder
    starter  a small public-domain set fetched once (fetch_music.py) into
             COMPILE_STARTER, each tagged bright or warm

The tempo is measured once per track, with numpy alone: an onset envelope
(how much the spectrum rises from one short frame to the next), its
autocorrelation over 60-200 BPM, weighted towards a walking pace, and the
phase whose beats land on the most onsets. A track with no clear beat still
gets a period; the pictures then change evenly, which is all a beat is used for.
"""
import json
import logging
import os
import re
import subprocess
import xml.etree.ElementTree as ET
from urllib.parse import unquote

import numpy as np

from . import config, db, nextcloud

log = logging.getLogger("photosweep.music")

AUDIO_EXTS = {".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wav"}
SR = 11025
FRAME, HOP = 1024, 256
# The envelope rises this long before the sound is heard: a frame's window
# reaches a click before its centre does, so about one frame (0.093 s).
# Measured on click tracks from 50 to 130 BPM: the beat within 10 ms.
LEAD = 0.09
MAX_TRACK_MB = 60
MAX_TRACKS = 300
# which starter mood suits which kind of compilation
MOODS = {"event": "bright", "month": "bright", "otd": "warm", "year": "warm", "person": "warm"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS music (
    path        TEXT PRIMARY KEY,     -- full path of the local copy
    source      TEXT NOT NULL,        -- own | starter
    name        TEXT NOT NULL,        -- shown in the log and the audit row
    mood        TEXT,                 -- starter only: bright | warm
    etag        TEXT,                 -- own only: the Nextcloud ETag it was copied at
    duration    REAL,
    period      REAL,
    offset      REAL,
    used        INTEGER NOT NULL DEFAULT 0,
    last_used   TEXT
);
"""


def ensure_schema(conn):
    conn.executescript(SCHEMA)


# ------------------------------------------------------------- tempo ----

def decode(path, sr=SR, seconds=240):
    """Mono float32 samples of the first `seconds` of `path`, by ffmpeg."""
    res = subprocess.run([config.FFMPEG, "-v", "error", "-t", str(seconds), "-i", path,
                          "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                         capture_output=True, timeout=300)
    if res.returncode != 0:
        raise ValueError(res.stderr.decode("utf-8", "replace").strip()[-200:] or "decode failed")
    return np.frombuffer(res.stdout, dtype=np.float32)


def onset_envelope(x):
    """Positive spectral flux per hop: where new sound starts."""
    if len(x) < FRAME * 4:
        return np.zeros(0, dtype=np.float32)
    n = 1 + (len(x) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    frames = x[idx] * np.hanning(FRAME).astype(np.float32)
    mag = np.log1p(10 * np.abs(np.fft.rfft(frames, axis=1)))
    flux = np.maximum(np.diff(mag, axis=0), 0).sum(axis=1)
    if flux.size == 0:
        return flux
    k = 16
    local = np.convolve(flux, np.ones(k) / k, mode="same")
    return np.maximum(flux - local, 0).astype(np.float32)


def tempo(x, sr=SR):
    """(period seconds, first beat seconds) of the samples `x`. Defaults to
    a steady 0.75 s (80 BPM) from 0 when there is too little to measure."""
    env = onset_envelope(x)
    fps = sr / HOP
    if env.size < fps * 8 or not env.any():
        return 0.75, 0.0
    env = env - env.mean()
    ac = np.correlate(env, env, mode="full")[env.size - 1:]
    lo, hi = int(fps * 60 / 200), int(fps * 60 / 60)
    lags = np.arange(lo, min(hi, ac.size - 1))
    if lags.size == 0:
        return 0.75, 0.0
    bpm = 60 * fps / lags
    weight = np.exp(-0.5 * (np.log2(bpm / 110) / 0.9) ** 2)
    score = ac[lags] * weight
    i = int(np.argmax(score))
    lag = float(lags[i])
    if 0 < i < lags.size - 1:  # parabolic refinement between neighbouring lags
        a, b, c = score[i - 1], score[i], score[i + 1]
        den = a - 2 * b + c
        if den:
            lag += 0.5 * (a - c) / den
    period = lag / fps
    pos = np.maximum(env, 0)
    t = np.arange(pos.size) / fps + LEAD
    # Fine-tune the period: the autocorrelation's lag is good to a few
    # milliseconds, and a few milliseconds a beat drift a whole beat over a
    # track. The true period is where the onsets line up best, so try
    # periods within 2% and keep the one whose phases agree most.
    grid = period * np.linspace(0.98, 1.02, 161)
    strength = np.abs(np.exp(2j * np.pi * np.outer(1 / grid, t)) @ pos)
    period = float(grid[int(np.argmax(strength))])
    # The phase is a weighted circular mean of where the onsets fall within a
    # period: a period is rarely a whole number of hops, so stepping through
    # the envelope by a rounded lag drifts off the beat within a minute.
    angle = np.angle(np.sum(pos * np.exp(2j * np.pi * t / period)))
    offset = (angle / (2 * np.pi) * period) % period
    return float(period), float(offset)


def analyse(path):
    x = decode(path)
    period, offset = tempo(x)
    dur = _duration(path)
    return dur, period, offset


def _duration(path):
    res = subprocess.run([config.FFPROBE, "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", path], capture_output=True, timeout=60)
    try:
        return float(res.stdout.decode().strip())
    except ValueError:
        return None


# ------------------------------------------------------------- library ----

def _starter_moods(root):
    """{file name: mood} from the starter set's manifest, if there is one."""
    try:
        with open(os.path.join(root, "tracks.json"), encoding="utf-8") as f:
            return {t["file"]: t.get("mood") for t in json.load(f)}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _safe_name(name):
    stem, ext = os.path.splitext(os.path.basename(name))
    stem = re.sub(r"[^\w .()&'-]+", "_", stem).strip(" .") or "track"
    return stem[:100] + ext.lower()


def list_own(nc, base, user, folder):
    """[(name, etag, size)] of the audio files directly in `folder`, by PROPFIND.
    An absent folder is an empty list."""
    url = nextcloud.dav_url(base, user, "", folder)
    body = ('<?xml version="1.0"?><d:propfind xmlns:d="DAV:"><d:prop>'
            '<d:getetag/><d:getcontentlength/><d:resourcetype/></d:prop></d:propfind>')
    resp = nc.request("PROPFIND", url, headers={"Depth": "1", "Content-Type": "application/xml"},
                      content=body)
    if resp.status_code == 404:
        return []
    if resp.status_code != 207:
        raise RuntimeError(f"listing the music folder answered {resp.status_code}")
    ns = {"d": "DAV:"}
    out = []
    for r in ET.fromstring(resp.content).findall("d:response", ns):
        href = unquote(r.findtext("d:href", "", ns))
        name = href.rstrip("/").rsplit("/", 1)[-1]
        prop = r.find("d:propstat/d:prop", ns)
        if prop is None or prop.find("d:resourcetype/d:collection", ns) is not None:
            continue
        if os.path.splitext(name)[1].lower() not in AUDIO_EXTS:
            continue
        etag = (prop.findtext("d:getetag", "", ns) or "").strip('"')
        try:
            size = int(prop.findtext("d:getcontentlength", "0", ns))
        except ValueError:
            size = 0
        out.append((name, etag, size))
    return out[:MAX_TRACKS]


def sync_own(conn, nc, base, user, folder, dest):
    """Copy new or changed tracks from the owner's folder into `dest`, and
    forget local copies whose track has left it. Returns (copied, removed)."""
    os.makedirs(dest, exist_ok=True)
    remote = list_own(nc, base, user, folder)
    have = {r["name"]: r for r in conn.execute("SELECT * FROM music WHERE source='own'")}
    copied = removed = 0
    wanted = set()
    for name, etag, size in remote:
        wanted.add(name)
        if size > MAX_TRACK_MB * 1024 * 1024:
            log.warning("music: skipping a track over %d MB", MAX_TRACK_MB)
            continue
        row = have.get(name)
        if row and row["etag"] == etag and os.path.isfile(row["path"]):
            continue
        local = os.path.join(dest, _safe_name(name))
        tmp = local + ".part"
        with nc.stream("GET", nextcloud.dav_url(base, user, folder, name)) as resp:
            if resp.status_code != 200:
                log.warning("music: copying a track answered %s", resp.status_code)
                continue
            with open(tmp, "wb") as f:
                for chunk in resp.iter_bytes(1 << 20):
                    f.write(chunk)
        os.replace(tmp, local)
        with db.immediate(conn):
            conn.execute("DELETE FROM music WHERE source='own' AND name=?", (name,))
            conn.execute("INSERT OR REPLACE INTO music (path, source, name, etag) VALUES (?, 'own', ?, ?)",
                         (local, name, etag))
        copied += 1
    for name, row in have.items():
        if name not in wanted:
            try:
                os.remove(row["path"])
            except FileNotFoundError:
                pass
            with db.immediate(conn):
                conn.execute("DELETE FROM music WHERE path=?", (row["path"],))
            removed += 1
    return copied, removed


def scan_starter(conn, root):
    """Register the starter set's files. Returns how many are known."""
    if not os.path.isdir(root):
        return 0
    moods = _starter_moods(root)
    n = 0
    for name in sorted(os.listdir(root)):
        if os.path.splitext(name)[1].lower() not in AUDIO_EXTS:
            continue
        path = os.path.join(root, name)
        with db.immediate(conn):
            conn.execute("INSERT INTO music (path, source, name, mood) VALUES (?, 'starter', ?, ?) "
                         "ON CONFLICT (path) DO UPDATE SET mood=excluded.mood",
                         (path, os.path.splitext(name)[0], moods.get(name)))
        n += 1
    return n


def measure(conn):
    """Measure every track not measured yet. Returns how many were measured."""
    n = 0
    for r in conn.execute("SELECT path FROM music WHERE duration IS NULL").fetchall():
        try:
            dur, period, offset = analyse(r["path"])
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            log.warning("music: could not measure a track: %s", str(exc)[:120])
            dur, period, offset = 0.0, 0.75, 0.0
        with db.immediate(conn):
            conn.execute("UPDATE music SET duration=?, period=?, offset=? WHERE path=?",
                         (dur or 0.0, period, offset, r["path"]))
        n += 1
    return n


def choose(conn, kind, seconds):
    """The track for a `kind` compilation about `seconds` long: the owner's
    own tracks when there are any, else the starter set's tracks of the
    kind's mood (any mood when none fits); among those, the least used, a
    track at least as long as the video first. A row, or None."""
    rows = conn.execute("SELECT * FROM music WHERE duration > 20 AND path IS NOT NULL").fetchall()
    rows = [r for r in rows if os.path.isfile(r["path"])]
    own = [r for r in rows if r["source"] == "own"]
    pool = own
    if not pool:
        starter = [r for r in rows if r["source"] == "starter"]
        mood = MOODS.get(kind)
        pool = [r for r in starter if r["mood"] == mood] or starter
    if not pool:
        return None
    return min(pool, key=lambda r: (r["duration"] < seconds, r["used"], r["last_used"] or "", r["path"]))


def mark_used(conn, path):
    with db.immediate(conn):
        conn.execute("UPDATE music SET used=used+1, last_used=? WHERE path=?", (db.now(), path))
