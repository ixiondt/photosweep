"""Videos: find them, measure them, and take one still from each short one,
so the Videos tab can show the clips of VIDEO_MAX_S seconds or less to watch
and then keep or delete.

They live in their own table (db.SCHEMA `videos`), never in `files`: every
photo stage (fingerprint, label, duplicates, faces, retrain) reads `files`,
and none of them knows what to do with a video.

Four steps, all run from the scanner's loop in small batches so Pause and a
stop are honoured between them:

    walk     list the library's videos; notice new, gone and returned ones
    probe    ffprobe each new one: length, size as shown, codec, sound, year
    poster   ffmpeg one still from the middle of each short one
    copies   fingerprint the videos that may be copies of each other (vidcopies.py)

A video beside a still of the same name in the same folder (IMG_0001.HEIC and
IMG_0001.MOV) is the motion half of an iPhone Live Photo. It is listed, marked
with its still: deleting it leaves the photo, which Nextcloud then shows as a
plain picture.
"""
import json
import logging
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone

from . import config, db, years

log = logging.getLogger("photosweep.videos")

PROBE_TIMEOUT_S = 60
POSTER_TIMEOUT_S = 60
BATCH = 20
# Where a row whose path a new file has taken is parked (scanner.RETIRED):
# the walk skips folders starting with a dot, so no real file can claim it.
RETIRED = ".retired"
_tools = None
_resume_at = 0.0
FAIL_WAIT_S = 600


class ToolsMissing(Exception):
    pass


def available():
    """True when ffprobe and ffmpeg can both be found. Checked once."""
    global _tools
    if _tools is None:
        _tools = bool(shutil.which(config.FFPROBE) and shutil.which(config.FFMPEG))
        if not _tools and config.VIDEOS:
            log.warning("videos off: ffprobe or ffmpeg not found (FFPROBE=%s FFMPEG=%s)",
                        config.FFPROBE, config.FFMPEG)
    return _tools


def enabled():
    return config.VIDEOS and available()


def poster_path(video_id):
    return os.path.join(config.POSTER_DIR, f"{video_id % 256:02x}", f"{video_id}.jpg")


def _inside(rel):
    """The full path of `rel`, or None when it would leave PICS_ROOT."""
    root = os.path.realpath(config.PICS_ROOT)
    full = os.path.realpath(os.path.join(root, rel))
    return full if full.startswith(root + os.sep) else None


# ---------------------------------------------------------------- walk ----

def _list(root):
    """{rel: (size, mtime, live_of)} for every video under root."""
    seen = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = config.walk_dirs(root, dirpath, dirnames)
        stills, vids = {}, []
        for name in sorted(filenames):
            stem, ext = os.path.splitext(name)
            ext = ext.lower()
            if ext in config.IMAGE_EXTS:
                stills.setdefault(stem.lower(), name)
            elif ext in config.VIDEO_EXTS:
                vids.append((name, stem))
        if not vids:
            continue
        folder = os.path.relpath(dirpath, root).replace(os.sep, "/")
        prefix = "" if folder == "." else folder + "/"
        for name, stem in vids:
            full = os.path.join(dirpath, name)
            try:
                st = os.stat(full)
            except OSError as exc:
                log.warning("stat failed rel=%s err=%s", prefix + name, exc)
                continue
            mtime = datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(timespec="seconds")
            still = stills.get(stem.lower())
            seen[prefix + name] = (st.st_size, mtime, prefix + still if still else None)
    return seen


def walk(conn):
    """Add new videos as `pending`, mark vanished ones `gone`, bring back any
    whose path is occupied again. Returns (seen, added, gone)."""
    root = config.PICS_ROOT
    if not os.path.isdir(root) or not os.listdir(root):
        raise RuntimeError(f"{root} is missing or empty; is the bind mount up?")
    started = db.now()
    seen = _list(root)
    before = conn.execute("SELECT count(*) FROM videos").fetchone()[0]
    rows = [(rel, s, m, live) for rel, (s, m, live) in seen.items()]
    for i in range(0, len(rows), 500):
        chunk = rows[i:i + 500]
        with db.immediate(conn):
            conn.executemany("INSERT INTO videos (rel, size, mtime, live_of) VALUES (?, ?, ?, ?) "
                             "ON CONFLICT (rel) DO NOTHING", chunk)
            # a still added or removed beside an existing video since the last walk
            conn.executemany("UPDATE videos SET live_of=? WHERE rel=? AND live_of IS NOT ?",
                             [(live, rel, live) for rel, _, _, live in chunk])
    _returned(conn, seen, started)
    added = conn.execute("SELECT count(*) FROM videos").fetchone()[0] - before
    live = conn.execute("SELECT id, rel FROM videos WHERE status IN ('pending','done','error')").fetchall()
    missing = [r["id"] for r in live if r["rel"] not in seen]
    for i in range(0, len(missing), 500):
        chunk = missing[i:i + 500]
        with db.immediate(conn):
            conn.execute(f"UPDATE videos SET status='gone' WHERE id IN ({','.join('?' * len(chunk))}) "
                         "AND status IN ('pending','done','error')", chunk)
    return len(seen), added, len(missing)


def _returned(conn, seen, started):
    """A `gone` or `deleted` row whose path holds a file again. Gone with the
    same size and time is the same file (a mount briefly incomplete): it keeps
    its answers. Anything else is a different file: the old row is retired to
    a path no walk visits and the file comes in as a new row with a new id, so
    the old poster can never show on it. A row deleted since `started` is left:
    the walk may have seen its file just before the delete."""
    rows = conn.execute("SELECT id, rel, size, mtime, status, duration FROM videos WHERE status='gone' "
                        "OR (status='deleted' AND deleted_at < ?)", (started,)).fetchall()
    with db.immediate(conn):
        for r in rows:
            found = seen.get(r["rel"])
            if found is None:
                continue
            if r["status"] == "gone" and found[:2] == (r["size"], r["mtime"]):
                conn.execute("UPDATE videos SET status=?, attempts=0 WHERE id=? AND status='gone'",
                             ("pending" if r["duration"] is None else "done", r["id"]))
                continue
            conn.execute("UPDATE videos SET rel=? WHERE id=?", (f"{RETIRED}/{r['id']}/{r['rel']}", r["id"]))
            conn.execute("INSERT INTO videos (rel, size, mtime, live_of) VALUES (?, ?, ?, ?)",
                         (r["rel"], *found))


# --------------------------------------------------------------- probe ----

def _rotation(stream):
    for sd in stream.get("side_data_list") or []:
        if "rotation" in sd:
            try:
                return int(float(sd["rotation"]))
            except (TypeError, ValueError):
                return 0
    try:
        return int(float((stream.get("tags") or {}).get("rotate", 0)))
    except (TypeError, ValueError):
        return 0


def _num(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if v == v and v >= 0 else None  # NaN and negatives are not a length


def parse_probe(data):
    """What the page needs from ffprobe's JSON. Raises ValueError when the file
    has no video stream or no length."""
    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"
                  and not (s.get("disposition") or {}).get("attached_pic")), None)
    if video is None:
        raise ValueError("no video stream")
    fmt = data.get("format") or {}
    duration = _num(fmt.get("duration"))
    if duration is None:
        lengths = [_num(s.get("duration")) for s in streams]
        duration = max((x for x in lengths if x is not None), default=None)
    if duration is None:
        raise ValueError("no length")
    w, h = video.get("width"), video.get("height")
    if abs(_rotation(video)) % 180 == 90:
        w, h = h, w
    tags = {k.lower(): v for k, v in (fmt.get("tags") or {}).items()}
    created = tags.get("com.apple.quicktime.creationdate") or tags.get("creation_time") or ""
    year = None
    if str(created)[:4].isdigit():
        year = years._sane(int(str(created)[:4]))
    return {
        "duration": round(duration, 3),
        "width": w if isinstance(w, int) else None,
        "height": h if isinstance(h, int) else None,
        "vcodec": str(video.get("codec_name") or "")[:20] or None,
        "pix_fmt": str(video.get("pix_fmt") or "")[:20] or None,
        "audio": int(any(s.get("codec_type") == "audio" for s in streams)),
        "created_year": year,
    }


def probe(full):
    """ffprobe one file. Raises ToolsMissing, or ValueError with a short reason."""
    cmd = [config.FFPROBE, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", full]
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=PROBE_TIMEOUT_S, check=False)
    except FileNotFoundError:
        raise ToolsMissing(config.FFPROBE)
    except subprocess.TimeoutExpired:
        raise ValueError("ffprobe took too long")
    if out.returncode != 0:
        msg = out.stderr.decode("utf-8", "replace").strip().splitlines()
        raise ValueError((msg[-1] if msg else f"ffprobe exit {out.returncode}")[:200])
    try:
        data = json.loads(out.stdout)
    except ValueError:
        raise ValueError("ffprobe answer was not JSON")
    return parse_probe(data)


def probe_batch(conn, batch=BATCH):
    """Measure up to `batch` pending videos. Returns how many were tried."""
    rows = conn.execute("SELECT id, rel, attempts FROM videos WHERE status='pending' ORDER BY id LIMIT ?",
                        (batch,)).fetchall()
    for r in rows:
        full = _inside(r["rel"])
        try:
            if full is None:
                raise ValueError("outside the library")
            info = probe(full)
        except ValueError as exc:
            status = "error" if r["attempts"] + 1 >= config.MAX_ATTEMPTS else "pending"
            with db.immediate(conn):
                conn.execute("UPDATE videos SET attempts=attempts+1, status=?, error=? WHERE id=? AND status='pending'",
                             (status, str(exc), r["id"]))
            continue
        year = years.of_path(r["rel"]) or info["created_year"] or 0
        with db.immediate(conn):
            conn.execute("UPDATE videos SET status='done', duration=?, width=?, height=?, vcodec=?, pix_fmt=?, "
                         "audio=?, year=?, error=NULL, probed_at=? WHERE id=? AND status='pending'",
                         (info["duration"], info["width"], info["height"], info["vcodec"], info["pix_fmt"],
                          info["audio"], year, db.now(), r["id"]))
    return len(rows)


# -------------------------------------------------------------- poster ----

def make_poster(full, duration, out):
    """One still from the middle of the video, at most THUMB_PX on its long
    side, rotation applied. Raises ToolsMissing or ValueError."""
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp.jpg"
    at = f"{max(0.0, (duration or 0) / 2):.3f}"
    px = config.THUMB_PX
    cmd = [config.FFMPEG, "-nostdin", "-v", "error", "-ss", at, "-i", full, "-frames:v", "1",
           "-vf", f"scale=w={px}:h={px}:force_original_aspect_ratio=decrease", "-q:v", "4", "-y", tmp]
    try:
        out_ = subprocess.run(cmd, capture_output=True, timeout=POSTER_TIMEOUT_S, check=False)
    except FileNotFoundError:
        raise ToolsMissing(config.FFMPEG)
    except subprocess.TimeoutExpired:
        raise ValueError("ffmpeg took too long")
    if out_.returncode != 0 or not os.path.exists(tmp) or os.path.getsize(tmp) == 0:
        try:
            os.remove(tmp)
        except FileNotFoundError:
            pass
        raise ValueError("no frame")
    os.replace(tmp, out)


def poster_batch(conn, batch=BATCH):
    """A still for up to `batch` short videos that have none. A video whose
    still cannot be made is marked -1 and still listed, by name."""
    rows = conn.execute("SELECT id, rel, duration FROM videos WHERE status='done' AND poster=0 "
                        "AND duration <= ? ORDER BY id LIMIT ?", (config.VIDEO_MAX_S, batch)).fetchall()
    for r in rows:
        full = _inside(r["rel"])
        flag = 1
        try:
            if full is None:
                raise ValueError("outside the library")
            make_poster(full, r["duration"], poster_path(r["id"]))
        except ValueError as exc:
            log.info("no poster id=%d err=%s", r["id"], exc)
            flag = -1
        with db.immediate(conn):
            conn.execute("UPDATE videos SET poster=? WHERE id=?", (flag, r["id"]))
    return len(rows)


def step(conn):
    """One turn of the scanner's loop: measure a batch, else make a batch of
    stills. Returns how many videos it touched; 0 means nothing is waiting."""
    global _tools, _resume_at
    if not enabled() or time.monotonic() < _resume_at:
        return 0
    try:
        from . import vidcopies  # it imports this module
        return probe_batch(conn) or poster_batch(conn) or vidcopies.print_batch(conn)
    except ToolsMissing as exc:
        _tools = False
        log.error("videos off: %s disappeared", exc)
    except Exception as exc:
        # never the photo scan's problem: wait, and let it run meanwhile
        _resume_at = time.monotonic() + FAIL_WAIT_S
        log.error("video step failed, retrying in %ds err=%s", FAIL_WAIT_S, f"{type(exc).__name__}: {exc}")
    return 0


# ------------------------------------------------------------- summary ----

def summary(conn):
    """For /api/summary: whether the tab is on, and what it holds."""
    if not config.VIDEOS:
        return {"enabled": False}
    n = conn.execute("SELECT count(*) FROM videos WHERE status='done' AND kept=0 AND duration <= ?",
                     (config.VIDEO_MAX_S,)).fetchone()[0]
    pending = conn.execute("SELECT count(*) FROM videos WHERE status='pending'").fetchone()[0]
    from . import vidcopies
    return {"enabled": True, "tools": available(), "maxS": config.VIDEO_MAX_S, "count": n, "pending": pending,
            "copies": vidcopies.summary(conn)}
