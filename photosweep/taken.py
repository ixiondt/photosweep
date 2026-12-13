"""When each picture and video was taken, as precisely as the file says.

Compilations need more than years.py's year: an event is a run of busy days,
On this day is a calendar date. So each row gets `taken`, one of

    'YYYY-MM-DD HH:MM:SS'   to the second (a camera name or the EXIF)
    'YYYY-MM-DD'            the day only (a date in the name with no time)
    'YYYY-MM'               the month only (a YYYY/MM folder)
    ''                      nothing found

in local time, as cameras record it. Sources, best first:

1. a date and time in the file name (20240304_153012.jpg, PXL_20240304_
   153012345.jpg, 2014-07-27 01.32.02.jpg): free, and phones write it from
   the same clock as the EXIF;
2. the EXIF capture time (DateTimeOriginal), or a video's own creation
   time, unless it disagrees with a year folder by more than a year (a camera
   whose clock was never set says 2000 or 1970);
3. a date in the name without a time;
4. the folders: YYYY/MM gives the month, which is enough for a month or a
   year compilation and for nothing finer.
"""
import json
import logging
import os
import re
import subprocess
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from PIL import Image

from . import config, db, years

log = logging.getLogger("photosweep.taken")

_DT = re.compile(
    r"(?<!\d)((?:19|20)\d\d)[-_.]?(0[1-9]|1[0-2])[-_.]?(0[1-9]|[12]\d|3[01])"
    r"[-_ T.]{1,2}([01]\d|2[0-3])[-_.:]?([0-5]\d)[-_.:]?([0-5]\d)")
_D = re.compile(r"(?<!\d)((?:19|20)\d\d)[-_.]?(0[1-9]|1[0-2])[-_.]?(0[1-9]|[12]\d|3[01])(?!\d)")
_YEAR = re.compile(r"(?:19|20)\d\d")
_MONTH = re.compile(r"0[1-9]|1[0-2]")
_EXIF_IFD = 0x8769
_EXIF_TAKEN = 36867
_EXIF_DATETIME = 306


def _valid(y, mo, d, h=0, mi=0, s=0):
    try:
        dt = datetime(int(y), int(mo), int(d), int(h), int(mi), int(s))
    except ValueError:
        return None
    return dt if years._sane(dt.year) else None


def of_name(name):
    """(value, exact) from a file name: a date and time, a date, or (None, False)."""
    m = _DT.search(name)
    if m:
        dt = _valid(*m.groups())
        if dt:
            return dt.strftime("%Y-%m-%d %H:%M:%S"), True
    m = _D.search(name)
    if m:
        dt = _valid(*m.groups())
        if dt:
            return dt.strftime("%Y-%m-%d"), False
    return None, False


def of_folders(rel):
    """'YYYY-MM' from a YYYY/MM folder pair, 'YYYY' marker None otherwise."""
    *folders, _ = rel.split("/")
    for a, b in zip(folders, folders[1:]):
        if _YEAR.fullmatch(a) and years._sane(int(a)) and _MONTH.fullmatch(b):
            return f"{a}-{b}"
    return None


def _folder_year(rel):
    *folders, _ = rel.split("/")
    for seg in folders:
        if _YEAR.fullmatch(seg) and years._sane(int(seg)):
            return int(seg)
    return None


def _parse_exif_time(raw):
    s = str(raw or "").strip("\x00 ")
    m = re.match(r"(\d{4})[:-](\d\d)[:-](\d\d)[ T](\d\d):(\d\d):(\d\d)", s)
    return _valid(*m.groups()) if m else None


def of_exif(full):
    """The EXIF capture time of the still at `full`, or None. Never raises."""
    try:
        with Image.open(full) as img:
            exif = img.getexif()
            raw = exif.get_ifd(_EXIF_IFD).get(_EXIF_TAKEN) or exif.get(_EXIF_DATETIME)
    except Exception:  # an unreadable or odd file is that file's problem
        return None
    return _parse_exif_time(raw)


def _zone():
    try:
        return ZoneInfo(config.COMPILE_TZ) if config.COMPILE_TZ else None
    except ZoneInfoNotFoundError:
        log.warning("COMPILE_TZ %r is not a known zone; using the system's", config.COMPILE_TZ)
        return None


def of_video(full):
    """A video's own creation time in local time, or None. An iPhone's
    `com.apple.quicktime.creationdate` already carries its zone; the plain
    `creation_time` is UTC and is turned into COMPILE_TZ (else the system's)."""
    try:
        res = subprocess.run([config.FFPROBE, "-v", "error", "-show_entries", "format_tags",
                              "-of", "json", full], capture_output=True, timeout=60)
        tags = json.loads(res.stdout or b"{}").get("format", {}).get("tags", {})
    except (subprocess.SubprocessError, ValueError, OSError):
        return None
    tags = {k.lower(): v for k, v in tags.items()}
    apple = tags.get("com.apple.quicktime.creationdate")
    if apple:
        dt = _parse_exif_time(apple)  # its local wall time, before the offset
        if dt:
            return dt
    raw = tags.get("creation_time")
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    if dt.year < 1990:  # a zeroed header says 1904 or 1970
        return None
    local = dt.astimezone(_zone()) if _zone() else dt.astimezone()
    return _valid(local.year, local.month, local.day, local.hour, local.minute, local.second)


def resolve(rel, full, video=False):
    """The value to store for one picture or video (see the module doc)."""
    name = rel.rsplit("/", 1)[-1]
    value, exact = of_name(name)
    if exact:
        return value
    dt = of_video(full) if video else of_exif(full)
    fy = _folder_year(rel)
    if dt and (fy is None or abs(dt.year - fy) <= 1):
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    if value:
        return value
    return of_folders(rel) or ""


def backfill(conn, root, stopping, table="files", batch=500):
    """Give `taken` to every live row without one. Returns how many were set."""
    if table not in ("files", "videos"):
        raise ValueError(table)
    live = db.LIVE if table == "files" else "status='done'"
    real_root = os.path.realpath(root)
    done = 0
    while not stopping():
        rows = conn.execute(f"SELECT id, rel FROM {table} WHERE taken IS NULL AND {live} LIMIT ?",
                            (batch,)).fetchall()
        if not rows:
            break
        sets = []
        for r in rows:
            full = os.path.realpath(os.path.join(root, r["rel"]))
            if not full.startswith(real_root + os.sep):
                sets.append(("", r["id"]))
                continue
            sets.append((resolve(r["rel"], full, video=(table == "videos")), r["id"]))
        with db.immediate(conn):
            conn.executemany(f"UPDATE {table} SET taken=? WHERE id=? AND taken IS NULL", sets)
        done += len(sets)
    return done
