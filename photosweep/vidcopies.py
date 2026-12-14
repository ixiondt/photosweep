"""Video copies: one clip kept more than once. Usually it was re-encoded on
the way (a WhatsApp forward, an export, a re-import), so the bytes, the size
and the frame size all differ and only what the clip shows is the same.
Comparing bytes finds almost none of them; comparing frames finds them.

Two steps:

    print_batch   five tiny fingerprints per video, from frames at fixed
                  points of its length (10%, 30%, 50%, 70%, 90%)
    groups        videos whose length, shape and every frame agree

Only a video that could have a partner is fingerprinted: another one of the
same length (within LEN_ABS seconds or LEN_REL of it) and the same shape
(within ASPECT_TOL). A copy keeps its length to the millisecond; two
different clips almost never agree on all five frames as well.

A frame with nearly no detail (black, a pocket, a ceiling) says nothing about
which clip it came from, so it is not evidence: a pair needs MIN_EVIDENCE
frames with detail that agree, and no frame that disagrees.

Live Photo motion clips are left out. Their still is a photo, and Duplicates
decides about the photo; a motion clip whose still goes stops being one and
is looked at here like any other video.

The best copy of a group is the one kept, else the most pixels (an original
beats its forward), then the larger file, then one with sound, then a name
that does not say copy, then the older. The others are its extras, unless
kept: Keep in the Videos tab means never offer it for deletion.
"""
import logging
import os
import subprocess

from . import config, db, videos
from .dupes import _COPY_NAME, _Sets

log = logging.getLogger("photosweep.vidcopies")

FRACTIONS = (0.1, 0.3, 0.5, 0.7, 0.9)
LEN_ABS = 0.25      # seconds
LEN_REL = 0.01      # of the longer one
ASPECT_TOL = 0.04   # width/height, relative
MIN_S = 1.0         # shorter than this is a blink: nothing to compare
FRAME_BITS = 10     # most differing bits of 64 in one frame's hash
LUMA_TOL = 24       # most difference in a frame's mean brightness (0-255)
FLAT = 6.0          # a frame whose brightness varies less than this is blank
MIN_EVIDENCE = 3
FRAME_TIMEOUT_S = 60
BATCH = 4
UNPRINTABLE = ""    # vprint for a video no frame could be read from


# ---------------------------------------------------------- fingerprint ----

def frame_print(pixels):
    """(hash, mean, spread) of one 9x8 grey frame, 72 bytes: the hash says,
    for each of 8 rows, which of each pair of neighbours is brighter."""
    if len(pixels) != 72:
        raise ValueError("a frame is 72 grey pixels")
    h = 0
    for row in range(8):
        line = pixels[row * 9:(row + 1) * 9]
        for col in range(8):
            h = (h << 1) | (line[col] > line[col + 1])
    mean = sum(pixels) / 72
    spread = (sum((p - mean) ** 2 for p in pixels) / 72) ** 0.5
    return h, mean, spread


def encode(frames):
    return ";".join(f"{h:016x}:{m:.1f}:{s:.1f}" for h, m, s in frames)


def decode(text):
    """The frames of a stored print, or None for none or a damaged one."""
    if not text:
        return None
    try:
        out = []
        for part in text.split(";"):
            h, m, s = part.split(":")
            out.append((int(h, 16), float(m), float(s)))
    except ValueError:
        return None
    return out if len(out) == len(FRACTIONS) else None


def grab(full, at):
    """One frame at `at` seconds as 72 grey bytes, rotation applied."""
    cmd = [config.FFMPEG, "-nostdin", "-v", "error", "-ss", f"{at:.3f}", "-i", full, "-frames:v", "1",
           "-vf", "scale=9:8:flags=area,format=gray", "-f", "rawvideo", "-"]
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=FRAME_TIMEOUT_S, check=False)
    except FileNotFoundError:
        raise videos.ToolsMissing(config.FFMPEG)
    except subprocess.TimeoutExpired:
        raise ValueError("ffmpeg took too long")
    if out.returncode != 0 or len(out.stdout) != 72:
        raise ValueError("no frame")
    return out.stdout


def fingerprint(full, duration):
    return [frame_print(grab(full, duration * f)) for f in FRACTIONS]


# ----------------------------------------------------------- candidates ----

def _eligible(conn):
    return conn.execute(
        "SELECT id, rel, size, mtime, duration, width, height, audio, year, kept, poster, vprint FROM videos "
        "WHERE status='done' AND live_of IS NULL AND duration >= ? AND width > 0 AND height > 0 "
        "ORDER BY duration, id", (MIN_S,)).fetchall()


def _aspect_ok(a, b):
    ra, rb = a["width"] / a["height"], b["width"] / b["height"]
    return abs(ra - rb) <= ASPECT_TOL * max(ra, rb)


def _pairs(rows):
    """(i, j) for every two rows, sorted by length, close enough in length and
    shape to be copies. The window only grows with the longer one's length,
    so the inner loop can stop at the first that is too long."""
    for i, a in enumerate(rows):
        for j in range(i + 1, len(rows)):
            b = rows[j]
            if b["duration"] - a["duration"] > max(LEN_ABS, LEN_REL * b["duration"]):
                break
            if _aspect_ok(a, b):
                yield i, j


def candidates(rows):
    """The ids among `rows` (sorted by length) that have a possible partner."""
    out = set()
    for i, j in _pairs(rows):
        out.add(rows[i]["id"])
        out.add(rows[j]["id"])
    return out


def print_batch(conn, batch=BATCH):
    """Fingerprint up to `batch` candidates that have no print yet, and give
    each a still if it has none (long videos are not given one otherwise, and
    the Copies view shows them). Returns how many were tried."""
    rows = _eligible(conn)
    want = candidates(rows)
    todo = [r for r in rows if r["id"] in want and r["vprint"] is None][:batch]
    for r in todo:
        full = videos._inside(r["rel"])
        try:
            if full is None:
                raise ValueError("outside the library")
            text = encode(fingerprint(full, r["duration"]))
        except ValueError as exc:
            log.info("no fingerprint id=%d err=%s", r["id"], exc)
            text = UNPRINTABLE
        poster = r["poster"]
        if poster == 0 and full is not None:
            try:
                videos.make_poster(full, r["duration"], videos.poster_path(r["id"]))
                poster = 1
            except ValueError:
                poster = -1
        with db.immediate(conn):
            conn.execute("UPDATE videos SET vprint=?, poster=? WHERE id=? AND status='done'",
                         (text, poster, r["id"]))
    return len(todo)


# --------------------------------------------------------------- groups ----

def same(a, b):
    """True when two prints are the same clip: no frame disagrees, and at least
    MIN_EVIDENCE frames with detail agree."""
    evidence = 0
    for (ha, ma, sa), (hb, mb, sb) in zip(a, b):
        flat_a, flat_b = sa < FLAT, sb < FLAT
        if flat_a != flat_b or abs(ma - mb) > LUMA_TOL:
            return False
        if flat_a:
            continue
        if bin(ha ^ hb).count("1") > FRAME_BITS:
            return False
        evidence += 1
    return evidence >= MIN_EVIDENCE


def keeper_key(r):
    return (-(r["kept"] or 0), -((r["width"] or 0) * (r["height"] or 0)), -(r["size"] or 0),
            -(r["audio"] or 0), bool(_COPY_NAME.search(os.path.basename(r["rel"]))), r["mtime"] or "", r["id"])


def groups(conn):
    """Every group of copies, as {"best": row, "extras": [rows], "kept": [rows]},
    those with the most to free first. A member must match the best copy
    itself, not only some other member, so a chain of near misses cannot pull
    in a different clip. A group with nothing to delete is left out."""
    rows = [r for r in _eligible(conn) if r["vprint"]]
    prints = [decode(r["vprint"]) for r in rows]
    uf = _Sets()
    for i, j in _pairs(rows):
        if prints[i] and prints[j] and same(prints[i], prints[j]):
            uf.union(i, j)
    members = {}
    for i in range(len(rows)):
        if i in uf.parent:
            members.setdefault(uf.find(i), []).append(i)
    out = []
    for idx in members.values():
        idx.sort(key=lambda i: keeper_key(rows[i]))
        best = idx[0]
        twins = [i for i in idx[1:] if same(prints[best], prints[i])]
        extras = [dict(rows[i]) for i in twins if not rows[i]["kept"]]
        if not extras:
            continue
        out.append({"best": dict(rows[best]), "extras": extras,
                    "kept": [dict(rows[i]) for i in twins if rows[i]["kept"]]})
    out.sort(key=lambda g: (-sum(x["size"] for x in g["extras"]), g["best"]["id"]))
    return out


def extras(all_groups):
    return [x["id"] for g in all_groups for x in g["extras"]]


def summary(conn):
    """For /api/summary: how many extras, and how much is left to fingerprint."""
    all_groups = groups(conn)
    rows = _eligible(conn)
    want = candidates(rows)
    left = sum(1 for r in rows if r["id"] in want and r["vprint"] is None)
    return {"groups": len(all_groups), "extras": len(extras(all_groups)),
            "bytes": sum(x["size"] for g in all_groups for x in g["extras"]), "printing": left}
