"""A copy of a video that any browser can play, made the first time it is
played and kept in a small cache.

The original is never served as it is. An iPhone clip is usually HEVC, which
most browsers outside Safari cannot play, and a .mov or .3gp container is a
gamble even when the codec is fine. So every clip goes out as MP4: an H.264
8-bit stream is copied across untouched (milliseconds), anything else is
re-encoded to H.264 at most CLIP_PX on its long side (a few seconds for a
five-second clip). Sound, when there is any, becomes AAC.

One ffmpeg at a time: the guest has two cores and the scanner beside it.
The cache is trimmed to CLIP_CACHE_MB, least recently played first.
"""
import logging
import os
import subprocess
import threading

from . import config

log = logging.getLogger("photosweep.clips")

TIMEOUT_S = 120
_lock = threading.Lock()
COPYABLE = {("h264", "yuv420p"), ("h264", "yuvj420p")}


class ClipError(Exception):
    pass


def clip_path(video_id):
    return os.path.join(config.CLIP_DIR, f"{video_id % 256:02x}", f"{video_id}.mp4")


def command(full, out, vcodec, pix_fmt, audio):
    """The ffmpeg command that makes `out` from `full`."""
    cmd = [config.FFMPEG, "-nostdin", "-v", "error", "-i", full, "-map", "0:v:0"]
    if audio:
        cmd += ["-map", "0:a:0?", "-c:a", "aac", "-b:a", "96k", "-ac", "2"]
    else:
        cmd += ["-an"]
    if (vcodec, pix_fmt) in COPYABLE:
        cmd += ["-c:v", "copy"]
    else:
        px = config.CLIP_PX
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                "-vf", f"scale=w='min({px},iw)':h='min({px},ih)':force_original_aspect_ratio=decrease"
                       ":force_divisible_by=2"]
    return cmd + ["-sn", "-dn", "-movflags", "+faststart", "-f", "mp4", "-y", out]


def ensure(row, full):
    """The path of a playable copy of this video, made now if there is none.
    `row` carries id, vcodec, pix_fmt and audio. Raises ClipError."""
    out = clip_path(row["id"])
    if _touch(out):
        return out
    with _lock:
        if _touch(out):  # made by the request that held the lock before us
            return out
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tmp = out + ".part"
        cmd = command(full, tmp, row["vcodec"], row["pix_fmt"], row["audio"])
        try:
            res = subprocess.run(cmd, capture_output=True, timeout=TIMEOUT_S, check=False)
        except FileNotFoundError:
            raise ClipError("ffmpeg is not installed")
        except subprocess.TimeoutExpired:
            _drop(tmp)
            raise ClipError("making a playable copy took too long")
        if res.returncode != 0 or not os.path.exists(tmp) or os.path.getsize(tmp) == 0:
            _drop(tmp)
            err = res.stderr.decode("utf-8", "replace").strip().splitlines()
            log.warning("clip failed id=%s err=%s", row["id"], (err[-1] if err else res.returncode))
            raise ClipError("this video could not be made playable")
        os.replace(tmp, out)
        trim()
    return out


def drop(video_id):
    """Forget the cached copy of a deleted video."""
    _drop(clip_path(video_id))


def _drop(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def _touch(path):
    """True when `path` exists; marks it as just played for the trim."""
    try:
        os.utime(path)
        return True
    except FileNotFoundError:
        return False


def trim(cap_mb=None):
    """Remove the least recently played copies until the cache fits. Returns
    how many were removed."""
    cap = (config.CLIP_CACHE_MB if cap_mb is None else cap_mb) * 1024 * 1024
    files = []
    for dirpath, _, names in os.walk(config.CLIP_DIR):
        for n in names:
            if not n.endswith(".mp4"):
                continue
            p = os.path.join(dirpath, n)
            try:
                st = os.stat(p)
            except FileNotFoundError:
                continue
            files.append((st.st_mtime, st.st_size, p))
    total = sum(f[1] for f in files)
    removed = 0
    for _, size, p in sorted(files):
        if total <= cap:
            break
        _drop(p)
        total -= size
        removed += 1
    return removed
