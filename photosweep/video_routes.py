"""The Videos tab's routes: the list, a video's still, the video itself (as a
browser-playable copy, clips.py), Keep and Delete. Every route needs an
operator; every write passes gate.mutation and writes an audit row."""
import logging
import os

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from . import clips, config, db, videos
from . import years as _years
from .gate import api_error, conn, ids_from, mutation, operator
from .writes import DELETE_MAX, _delete_batch

router = APIRouter()
log = logging.getLogger("photosweep.web")
PAGE_MAX = 200
KINDS = {
    "all": "1=1",
    "live": "live_of IS NOT NULL",
    "clip": "live_of IS NULL",
}
COLS = "id, rel, size, duration, width, height, audio, year, live_of, kept, poster"


def _bound(max_s):
    """The length cut the page asked for, never above VIDEO_MAX_S."""
    try:
        v = float(max_s)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="max_s must be a number")
    if not v > 0:  # also refuses NaN
        raise HTTPException(status_code=400, detail="max_s must be above 0")
    return min(v, config.VIDEO_MAX_S)


@router.get("/api/videos")
def list_videos(request: Request, offset: int = 0, limit: int = 120, max_s: str = "",
                kind: str = "all", kept: int = 0, year: str = "all"):
    """Short videos, shortest first: the accidental half-second ones lead."""
    operator(request)
    if not config.VIDEOS:
        raise HTTPException(status_code=404, detail="videos are turned off")
    if kind not in KINDS:
        raise HTTPException(status_code=400, detail="unknown kind")
    yr = _years.where(year)
    if yr is None:
        raise HTTPException(status_code=400, detail="unknown year")
    yr_where, yr_args = yr
    cut = _bound(max_s) if max_s else config.VIDEO_MAX_S
    limit = max(1, min(int(limit), PAGE_MAX))
    offset = max(0, int(offset))
    base = "status='done' AND kept=? AND duration <= ?"
    args = [1 if kept else 0, cut]
    c = conn()
    k = c.execute(f"SELECT count(*), count(live_of) FROM videos WHERE {base} AND {yr_where}",
                  [*args, *yr_args]).fetchone()
    kinds = {"all": k[0], "live": k[1], "clip": k[0] - k[1]}
    years = {}
    for y, n in c.execute(f"SELECT coalesce(year, 0), count(*) FROM videos WHERE {base} AND {KINDS[kind]} "
                          "GROUP BY 1", args):
        years["none" if not y else str(y)] = n
    where = f"{base} AND {KINDS[kind]} AND {yr_where}"
    rows = c.execute(f"SELECT {COLS} FROM videos WHERE {where} ORDER BY duration, rel LIMIT ? OFFSET ?",
                     [*args, *yr_args, limit, offset]).fetchall()
    return {"items": [dict(r) for r in rows], "total": kinds[kind], "offset": offset, "kinds": kinds,
            "years": years, "maxS": config.VIDEO_MAX_S, "cut": cut}


def _video(video_id):
    r = conn().execute("SELECT id, rel, status, vcodec, pix_fmt, audio FROM videos WHERE id=?",
                       (video_id,)).fetchone()
    if r is None or r["status"] not in ("done", "deleting"):
        raise HTTPException(status_code=404, detail="no such video")
    return r


@router.get("/vposter/{video_id}")
def poster(request: Request, video_id: int):
    operator(request)
    _video(video_id)
    path = videos.poster_path(video_id)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="no still yet")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})


@router.get("/video/{video_id}")
async def play(request: Request, video_id: int):
    """The video as MP4, made playable on first use. FileResponse answers
    Range requests, which is how a browser seeks and loops a <video>."""
    operator(request)
    r = _video(video_id)
    full = videos._inside(r["rel"])
    if full is None or not os.path.exists(full):
        raise HTTPException(status_code=404, detail="the original is no longer there")
    try:
        path = await run_in_threadpool(clips.ensure, dict(r), full)
    except clips.ClipError as exc:
        return api_error(422, "VIDEO_UNPLAYABLE", str(exc), trace=getattr(request.state, "trace", None))
    return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "private, max-age=3600"})


@router.post("/api/videos/keep")
async def keep(request: Request):
    who, body = await mutation(request)
    ids = ids_from(body, DELETE_MAX)
    flag = 1 if body.get("keep", True) else 0
    c = conn()
    marks = ",".join("?" * len(ids))
    with db.immediate(c):
        n = c.execute(f"UPDATE videos SET kept=?, kept_at=? WHERE status='done' AND id IN ({marks})",
                      [flag, db.now(), *ids]).rowcount
        db.audit(c, who, "video-keep" if flag else "video-unkeep", {"ids": ids, "n": n})
    return {"updated": n}


@router.post("/api/videos/delete")
async def delete(request: Request):
    """To the Nextcloud trash, one at a time, as photos go (writes._delete_batch)."""
    who, body = await mutation(request)
    ids = ids_from(body, DELETE_MAX)
    password = config.read_secret(config.NC_SECRET_FILE)
    if not password or not config.nextcloud_configured():
        return api_error(409, "NEXTCLOUD_NOT_CONFIGURED", "Save a Nextcloud app password first.")
    res = await run_in_threadpool(_delete_batch, who, ids, password, "videos")
    failed = set(res["failedIds"])
    for i in ids:
        if i not in failed:
            clips.drop(i)  # the playable copy of a deleted video is not kept
    return res
