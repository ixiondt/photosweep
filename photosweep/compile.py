"""Make compilations: short videos with music from the library, put in the
user's Nextcloud under COMPILE_DIR. Meant for a nightly timer.

    python -m photosweep.compile              # one run: what is due, up to COMPILE_PER_RUN
    python -m photosweep.compile --dry-run    # what would be made, by kind; nothing rendered
    python -m photosweep.compile --key otd:12-13 [--keep-local]   # one plan, now

Off unless COMPILE=yes. A run, in order:

1. gives every picture and video a capture time (taken.py), once each;
2. registers the starter music, copies the owner's new tracks from
   COMPILE_MUSIC_DIR, and measures the tempo of any not measured yet;
3. builds every plan (plans.py) and keeps those due: never made, or (On
   this day) last made in an earlier year, or (a person) changed and last made
   30 days ago or more. A plan that failed three times is left alone;
4. renders them in order (today's On this day, then what happened most
   recently, then the back catalogue newest first) until COMPILE_PER_RUN are
   made or COMPILE_RUN_MINUTES have passed, and uploads each one.

Each upload replaces a file of the same name, which Nextcloud keeps as a
version; nothing is ever deleted. Every video made is an audit row.
"""
import argparse
import logging
import os
import shutil
import sys
import time
from datetime import date, datetime, timezone

from . import config, db, montage, music, nextcloud, plans, taken

log = logging.getLogger("photosweep.compile")

MAX_ATTEMPTS = 3
PERSON_REFRESH_DAYS = 30
RECENT_DAYS = 45


def _stopping():
    return False


def due(conn, plan_list, today):
    """The plans that should be made now, in the order to make them."""
    rows = {r["key"]: r for r in conn.execute("SELECT * FROM compilations")}
    out = []
    for p in plan_list:
        r = rows.get(p.key)
        if r is None:
            out.append(p)
            continue
        if r["status"] == "error":
            if r["attempts"] < MAX_ATTEMPTS:
                out.append(p)
            continue
        made = (r["made_at"] or "")[:10]
        if p.kind == "otd" and made[:4] < str(today.year):
            out.append(p)
        elif p.kind == "person" and r["picks"] != p.picks_hash() and made:
            if (today - date.fromisoformat(made)).days >= PERSON_REFRESH_DAYS:
                out.append(p)
    return sorted(out, key=lambda p: _priority(p, today))


def _priority(p, today):
    end = date.fromisoformat(p.created[:10])
    age = (today - end).days
    if p.kind == "otd":
        return (0, 0, p.key)
    if age <= RECENT_DAYS and p.kind in ("event", "month", "year"):
        return (1, age, p.key)
    if p.kind == "person":
        return (2, -len(p.photos), p.key)
    return (3, age, p.key)


def _focus(photo, person):
    """Where to zoom: the person's face, else the largest named face, else
    the largest face, else nothing."""
    faces = photo.faces
    if person is not None:
        mine = [f for f in faces if f[0] == person]
        if mine:
            f = max(mine, key=lambda f: f[1])
            return (f[2], f[3])
    named = [f for f in faces if f[0] is not None]
    pool = named or faces
    if pool:
        f = max(pool, key=lambda f: f[1])
        return (f[2], f[3])
    return None


def slides_for(plan, root):
    """The plan as montage slides, photos and clips merged in time order."""
    items = [(p.taken, "p", p) for p in plan.photos] + \
            [(c.dt.strftime("%Y-%m-%d %H:%M:%S"), "v", c) for c in plan.clips]
    items.sort(key=lambda t: (t[0], t[1]))
    out = []
    hold = config.COMPILE_SLIDE_S
    for _, kind, it in items:
        full = os.path.join(root, it.rel)
        if kind == "p":
            cap = plan.captions.get(it.id)
            out.append(montage.Slide("photo", full, focus=_focus(it, plan.focus_person),
                                     caption=cap, chapter=bool(cap) and bool(out)))
        else:
            start = max(0.0, it.duration / 2 - hold / 2)
            out.append(montage.Slide("video", full, start=start))
    return out


def utc(local_iso):
    """A local date-time ('YYYY-MM-DDTHH:MM:SS', COMPILE_TZ or the system's
    zone) as UTC with a Z, which is how an MP4 stores its creation time."""
    dt = datetime.fromisoformat(local_iso)
    zone = taken._zone()
    dt = dt.replace(tzinfo=zone) if zone else dt.astimezone()
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _upload(local, rel):
    password = config.read_secret(config.NC_SECRET_FILE)
    if not password or not config.nextcloud_configured():
        raise RuntimeError("no Nextcloud app password saved; the video was not uploaded")
    folder_rel = os.path.dirname(rel)
    with nextcloud.client(config.NC_USER, password) as c:
        nextcloud.make_folders(c, config.NC_BASE, config.NC_USER,
                               "/".join(x for x in (config.COMPILE_DIR, folder_rel) if x))
        status = nextcloud.upload(c, config.NC_BASE, config.NC_USER, config.COMPILE_DIR, rel, local)
    if status not in (201, 204):
        raise RuntimeError(f"upload answered {status}")


def _est_seconds(plan):
    """About how long the plan's video runs, at the default tempo."""
    n = len(plan.photos) + len(plan.clips)
    return sum(montage.holds(n, montage.Beat())) + montage.XFADE if n else 0.0


def make(conn, plan, keep_local=False):
    """Render and upload one plan, and record the outcome. True on success."""
    root = config.PICS_ROOT
    work = os.path.join(config.COMPILE_WORK, "render")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    slides = slides_for(plan, root)
    est = sum(montage.holds(len(slides), montage.Beat())) + montage.XFADE
    track = music.choose(conn, plan.kind, est)
    beat = montage.Beat(track["period"], track["offset"]) if track else montage.Beat()
    out = os.path.join(config.COMPILE_WORK, "last.mp4")
    started = time.monotonic()
    try:
        seconds = montage.render(slides, out, work, music=track["path"] if track else None, beat=beat,
                                 title=plan.title, subtitle=plan.subtitle, created=utc(plan.created),
                                 label=plan.title)
        if not keep_local:
            _upload(out, plan.out_rel)
    except Exception as exc:
        msg = f"{type(exc).__name__}: {str(exc)[:300]}"
        log.warning("compile failed key=%s err=%s", plan.key, msg)
        with db.immediate(conn):
            conn.execute(
                "INSERT INTO compilations (key, kind, title, out_rel, picks, status, error, attempts) "
                "VALUES (?, ?, ?, ?, ?, 'error', ?, 1) ON CONFLICT (key) DO UPDATE SET "
                "status='error', error=excluded.error, attempts=compilations.attempts+1",
                (plan.key, plan.kind, plan.title, plan.out_rel, plan.picks_hash(), msg))
        return False
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if track:
        music.mark_used(conn, track["path"])
    with db.immediate(conn):
        conn.execute(
            "INSERT INTO compilations (key, kind, title, out_rel, picks, status, error, attempts, made_at, "
            "seconds, track) VALUES (?, ?, ?, ?, ?, 'done', NULL, 0, ?, ?, ?) ON CONFLICT (key) DO UPDATE SET "
            "title=excluded.title, out_rel=excluded.out_rel, picks=excluded.picks, status='done', error=NULL, "
            "attempts=0, made_at=excluded.made_at, seconds=excluded.seconds, track=excluded.track",
            (plan.key, plan.kind, plan.title, plan.out_rel, plan.picks_hash(), db.now(), seconds,
             track["name"] if track else None))
        db.audit(conn, "compile", "compilation", {
            "key": plan.key, "out": None if keep_local else f"{config.COMPILE_DIR}/{plan.out_rel}",
            "photos": len(plan.photos), "clips": len(plan.clips), "seconds": round(seconds, 1),
            "render_s": round(time.monotonic() - started, 1)})
    if not keep_local:
        try:
            os.remove(out)
        except FileNotFoundError:
            pass
    log.info("made key=%s photos=%d clips=%d seconds=%.0f in %.0fs", plan.key, len(plan.photos),
             len(plan.clips), seconds, time.monotonic() - started)
    return True


def prepare(conn):
    """Steps 1 and 2: capture times and music."""
    n1 = taken.backfill(conn, config.PICS_ROOT, _stopping, "files")
    n2 = taken.backfill(conn, config.PICS_ROOT, _stopping, "videos")
    if n1 or n2:
        log.info("capture times: %d pictures, %d videos", n1, n2)
    music.ensure_schema(conn)
    music.scan_starter(conn, config.COMPILE_STARTER)
    password = config.read_secret(config.NC_SECRET_FILE)
    if password and config.nextcloud_configured() and config.COMPILE_MUSIC_DIR:
        try:
            with nextcloud.client(config.NC_USER, password) as c:
                got, gone = music.sync_own(conn, c, config.NC_BASE, config.NC_USER, config.COMPILE_MUSIC_DIR,
                                           os.path.join(config.COMPILE_WORK, "music"))
            if got or gone:
                log.info("own music: %d copied, %d removed", got, gone)
        except Exception as exc:  # the starter set still plays
            log.warning("own music not synced: %s", str(exc)[:200])
    music.measure(conn)


def _names(conn):
    return {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM people")}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="photosweep.compile")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--key", help="make this one plan now, due or not")
    ap.add_argument("--keep-local", action="store_true", help="leave the video in the work folder, no upload")
    ap.add_argument("--today", help="pretend it is this date (YYYY-MM-DD)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(levelname)s %(name)s %(message)s")
    if not config.COMPILE:
        print("compilations are off (COMPILE is not yes)")
        return 0
    os.makedirs(config.COMPILE_WORK, exist_ok=True)
    conn = db.connect(config.DB_PATH)
    today = date.fromisoformat(args.today) if args.today else datetime.now().date()
    prepare(conn)
    all_ = plans.all_plans(conn, today, config.COMPILE_KINDS, _names(conn))
    if args.key:
        chosen = [p for p in all_ if p.key == args.key]
        if not chosen:
            print(f"no plan with key {args.key}")
            return 2
        return 0 if make(conn, chosen[0], keep_local=args.keep_local) else 1
    todo = due(conn, all_, today)
    if args.dry_run:
        kinds = sorted({p.kind for p in all_})
        for k in kinds:
            ps = [p for p in all_ if p.kind == k]
            print(f"{k:7s} plans {len(ps):4d}  due {sum(1 for p in todo if p.kind == k):4d}  "
                  f"photos {sum(len(p.photos) for p in ps):6d}  clips {sum(len(p.clips) for p in ps):4d}  "
                  f"minutes {sum(_est_seconds(p) for p in ps) / 60:6.0f}")
        tracks = conn.execute("SELECT source, count(*) n FROM music GROUP BY source").fetchall()
        print("music " + ", ".join(f"{r['source']} {r['n']}" for r in tracks))
        print("next up: " + ", ".join(p.key if p.kind != "person" else "person" for p in todo[:8]))
        return 0
    deadline = time.monotonic() + config.COMPILE_RUN_MINUTES * 60
    made = failed = 0
    for p in todo:
        if made + failed >= config.COMPILE_PER_RUN or time.monotonic() > deadline:
            break
        if make(conn, p, keep_local=args.keep_local):
            made += 1
        else:
            failed += 1
    log.info("run done: %d made, %d failed, %d still due", made, failed, len(todo) - made - failed)
    return 1 if failed and not made else 0


if __name__ == "__main__":
    sys.exit(main())
