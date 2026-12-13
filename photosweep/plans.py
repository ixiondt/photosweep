"""What each compilation is of, and which pictures go in it.

Every plan is built from what the sweep already knows, with no model call:

    eligible   a photo (not clutter, not blurry, unless the owner pressed
               Keep), at least 600 px on its short side, with a known date
    score      Keep, named people in it, sharpness, a camera, sane exposure;
               a messaging forward counts against it
    no repeats a picture is skipped when it is a duplicate or look-alike of
               one already chosen (the Duplicates tab's pairs), or was taken
               within 20 seconds of one (a burst)
    spread     picks are shared out over the days (or years, or months) of
               the compilation by the square root of how many each has, so a
               busy afternoon cannot take every slot; then shown in time order

Kinds: `event` (a run of busy days, found by date: there is no place data),
`otd` (this calendar date in earlier years), `month`, `year`, and `person`
(one named person across the years). Each plan has a stable key; compile.py
decides which are due.
"""
import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

MIN_SHORT_SIDE = 600
BURST_S = 20
DAY_STARTS_H = 4             # a photo at 1 am belongs to the evening before
EVENT_DAY_MIN = 10           # a busy day has at least this many eligible photos...
EVENT_DAY_FACTOR = 3         # ...and this many times its year's median day
EVENT_MIN = 24               # an event has at least this many eligible photos
EVENT_GAP_DAYS = 2           # busy days this close are one event
EVENT_MAX_DAYS = 10          # longer runs are cut into pieces this long
EVENT_SETTLE_DAYS = 2        # an event is made once it ended this long ago
OTD_MIN, OTD_MIN_YEARS = 8, 2
MONTH_MIN, YEAR_MIN, PERSON_MIN = 30, 80, 30
CLIP_MIN_S = 3.0
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


@dataclass
class Photo:
    id: int
    rel: str
    taken: str
    score: float
    dt: datetime | None = None          # exact time, when known
    day: date | None = None             # the day it belongs to, when known
    month: str = ""                     # 'YYYY-MM'
    faces: list = field(default_factory=list)  # [(person_id or None, area, cx, cy)]


@dataclass
class Clip:
    id: int
    rel: str
    dt: datetime
    duration: float


@dataclass
class Plan:
    key: str
    kind: str
    title: str
    subtitle: str
    out_rel: str                        # under COMPILE_DIR
    created: str                        # ISO date-time: where it sits on a timeline
    photos: list                        # [Photo] in show order
    clips: list = field(default_factory=list)   # [Clip]
    captions: dict = field(default_factory=dict)  # photo id -> caption (chapter start)
    focus_person: int | None = None

    def picks_hash(self):
        ids = [f"p{p.id}" for p in self.photos] + [f"v{c.id}" for c in self.clips]
        return hashlib.sha256(",".join(ids).encode()).hexdigest()[:16]


# ------------------------------------------------------------- loading ----

ELIGIBLE_SQL = f"""
SELECT id, rel, taken, width, height, kept, sharpness, camera, name_hint, luma_dark, luma_bright
FROM files
WHERE status='done' AND category='photo' AND coalesce(taken, '') != ''
  AND min(coalesce(width, 0), coalesce(height, 0)) >= {MIN_SHORT_SIDE}
  AND (kept=1 OR (
        (clutter=0 OR (coalesce(clutter, -1)=-1 AND coalesce(cpu_clutter_p, 1) < 0.5))
    AND (blurry=0 OR (coalesce(blurry, -1)=-1 AND coalesce(cpu_blur_p, 0) < 0.5))))
"""


def _parse(taken):
    """(exact datetime or None, day or None, 'YYYY-MM')."""
    if len(taken) == 19:
        dt = datetime.strptime(taken, "%Y-%m-%d %H:%M:%S")
        return dt, (dt - timedelta(hours=DAY_STARTS_H)).date(), taken[:7]
    if len(taken) == 10:
        return None, date.fromisoformat(taken), taken[:7]
    return None, None, taken[:7]


def score(r, faces):
    s = 1.0
    if r["kept"]:
        s += 1.0
    named = {f[0] for f in faces if f[0] is not None}
    if named:
        s += 1.2 + 0.3 * min(len(named) - 1, 3)
    elif faces:
        s += 0.4
    sharp = r["sharpness"]
    s += 0.5 * (min(sharp / 40.0, 1.0) if sharp is not None else 0.5)
    if r["camera"]:
        s += 0.3
    if r["name_hint"]:
        s -= 0.5
    if (r["luma_dark"] or 0) > 0.4 or (r["luma_bright"] or 0) > 0.2:
        s -= 0.6
    if (r["width"] or 0) * (r["height"] or 0) >= 8_000_000:
        s += 0.2
    return s


def load(conn):
    """(photos by id, neighbours by id): every eligible photo, and which
    others each one must not appear beside."""
    faces = defaultdict(list)
    for f in conn.execute("SELECT file_id, person_id, x, y, w, h FROM faces WHERE ignored=0"):
        faces[f["file_id"]].append((f["person_id"], f["w"] * f["h"], f["x"] + f["w"] / 2, f["y"] + f["h"] / 2))
    photos = {}
    for r in conn.execute(ELIGIBLE_SQL):
        fs = faces.get(r["id"], [])
        dt, day, month = _parse(r["taken"])
        photos[r["id"]] = Photo(r["id"], r["rel"], r["taken"], score(r, fs), dt, day, month, fs)
    adj = defaultdict(set)
    for a, b in conn.execute("SELECT a, b FROM dup_pairs WHERE dist <= 24"):
        adj[a].add(b)
        adj[b].add(a)
    for a, b in conn.execute("SELECT a, b FROM embed_pairs WHERE sim >= 0.93"):
        adj[a].add(b)
        adj[b].add(a)
    return photos, adj


def load_clips(conn):
    out = []
    for r in conn.execute("SELECT id, rel, taken, duration FROM videos WHERE status='done' "
                          "AND live_of IS NULL AND duration >= ? AND length(coalesce(taken,''))=19",
                          (CLIP_MIN_S,)):
        out.append(Clip(r["id"], r["rel"], datetime.strptime(r["taken"], "%Y-%m-%d %H:%M:%S"), r["duration"]))
    return out


# ------------------------------------------------------------- picking ----

def pick(cands, n, adj, taken_ids=None, rank=None):
    """Up to n of `cands`, best first, skipping repeats of what is chosen."""
    rank = rank or (lambda p: p.score)
    chosen, banned = [], set(taken_ids or ())
    for p in sorted(cands, key=lambda p: (-rank(p), p.id)):
        if len(chosen) >= n:
            break
        if p.id in banned:
            continue
        if p.dt and any(c.dt and abs((c.dt - p.dt).total_seconds()) < BURST_S for c in chosen):
            continue
        chosen.append(p)
        banned |= adj.get(p.id, set())
        banned.add(p.id)
    return chosen


def spread(cands, n, adj, bucket, rank=None):
    """Up to n picks shared out over buckets by sqrt(size), best first within
    each, then topped up from what is left; returned in time order."""
    groups = defaultdict(list)
    for p in cands:
        groups[bucket(p)].append(p)
    weights = {k: math.sqrt(len(v)) for k, v in groups.items()}
    total = sum(weights.values()) or 1
    alloc = {k: max(1, int(n * w / total)) for k, w in weights.items()}
    chosen = []
    for k in sorted(groups, key=lambda k: (-weights[k], str(k))):
        room = n - len(chosen)
        if room <= 0:
            break
        got = pick(groups[k], min(alloc[k], room), adj, _banned(chosen, adj), rank)
        chosen += got
    if len(chosen) < n:
        chosen += pick(cands, n - len(chosen), adj, _banned(chosen, adj), rank)
    return sorted(chosen, key=lambda p: (p.taken, p.id))


def _banned(chosen, adj):
    out = set()
    for c in chosen:
        out.add(c.id)
        out |= adj.get(c.id, set())
    return out


def _clips_in(clips, start, end, n):
    """Up to n clips taken on days start..end, spaced evenly through them."""
    inside = sorted((c for c in clips if start <= (c.dt - timedelta(hours=DAY_STARTS_H)).date() <= end),
                    key=lambda c: c.dt)
    if len(inside) <= n:
        return inside
    step = len(inside) / n
    return [inside[int(i * step + step / 2)] for i in range(n)]


# ------------------------------------------------------------- titles ----

def date_range(start, end):
    if start == end:
        return f"{MONTHS[start.month - 1]} {start.day}, {start.year}"
    if start.year != end.year:
        return (f"{MONTHS[start.month - 1]} {start.day}, {start.year} to "
                f"{MONTHS[end.month - 1]} {end.day}, {end.year}")
    if start.month != end.month:
        return f"{MONTHS[start.month - 1]} {start.day} to {MONTHS[end.month - 1]} {end.day}, {end.year}"
    return f"{MONTHS[start.month - 1]} {start.day} to {end.day}, {end.year}"


def safe_name(name):
    keep = "".join(ch if ch.isalnum() or ch in " .,'()&-_" else "_" for ch in name).strip(" .")
    return keep[:80] or "unnamed"


# ------------------------------------------------------------- kinds ----

def events(photos, clips, adj, today):
    exact = [p for p in photos.values() if p.dt]
    by_day = defaultdict(list)
    for p in exact:
        by_day[p.day].append(p)
    per_year = defaultdict(list)
    for d, ps in by_day.items():
        per_year[d.year].append(len(ps))
    median = {y: sorted(v)[len(v) // 2] for y, v in per_year.items()}
    busy = sorted(d for d, ps in by_day.items()
                  if len(ps) >= max(EVENT_DAY_MIN, EVENT_DAY_FACTOR * median[d.year]))
    runs, cur = [], []
    for d in busy:
        if cur and (d - cur[-1]).days > EVENT_GAP_DAYS:
            runs.append(cur)
            cur = []
        cur.append(d)
    if cur:
        runs.append(cur)
    out = []
    for run in runs:
        for i in range(0, len(run), EVENT_MAX_DAYS):
            days = run[i:i + EVENT_MAX_DAYS]
            start, end = days[0], days[-1]
            if (today - end).days < EVENT_SETTLE_DAYS:
                continue
            cands = [p for d in by_day if start <= d <= end for p in by_day[d]]
            if len(cands) < EVENT_MIN:
                continue
            span = (end - start).days + 1
            n = max(16, min(40, round(12 + 4 * span + len(cands) / 12)))
            chosen = spread(cands, n, adj, lambda p: p.day)
            out.append(Plan(
                key=f"event:{start}:{end}", kind="event", title=date_range(start, end), subtitle="",
                out_rel=f"Events/{start}{'' if span == 1 else f' to {end}'}.mp4",
                created=f"{end}T20:00:00", photos=chosen,
                clips=_clips_in(clips, start, end, min(4, len(chosen) // 8))))
    return out


def on_this_day(photos, adj, today):
    md = (today.month, today.day)
    cands = [p for p in photos.values() if p.day and (p.day.month, p.day.day) == md and p.day.year < today.year]
    yrs = sorted({p.day.year for p in cands})
    if len(cands) < OTD_MIN or len(yrs) < OTD_MIN_YEARS:
        return []
    n = min(30, max(10, 5 * len(yrs)))
    chosen = spread(cands, n, adj, lambda p: p.day.year)
    return [Plan(key=f"otd:{today:%m-%d}", kind="otd", title=f"{MONTHS[today.month - 1]} {today.day}",
                 subtitle="On this day", out_rel=f"On this day/{today:%m-%d}.mp4",
                 created=f"{today}T09:00:00", photos=chosen,
                 captions=_chapters(chosen, lambda p: str(p.day.year)))]


def months(photos, clips, adj, today):
    by_month = defaultdict(list)
    for p in photos.values():
        by_month[p.month].append(p)
    out = []
    for m, cands in by_month.items():
        y, mo = int(m[:4]), int(m[5:7])
        nxt = date(y + (mo == 12), mo % 12 + 1, 1)
        if today < nxt + timedelta(days=1) or len(cands) < MONTH_MIN:
            continue
        n = min(30, 12 + len(cands) // 20)
        chosen = spread(cands, n, adj, lambda p: p.day or "?")
        last = nxt - timedelta(days=1)
        out.append(Plan(key=f"month:{m}", kind="month", title=f"{MONTHS[mo - 1]} {y}", subtitle="",
                        out_rel=f"Months/{m} {MONTHS[mo - 1]}.mp4", created=f"{last}T20:00:00",
                        photos=chosen, clips=_clips_in(clips, date(y, mo, 1), last, min(3, len(chosen) // 10))))
    return out


def years_(photos, adj, today):
    by_year = defaultdict(list)
    for p in photos.values():
        by_year[int(p.month[:4])].append(p)
    out = []
    for y, cands in by_year.items():
        if today < date(y + 1, 1, 2) or len(cands) < YEAR_MIN:
            continue
        n = min(60, 20 + len(cands) // 60)
        chosen = spread(cands, n, adj, lambda p: p.month)
        out.append(Plan(key=f"year:{y}", kind="year", title=str(y), subtitle="The year in pictures",
                        out_rel=f"Years/{y}.mp4", created=f"{y}-12-31T20:00:00", photos=chosen,
                        captions=_chapters(chosen, lambda p: MONTHS[int(p.month[5:7]) - 1])))
    return out


def people(photos, adj, names, today):
    """`names` is {person id: name}. One plan per person with enough photos."""
    by_person = defaultdict(list)
    for p in photos.values():
        for pid in {f[0] for f in p.faces if f[0] is not None}:
            by_person[pid].append(p)
    out = []
    for pid, cands in by_person.items():
        if pid not in names or len(cands) < PERSON_MIN:
            continue

        def rank(p, pid=pid):
            mine = max((f[1] for f in p.faces if f[0] == pid), default=0)
            return p.score + 1.5 * min(mine / 0.03, 1.0) - 0.3 * min(len(p.faces) - 1, 3)
        yrs = sorted({int(p.month[:4]) for p in cands})
        n = min(40, 12 + len(cands) // 25)
        bucket = (lambda p: p.month[:4]) if len(yrs) >= 3 else (lambda p: p.month)
        chosen = spread(cands, n, adj, bucket, rank)
        name = names[pid]
        sub = f"{yrs[0]} to {yrs[-1]}" if len(yrs) > 1 else str(yrs[0])
        out.append(Plan(key=f"person:{pid}", kind="person", title=name, subtitle=sub,
                        out_rel=f"People/{safe_name(name)}.mp4", created=f"{today}T09:00:00",
                        photos=chosen, focus_person=pid,
                        captions=_chapters(chosen, lambda p: p.month[:4]) if len(yrs) >= 3 else {}))
    return out


def _chapters(chosen, label):
    """{photo id: caption} on the first photo of each new label."""
    out, last = {}, None
    for p in chosen:
        lab = label(p)
        if lab != last:
            out[p.id] = lab
            last = lab
    return out


def all_plans(conn, today, kinds, names=None):
    photos, adj = load(conn)
    clips = load_clips(conn) if ({"event", "month"} & kinds) else []
    out = []
    if "otd" in kinds:
        out += on_this_day(photos, adj, today)
    if "event" in kinds:
        out += events(photos, clips, adj, today)
    if "month" in kinds:
        out += months(photos, clips, adj, today)
    if "year" in kinds:
        out += years_(photos, adj, today)
    if "person" in kinds and names:
        out += people(photos, adj, names, today)
    return out
