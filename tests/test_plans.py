"""Compilation plans: who is eligible, events found by date, no repeats,
the spread over days, and each kind's gates and titles."""
from datetime import date, datetime, timedelta

from photosweep import db, plans


def _db(tmp_path):
    return db.connect(str(tmp_path / "t.db"))


def _add(conn, rel, when, **kw):
    cols = {"rel": rel, "size": 1, "mtime": "x", "status": "done", "category": "photo",
            "width": 4000, "height": 3000, "taken": when, "clutter": 0, "blurry": 0, "sharpness": 30.0}
    cols.update(kw)
    keys = ",".join(cols)
    cur = conn.execute(f"INSERT INTO files ({keys}) VALUES ({','.join('?' * len(cols))})", list(cols.values()))
    return cur.lastrowid


def test_eligibility(tmp_path):
    c = _db(tmp_path)
    ok = _add(c, "a.jpg", "2024-03-04 10:00:00")
    _add(c, "clutter.jpg", "2024-03-04 10:01:00", clutter=1)
    _add(c, "blurry.jpg", "2024-03-04 10:02:00", blurry=1)
    kept = _add(c, "kept.jpg", "2024-03-04 10:03:00", clutter=1, kept=1)
    _add(c, "small.jpg", "2024-03-04 10:04:00", width=500)
    _add(c, "nodate.jpg", "")
    _add(c, "shot.png", "2024-03-04 10:05:00", category="screenshot")
    unasked = _add(c, "unasked.jpg", "2024-03-04 10:06:00", clutter=None, cpu_clutter_p=0.2, blurry=None)
    _add(c, "unasked-clutter.jpg", "2024-03-04 10:07:00", clutter=None, cpu_clutter_p=0.8)
    photos, _ = plans.load(c)
    assert set(photos) == {ok, kept, unasked}


def test_pick_skips_duplicates_and_bursts():
    t0 = datetime(2024, 3, 4, 10)
    ps = [plans.Photo(i, f"{i}.jpg", "", s, t0 + timedelta(seconds=sec))
          for i, s, sec in [(1, 3.0, 0), (2, 2.9, 5), (3, 2.5, 100), (4, 2.0, 200), (5, 1.0, 300)]]
    adj = {3: {4}, 4: {3}}
    got = [p.id for p in plans.pick(ps, 5, adj)]
    assert got == [1, 3, 5]   # 2 is a burst frame of 1; 4 is a duplicate of 3


def test_spread_shares_out_by_day():
    ps = []
    i = 0
    for day, n in ((1, 40), (2, 4), (3, 4)):
        for k in range(n):
            i += 1
            dt = datetime(2024, 3, day, 9) + timedelta(minutes=5 * k)
            ps.append(plans.Photo(i, f"{i}.jpg", dt.strftime("%Y-%m-%d %H:%M:%S"), 1.0 + k / 100, dt, dt.date()))
    got = plans.spread(ps, 12, {}, lambda p: p.day)
    by_day = {d: sum(1 for p in got if p.day.day == d) for d in (1, 2, 3)}
    assert len(got) == 12 and by_day[2] >= 2 and by_day[3] >= 2   # the busy day cannot take every slot
    assert [p.taken for p in got] == sorted(p.taken for p in got)


def _busy_day(c, day, n, start_h=9, step_min=7):
    for k in range(n):
        dt = datetime.combine(day, datetime.min.time()) + timedelta(hours=start_h, minutes=step_min * k)
        _add(c, f"{day}-{k}.jpg", dt.strftime("%Y-%m-%d %H:%M:%S"))


def test_events_found_by_busy_days(tmp_path):
    c = _db(tmp_path)
    for d in range(1, 29):           # a quiet month: one photo a day
        _add(c, f"q{d}.jpg", f"2024-02-{d:02d} 12:00:00")
    _busy_day(c, date(2024, 3, 4), 15)
    _busy_day(c, date(2024, 3, 6), 15)   # one quiet day between: still one event
    _busy_day(c, date(2024, 3, 20), 30)
    _busy_day(c, date(2024, 4, 1), 5)    # too few
    photos, adj = plans.load(c)
    got = {p.key: p for p in plans.events(photos, [], adj, date(2024, 5, 1))}
    assert set(got) == {"event:2024-03-04:2024-03-06", "event:2024-03-20:2024-03-20"}
    ev = got["event:2024-03-04:2024-03-06"]
    assert ev.title == "March 4 to 6, 2024" and ev.out_rel == "Events/2024-03-04 to 2024-03-06.mp4"
    assert 16 <= len(ev.photos) <= 30
    assert got["event:2024-03-20:2024-03-20"].out_rel == "Events/2024-03-20.mp4"
    # an event that ended yesterday is not made yet: more photos may still arrive
    early = {p.key for p in plans.events(photos, [], adj, date(2024, 3, 21))}
    assert early == {"event:2024-03-04:2024-03-06"}


def test_late_night_belongs_to_the_evening_before(tmp_path):
    c = _db(tmp_path)
    for d in range(1, 29):
        _add(c, f"q{d}.jpg", f"2024-02-{d:02d} 12:00:00")
    _busy_day(c, date(2024, 3, 4), 26, start_h=19, step_min=15)   # 19:00 to 01:15 the next morning
    photos, adj = plans.load(c)
    assert [p.key for p in plans.events(photos, [], adj, date(2024, 4, 1))] == ["event:2024-03-04:2024-03-04"]


def test_on_this_day(tmp_path):
    c = _db(tmp_path)
    for y in (2016, 2019, 2023):
        for k in range(4):
            _add(c, f"{y}-{k}.jpg", f"{y}-12-13 1{k}:00:00")
    _add(c, "this-year.jpg", "2026-12-13 10:00:00")
    _add(c, "day-only.jpg", "2020-12-13")
    photos, adj = plans.load(c)
    [p] = plans.on_this_day(photos, adj, date(2026, 12, 13))
    assert p.key == "otd:12-13" and p.title == "December 13" and p.out_rel == "On this day/12-13.mp4"
    assert all(x.day.year < 2026 for x in p.photos)
    assert sorted(set(p.captions.values())) == ["2016", "2019", "2020", "2023"]
    assert plans.on_this_day(photos, adj, date(2026, 12, 14)) == []


def test_month_and_year_wait_until_over(tmp_path):
    c = _db(tmp_path)
    for k in range(90):
        _add(c, f"m{k}.jpg", f"2025-11-{1 + k % 28:02d} {8 + k % 10:02d}:{k % 60:02d}:00")
    photos, adj = plans.load(c)
    assert plans.months(photos, [], adj, date(2025, 11, 30)) == []
    [m] = plans.months(photos, [], adj, date(2025, 12, 2))
    assert m.title == "November 2025" and m.out_rel == "Months/2025-11 November.mp4"
    assert plans.years_(photos, adj, date(2025, 12, 31)) == []
    [y] = plans.years_(photos, adj, date(2026, 1, 2))
    assert y.title == "2025" and list(y.captions.values()) == ["November"]


def test_people_need_a_name_and_enough_photos(tmp_path):
    c = _db(tmp_path)
    c.execute("INSERT INTO people (id, name, created_at) VALUES (1, 'Ana', 'x'), (2, 'Bo', 'x')")
    for k in range(40):
        fid = _add(c, f"p{k}.jpg", f"{2015 + k % 5}-06-0{1 + k % 9} 10:{k:02d}:00")
        c.execute("INSERT INTO faces (file_id, x, y, w, h, score, vec, person_id) VALUES (?, 0.4, 0.2, 0.2, 0.2, 0.9, x'00', 1)",
                  (fid,))
        if k < 5:
            c.execute("INSERT INTO faces (file_id, x, y, w, h, score, vec, person_id) VALUES (?, 0.1, 0.1, 0.1, 0.1, 0.9, x'00', 2)",
                      (fid,))
    photos, adj = plans.load(c)
    got = plans.people(photos, adj, {1: "Ana", 2: "Bo"}, date(2026, 1, 1))
    assert [p.key for p in got] == ["person:1"]
    p = got[0]
    assert p.out_rel == "People/Ana.mp4" and p.subtitle == "2015 to 2019" and p.focus_person == 1
    assert plans.people(photos, adj, {}, date(2026, 1, 1)) == []


def test_titles_and_names():
    d = date
    assert plans.date_range(d(2024, 3, 4), d(2024, 3, 4)) == "March 4, 2024"
    assert plans.date_range(d(2024, 3, 30), d(2024, 4, 2)) == "March 30 to April 2, 2024"
    assert plans.date_range(d(2024, 12, 30), d(2025, 1, 2)) == "December 30, 2024 to January 2, 2025"
    assert plans.safe_name("Ana/../Bo") == "Ana_.._Bo"
    assert plans.safe_name("...") == "unnamed"
