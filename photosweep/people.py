"""The People routes: groups to name, people, their faces, and the owner's
answers. Every read needs an operator; every write passes gate.mutation and
writes an audit row with it (ids and counts, never a name: the log outlives
`faces --forget`). With FACES off every route says 404.

Only /api/people/delete touches a picture: the owner's reviewed choice, sent
to the Nextcloud trash by the same code as every other delete. The models are
never loaded in this process; faces.py does the grouping and guessing.

Groups are rebuilt as the scan goes, under an open page. So naming and ignoring
take the face ids the page showed, never a group id.
"""
import math
import os

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from . import config, db, facenet, faces, writes
from .gate import api_error, conn, ids_from, mutation, operator

router = APIRouter()
IDS_MAX = 500
GROUP_MAX = 20000  # a whole group's face ids in one request
PAGE_MAX = 200
NAME_MAX = 60
COVERS = 6

# Groups at least half of which are guessed to be one person: one question for
# the group, not one for each face.
LIKELY = ("SELECT g.group_id FROM faces g WHERE g.group_id IS NOT NULL AND g.person_id IS NULL AND g.ignored = 0 "
          "AND g.file_id IN (SELECT id FROM files WHERE " + db.LIVE + ") GROUP BY g.group_id "
          "HAVING count(*) >= :least AND 2 * sum(g.guess_id IS :id) >= count(*)")
KINDS = {  # what a list of faces can hold: which faces, whether one is twice in a picture, and the order
    "group": ("f.group_id = :id AND f.person_id IS NULL AND f.ignored = 0",
              "EXISTS (SELECT 1 FROM faces o WHERE o.file_id = f.file_id AND o.id != f.id AND o.group_id = f.group_id "
              "AND o.person_id IS NULL AND o.ignored = 0)", "twice DESC, f.group_rank DESC"),  # doubtful first
    "person": ("f.person_id = :id",
               "EXISTS (SELECT 1 FROM faces o WHERE o.file_id = f.file_id AND o.id != f.id AND o.person_id = f.person_id)",
               "twice DESC, f.id"),
    "guess": (f"f.guess_id = :id AND f.person_id IS NULL AND f.ignored = 0 "
              f"AND (f.group_id IS NULL OR f.group_id NOT IN ({LIKELY}))",
              "0", "(f.guess_alt IS NOT NULL), f.guess_sim DESC, f.id"),
}


def _on():
    if not config.FACES:
        raise HTTPException(status_code=404, detail="People is switched off")


def _name(body):
    name = body.get("name")
    name = " ".join(name.split()) if isinstance(name, str) else ""
    if not name or len(name) > NAME_MAX or not name.isprintable():
        raise HTTPException(status_code=400, detail=f"a name is 1 to {NAME_MAX} characters")
    if "/" in name or "\\" in name or name in (".", ".."):
        raise HTTPException(status_code=400, detail="a name cannot hold a slash")  # it becomes a folder in Nextcloud
    return name


def _id(body, key):
    v = body.get(key)
    if not isinstance(v, int) or isinstance(v, bool):
        raise HTTPException(status_code=400, detail=f"{key} must be an id")
    return v


def _person(c, person_id):
    r = c.execute("SELECT id, name FROM people WHERE id=?", (person_id,)).fetchone()
    if r is None:
        raise HTTPException(status_code=404, detail="no such person")
    return r


def _person_for(c, name):
    """The person of that name, made if new. (id, name as first typed, is new)"""
    r = c.execute("SELECT id, name FROM people WHERE name=?", (name,)).fetchone()
    if r:
        return r["id"], r["name"], False
    return c.execute("INSERT INTO people (name, created_at) VALUES (?,?)", (name, db.now())).lastrowid, name, True


def _groups(c, limit, offset):
    """Groups of faces still on disk and unnamed, largest first."""
    where = f"{faces.UNNAMED} AND f.group_id IS NOT NULL AND {faces.ON_DISK}"
    rows = c.execute(f"SELECT f.group_id gid, count(*) n, count(DISTINCT f.file_id) pics FROM faces f WHERE {where} "
                     "GROUP BY f.group_id HAVING n >= ? ORDER BY n DESC, gid LIMIT ? OFFSET ?",
                     (config.FACE_GROUP_MIN, limit, offset)).fetchall()
    return [_group(c, r) for r in rows]


def _group_ids(c, gid):
    return [x["id"] for x in c.execute(f"SELECT f.id FROM faces f WHERE f.group_id=? AND {faces.UNNAMED} "
                                       f"AND {faces.ON_DISK} ORDER BY f.group_rank", (gid,))]


def _group(c, r):
    ids = _group_ids(c, r["gid"])
    # from the most typical to the least, so a stranger mixed in shows here
    step = (len(ids) - 1) / max(1, min(COVERS, len(ids)) - 1)
    return {"id": r["gid"], "faces": r["n"], "pictures": r["pics"], "ids": ids,
            "covers": [ids[round(i * step)] for i in range(min(COVERS, len(ids)))]}


def _group_now(c, gid, face):
    """The group `gid`, or once it has been rebuilt, the one `face` is in now."""
    if not face or c.execute(f"SELECT 1 FROM faces f WHERE f.group_id=? AND {faces.UNNAMED} LIMIT 1", (gid,)).fetchone():
        return gid
    r = c.execute(f"SELECT f.group_id g FROM faces f WHERE f.id=? AND {faces.UNNAMED}", (face,)).fetchone()
    return r["g"] if r and r["g"] else gid


def _chunks(ids, n=500):
    return (ids[i:i + n] for i in range(0, len(ids), n))


def _marks(ids):
    return ",".join("?" * len(ids))


def _faces_body(body):
    return ids_from({"ids": body.get("faces")}, GROUP_MAX)


def _unnamed(c, ids):
    return [r["id"] for part in _chunks(ids) for r in c.execute(
        f"SELECT f.id FROM faces f WHERE f.id IN ({_marks(part)}) AND {faces.UNNAMED}", part)]


def group_count(c):
    return c.execute(f"SELECT count(*) FROM (SELECT 1 FROM faces f WHERE {faces.UNNAMED} AND f.group_id IS NOT NULL "
                     f"AND {faces.ON_DISK} GROUP BY f.group_id HAVING count(*) >= ?)",
                     (config.FACE_GROUP_MIN,)).fetchone()[0]


# ---------------------------------------------------------------- read ----

@router.get("/api/people")
def people(request: Request):
    """Everyone named, and how far the face scan has got."""
    operator(request)
    _on()
    c = conn()
    total, done = c.execute(f"SELECT count(*), count(face_scan) FROM files WHERE {faces.WANTED}").fetchone()
    n = {r[0]: r for r in c.execute(
        f"SELECT f.person_id, count(*) n, count(DISTINCT f.file_id) pics FROM faces f "
        f"WHERE f.person_id IS NOT NULL AND {faces.ON_DISK} GROUP BY f.person_id")}
    g = {r[0]: r[1] for r in c.execute(
        f"SELECT f.guess_id, count(*) FROM faces f WHERE f.guess_id IS NOT NULL AND {faces.UNNAMED} "
        f"AND {faces.ON_DISK} GROUP BY f.guess_id")}
    cover = {r["person_id"]: r["id"] for r in c.execute(
        # the largest of the face boxes: the clearest crop. Bare columns follow max() in SQLite.
        f"SELECT f.person_id, f.id, max(f.w * f.h * f.score) FROM faces f "
        f"WHERE f.person_id IS NOT NULL AND {faces.ON_DISK} GROUP BY f.person_id")}
    out = [{"id": p["id"], "name": p["name"], "faces": n[p["id"]]["n"] if p["id"] in n else 0,
            "pictures": n[p["id"]]["pics"] if p["id"] in n else 0, "cover": cover.get(p["id"]),
            "guesses": g.get(p["id"], 0)} for p in c.execute("SELECT id, name FROM people")]
    out.sort(key=lambda p: (-p["pictures"], p["name"].lower()))
    unnamed = c.execute(f"SELECT count(*) FROM faces f WHERE {faces.UNNAMED} AND {faces.ON_DISK}").fetchone()[0]
    ign = c.execute("SELECT coalesce(sum(ignored = 1), 0), coalesce(sum(ignored = 2), 0) FROM faces").fetchone()
    return {"people": out, "scan": {"total": total, "done": done}, "groups": group_count(c), "unnamed": unnamed,
            "ignored": {"yours": ign[0], "matched": ign[1]}}


@router.get("/api/people/groups")
def groups(request: Request, offset: int = 0, limit: int = 24):
    operator(request)
    _on()
    return {"groups": _groups(conn(), max(1, min(int(limit), 60)), max(0, int(offset))), "total": group_count(conn())}


@router.get("/api/people/faces")
def face_list(request: Request, kind: str, id: int, face: int = 0, offset: int = 0, limit: int = 120):
    """The faces of a group, of a person, or guessed to be a person. For a
    group, `ids` is every face of it and `face` finds it again after a rebuild."""
    operator(request)
    _on()
    if kind not in KINDS:
        raise HTTPException(status_code=400, detail="unknown kind")
    where, twice, order = KINDS[kind]
    where = f"{where} AND {faces.ON_DISK}"
    c = conn()
    if kind == "group":
        id = _group_now(c, id, face)
    arg = {"id": id, "least": config.FACE_GROUP_MIN, "n": max(1, min(int(limit), PAGE_MAX)), "o": max(0, int(offset))}
    total = c.execute(f"SELECT count(*) FROM faces f WHERE {where}", arg).fetchone()[0]
    rows = c.execute(f"SELECT f.id, f.file_id, f.x, f.y, f.w, f.h, round(100 * f.guess_sim) sim, a.name alt, p.year, "
                     f"{twice} twice FROM faces f "
                     "JOIN files p ON p.id = f.file_id LEFT JOIN people a ON a.id = f.guess_alt "
                     f"WHERE {where} ORDER BY {order} LIMIT :n OFFSET :o", arg).fetchall()
    out = {"id": id, "faces": [dict(r) for r in rows], "total": total}
    if kind == "group":
        out["ids"] = _group_ids(c, id)
    return out


@router.get("/api/people/likely")
def likely(request: Request, id: int):
    """Whole groups that are probably this person, largest first."""
    operator(request)
    _on()
    c = conn()
    rows = c.execute(f"SELECT f.group_id gid, count(*) n, count(DISTINCT f.file_id) pics FROM faces f "
                     f"WHERE {faces.UNNAMED} AND {faces.ON_DISK} AND f.group_id IN ({LIKELY}) "
                     "GROUP BY f.group_id ORDER BY n DESC, gid LIMIT 60",
                     {"id": id, "least": config.FACE_GROUP_MIN}).fetchall()
    return {"groups": [_group(c, r) for r in rows]}


def _photos(c, kind, id, face):
    """The pictures a group or a person is in, each with who else is there:
    "solo" (no other face found), "others" (other faces, nobody named) or
    "named" (someone else you named, or a picture you kept)."""
    if kind not in ("group", "person"):
        raise HTTPException(status_code=400, detail="kind must be group or person")
    if kind == "group":
        id = _group_now(c, id, face)
    rows = c.execute(f"SELECT f.id, f.file_id FROM faces f WHERE {KINDS[kind][0]} AND {faces.ON_DISK}",
                     {"id": id}).fetchall()
    theirs = {r["id"] for r in rows}
    files = sorted({r["file_id"] for r in rows})
    name = {r["id"]: r["name"] for r in c.execute("SELECT id, name FROM people")}
    out = []
    for part in _chunks(files):
        there = {}
        for r in c.execute(f"SELECT id, file_id, person_id FROM faces WHERE file_id IN ({_marks(part)})", part):
            there.setdefault(r["file_id"], []).append(r)
        for p in c.execute(f"SELECT id, year, kept FROM files WHERE id IN ({_marks(part)})", part):
            them = [r for r in there[p["id"]] if r["id"] in theirs]
            rest = [r for r in there[p["id"]] if r["id"] not in theirs]
            who = sorted({name[r["person_id"]] for r in rest if r["person_id"]})
            # found twice in one picture: one of the two is someone else
            others = len(rest) + len(them) - 1
            out.append({"id": p["id"], "year": p["year"], "kept": p["kept"], "others": others, "names": who,
                        "bucket": "named" if who or p["kept"] else "others" if others else "solo"})
    return id, out


@router.get("/api/people/photos")
def photos(request: Request, kind: str, id: int, face: int = 0):
    """Whole pictures to look through before deleting any."""
    operator(request)
    _on()
    id, out = _photos(conn(), kind, id, face)
    return {"id": id, "photos": out}


@router.get("/api/people/photo/{file_id}")
def photo(request: Request, file_id: int):
    """Every face in one picture, with who it is or might be."""
    operator(request)
    _on()
    rows = conn().execute(
        "SELECT f.id, f.x, f.y, f.w, f.h, f.person_id person, p.name, f.ignored != 0 ignored, g.name guess, "
        "f.score <= 0 drawn FROM faces f LEFT JOIN people p ON p.id = f.person_id LEFT JOIN people g ON g.id = f.guess_id "
        "WHERE f.file_id = ? ORDER BY f.x", (file_id,)).fetchall()
    return {"faces": [dict(r) for r in rows]}


def _both(c, a, b):
    return c.execute("SELECT count(*) FROM (SELECT file_id FROM faces WHERE person_id IN (?,?) "
                     "GROUP BY file_id HAVING count(DISTINCT person_id) = 2)", (a, b)).fetchone()[0]


@router.get("/api/people/merge-check")
def merge_check(request: Request, person: int, into: int):
    """How many pictures hold both: more than a few means two people."""
    operator(request)
    _on()
    return {"both": _both(conn(), person, into)}


@router.get("/face/{face_id}")
def face(request: Request, face_id: int):
    operator(request)
    _on()
    path = faces.crop_path(face_id)
    if conn().execute("SELECT 1 FROM faces WHERE id=?", (face_id,)).fetchone() is None or not os.path.exists(path):
        raise HTTPException(status_code=404, detail="no such face")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})


# --------------------------------------------------------------- write ----

@router.post("/api/people/name")
async def name_group(request: Request):
    """Name the group's `faces` except those in `except`. A name already in
    use adds them to that person. The faces left out are marked "not them" and
    go back to the unnamed. One already named or ignored elsewhere is left."""
    who, body = await mutation(request)
    _on()
    name, asked = _name(body), _faces_body(body)
    out = ids_from({"ids": body["except"]}, GROUP_MAX) if body.get("except") else []
    c = conn()
    with db.immediate(c):
        ids = _unnamed(c, asked)
        todo = [(i,) for i in ids if i not in set(out)]
        if not todo:
            return api_error(409, "GROUP_CHANGED", "Those faces already have an answer. The list is refreshed.")
        person, shown, new = _person_for(c, name)
        c.executemany(f"UPDATE faces SET person_id={int(person)}, group_id=NULL, group_rank=NULL, guess_id=NULL, "
                      "guess_sim=NULL, guess_alt=NULL WHERE id=?", todo)
        left = [i for i in ids if i in set(out)]
        c.executemany("INSERT OR IGNORE INTO face_no (face_id, person_id) VALUES (?,?)", [(i, person) for i in left])
        c.executemany("UPDATE faces SET group_id=NULL, group_rank=NULL WHERE id=?", [(i,) for i in left])
        faces.names_changed(c)
        db.audit(c, who, "people-name", {"person": person, "new": new, "faces": len(todo), "left": len(left)})
    return {"person": person, "name": shown, "new": new, "faces": len(todo)}


@router.post("/api/people/ignore")
async def ignore_group(request: Request):
    """Strangers, posters, dolls: these faces are not shown again."""
    who, body = await mutation(request)
    _on()
    asked = _faces_body(body)
    c = conn()
    with db.immediate(c):
        todo = _unnamed(c, asked)
        n = len(todo)
        if not n:
            return api_error(409, "GROUP_CHANGED", "Those faces already have an answer. The list is refreshed.")
        c.executemany("UPDATE faces SET ignored=1, group_id=NULL, group_rank=NULL, guess_id=NULL, guess_sim=NULL, "
                      "guess_alt=NULL WHERE id=?", [(i,) for i in todo])
        db.audit(c, who, "people-ignore", {"faces": n})
    return {"faces": n}


@router.post("/api/people/unignore")
async def unignore(request: Request):
    """Bring every ignored face back, matched ones too; the next grouping shows them again."""
    who, _ = await mutation(request)
    _on()
    c = conn()
    with db.immediate(c):
        n = c.execute("UPDATE faces SET ignored=0 WHERE ignored!=0").rowcount
        db.set_setting(c, "faces_grouped_to", 0)  # everything unnamed counts as new: regroup
        db.audit(c, who, "people-unignore", {"faces": n})
    return {"faces": n}


@router.post("/api/people/answer")
async def answer(request: Request):
    """Yes or no to "is this them?" for some faces. Yes names them. No takes
    the name off, if it was on, and is never asked of that face again."""
    who, body = await mutation(request)
    _on()
    ids, pid, yes = ids_from(body, IDS_MAX), _id(body, "person"), body.get("yes")
    if not isinstance(yes, bool):
        raise HTTPException(status_code=400, detail="yes must be true or false")
    c = conn()
    marks = ",".join("?" * len(ids))
    clear = "group_id=NULL, group_rank=NULL, guess_id=NULL, guess_sim=NULL, guess_alt=NULL"
    with db.immediate(c):
        _person(c, pid)
        if yes:
            # never taken from someone else by a page that was out of date
            n = c.execute(f"UPDATE faces SET person_id=?, {clear} WHERE id IN ({marks}) AND person_id IS NULL "
                          "AND ignored=0", [pid, *ids]).rowcount
        else:
            c.execute(f"INSERT OR IGNORE INTO face_no (face_id, person_id) SELECT id, ? FROM faces "
                      f"WHERE id IN ({marks}) AND (person_id=? OR person_id IS NULL)", [pid, *ids, pid])
            n = c.execute(f"UPDATE faces SET person_id=NULL, {clear} WHERE id IN ({marks}) "
                          "AND (person_id=? OR (person_id IS NULL AND guess_id=?))", [*ids, pid, pid]).rowcount
        faces.names_changed(c)
        crops = faces.drop_unnamed_drawn(c)
        db.audit(c, who, "people-yes" if yes else "people-no", {"person": pid, "ids": ids, "n": n})
    faces._drop_crops(crops)
    return {"updated": n}


@router.post("/api/people/face")
async def set_face(request: Request):
    """Say who one face is, whoever it was before. A correction: the person it
    was named is remembered as a no for it."""
    who, body = await mutation(request)
    _on()
    name, fid = _name(body), _id(body, "face")
    c = conn()
    with db.immediate(c):
        r = c.execute("SELECT person_id FROM faces WHERE id=?", (fid,)).fetchone()
        if r is None:
            raise HTTPException(status_code=404, detail="no such face")
        person, shown, new = _person_for(c, name)
        if r["person_id"] not in (None, person):
            c.execute("INSERT OR IGNORE INTO face_no (face_id, person_id) VALUES (?,?)", (fid, r["person_id"]))
        c.execute("DELETE FROM face_no WHERE face_id=? AND person_id=?", (fid, person))
        c.execute("UPDATE faces SET person_id=?, ignored=0, group_id=NULL, group_rank=NULL, guess_id=NULL, "
                  "guess_sim=NULL, guess_alt=NULL WHERE id=?", (person, fid))
        faces.names_changed(c)
        db.audit(c, who, "people-face", {"face": fid, "was": r["person_id"], "person": person, "new": new})
    return {"person": person, "name": shown, "new": new}


def _share(body, key):
    v = body.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1:
        raise HTTPException(status_code=400, detail=f"{key} must be a share of the picture, 0 to 1")
    return round(float(v), 5)


@router.post("/api/people/draw")
async def draw(request: Request):
    """Add a face the detector missed, where the owner drew it. It counts for
    that person's photos at once; the face scanner then re-detects inside the box
    to give it an embedding, and only if that finds no face there does it stay a
    plain drawn face that nothing is learned from."""
    who, body = await mutation(request)
    _on()
    name, file_id = _name(body), _id(body, "file")
    x, y, w, h = (_share(body, k) for k in "xywh")
    if w < 0.005 or h < 0.005 or x + w > 1.0001 or y + h > 1.0001:
        raise HTTPException(status_code=400, detail="draw a box around the face")
    c = conn()
    r = c.execute(f"SELECT rel FROM files WHERE id=? AND {db.LIVE}", (file_id,)).fetchone()
    root = os.path.realpath(config.PICS_ROOT)
    full = os.path.realpath(os.path.join(root, r["rel"])) if r else ""
    if not full.startswith(root + os.sep):
        raise HTTPException(status_code=404, detail="no such picture")
    try:
        crop = await run_in_threadpool(lambda: facenet.crop(facenet.load_picture(full), [x, y, w, h]))
    except Exception as exc:  # any decoder failure is this file's problem
        raise HTTPException(status_code=404, detail="that picture cannot be read") from exc
    with db.immediate(c):
        for o in c.execute("SELECT x, y, w, h FROM faces WHERE file_id=?", (file_id,)):
            if facenet.iou((x, y, w, h), tuple(o)) >= 0.4:
                return api_error(409, "FACE_THERE", "There is already a face there. Tap its box instead.")
        person, shown, new = _person_for(c, name)
        fid = c.execute("INSERT INTO faces (file_id, x, y, w, h, score, vec, person_id) VALUES (?,?,?,?,?,-1,?,?)",
                        (file_id, x, y, w, h, bytes(2 * facenet.DIM), person)).lastrowid
        path = faces.crop_path(fid)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(crop)
        db.audit(c, who, "people-draw", {"face": fid, "file": file_id, "person": person, "new": new})
    return {"face": fid, "person": person, "name": shown, "new": new}


@router.post("/api/people/merge")
async def merge(request: Request):
    """Two entries for one person become one. Cannot be undone by a button."""
    who, body = await mutation(request)
    _on()
    pid, into = _id(body, "person"), _id(body, "into")
    if pid == into:
        raise HTTPException(status_code=400, detail="choose someone else")
    c = conn()
    with db.immediate(c):
        _person(c, pid)
        kept = _person(c, into)
        both = _both(c, pid, into)
        n = c.execute("UPDATE faces SET person_id=? WHERE person_id=?", (into, pid)).rowcount
        # a no to either is a no to the one person, but a face that is theirs has none
        c.execute("INSERT OR IGNORE INTO face_no (face_id, person_id) SELECT face_id, ? FROM face_no WHERE person_id=?",
                  (into, pid))
        c.execute("DELETE FROM face_no WHERE person_id=? AND face_id IN (SELECT id FROM faces WHERE person_id=?)",
                  (into, into))
        c.execute("DELETE FROM people WHERE id=?", (pid,))
        faces.names_changed(c)
        db.audit(c, who, "people-merge", {"person": pid, "into": into, "faces": n, "both": both})
    return {"faces": n, "name": kept["name"]}


@router.post("/api/people/rename")
async def rename(request: Request):
    who, body = await mutation(request)
    _on()
    name, pid = _name(body), _id(body, "person")
    c = conn()
    with db.immediate(c):
        _person(c, pid)
        if c.execute("SELECT 1 FROM people WHERE name=? AND id!=?", (name, pid)).fetchone():
            return api_error(409, "NAME_TAKEN", "Someone already has that name.")
        c.execute("UPDATE people SET name=? WHERE id=?", (name, pid))
        db.audit(c, who, "people-rename", {"person": pid})
    return {"person": pid, "name": name}


@router.post("/api/people/remove")
async def remove(request: Request):
    """Undo a person: their faces go back to the unnamed and are grouped again."""
    who, body = await mutation(request)
    _on()
    pid = _id(body, "person")
    c = conn()
    with db.immediate(c):
        _person(c, pid)
        n = c.execute("UPDATE faces SET person_id=NULL WHERE person_id=?", (pid,)).rowcount
        c.execute("DELETE FROM people WHERE id=?", (pid,))
        db.set_setting(c, "faces_grouped_to", 0)
        faces.names_changed(c)
        crops = faces.drop_unnamed_drawn(c)
        db.audit(c, who, "people-remove", {"person": pid, "faces": n})
    faces._drop_crops(crops)
    return {"faces": n}


@router.post("/api/people/delete")
async def delete_photos(request: Request):
    """Send reviewed pictures to the Nextcloud trash. The server works out again
    who is in each: one this group or person is no longer in is skipped, and one
    chosen in bulk is skipped if it now holds someone named or was kept."""
    who, body = await mutation(request)
    _on()
    kind, target = body.get("kind"), _id(body, "id")
    face = body.get("face") if isinstance(body.get("face"), int) else 0
    ids = ids_from(body, writes.DELETE_MAX)
    bulk = set(ids_from({"ids": body["bulk"]}, writes.DELETE_MAX)) if body.get("bulk") else set()
    password = config.read_secret(config.NC_SECRET_FILE)
    if not password or not config.nextcloud_configured():
        return api_error(409, "NEXTCLOUD_NOT_CONFIGURED", "Save a Nextcloud app password first.")
    c = conn()
    bucket = {p["id"]: p["bucket"] for p in _photos(c, kind, target, face)[1]}
    todo = [i for i in ids if i in bucket and not (i in bulk and bucket[i] == "named")]
    skipped = [i for i in ids if i not in set(todo)]
    with db.immediate(c):
        db.audit(c, who, "people-delete", {"kind": kind, "id": target, "asked": len(ids), "bulk": len(bulk),
                                           "skipped": skipped})
    res = (await run_in_threadpool(writes._delete_batch, who, todo, password)) if todo else \
        {"deleted": 0, "gone": 0, "failed": 0, "failedIds": []}
    return {**res, "skipped": len(skipped), "skippedIds": skipped}
