"""The People routes: groups to name, people, their faces, and the owner's
answers. Every read needs an operator; every write passes gate.mutation and
writes an audit row with it (ids and counts, never a name: the log outlives
`faces --forget`). With FACES off every route says 404.

Nothing here changes a picture or Nextcloud. The models are never loaded in
this process; faces.py does the grouping and guessing.
"""
import os

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from . import config, db, faces
from .gate import api_error, conn, ids_from, mutation, operator

router = APIRouter()
IDS_MAX = 500
PAGE_MAX = 200
NAME_MAX = 60
COVERS = 6
KINDS = {  # what a list of faces can hold; each takes the one id after it
    "group": ("f.group_id = ? AND f.person_id IS NULL AND f.ignored = 0", "f.group_rank"),
    "person": ("f.person_id = ?", "f.id"),
    "guess": ("f.guess_id = ? AND f.person_id IS NULL AND f.ignored = 0", "(f.guess_alt IS NOT NULL), f.guess_sim DESC, f.id"),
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
    out = []
    for r in rows:
        ids = [x["id"] for x in c.execute(f"SELECT f.id FROM faces f WHERE f.group_id=? AND {faces.UNNAMED} "
                                          f"AND {faces.ON_DISK} ORDER BY f.group_rank", (r["gid"],))]
        # from the most typical to the least, so a stranger mixed in shows here
        step = (len(ids) - 1) / max(1, min(COVERS, len(ids)) - 1)
        out.append({"id": r["gid"], "faces": r["n"], "pictures": r["pics"],
                    "covers": [ids[round(i * step)] for i in range(min(COVERS, len(ids)))]})
    return out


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
    return {"people": out, "scan": {"total": total, "done": done}, "groups": group_count(c), "unnamed": unnamed}


@router.get("/api/people/groups")
def groups(request: Request, offset: int = 0, limit: int = 24):
    operator(request)
    _on()
    return {"groups": _groups(conn(), max(1, min(int(limit), 60)), max(0, int(offset))), "total": group_count(conn())}


@router.get("/api/people/faces")
def face_list(request: Request, kind: str, id: int, offset: int = 0, limit: int = 120):
    """The faces of a group, of a person, or guessed to be a person."""
    operator(request)
    _on()
    if kind not in KINDS:
        raise HTTPException(status_code=400, detail="unknown kind")
    where, order = KINDS[kind]
    where = f"{where} AND {faces.ON_DISK}"
    c = conn()
    total = c.execute(f"SELECT count(*) FROM faces f WHERE {where}", (id,)).fetchone()[0]
    rows = c.execute("SELECT f.id, f.file_id, round(100 * f.guess_sim) sim, a.name alt, p.year FROM faces f "
                     "JOIN files p ON p.id = f.file_id LEFT JOIN people a ON a.id = f.guess_alt "
                     f"WHERE {where} ORDER BY {order} LIMIT ? OFFSET ?",
                     (id, max(1, min(int(limit), PAGE_MAX)), max(0, int(offset)))).fetchall()
    return {"faces": [dict(r) for r in rows], "total": total}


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
    """Name every face of a group except those in `except`. A name already in
    use adds the group to that person. The faces left out are marked "not
    them" and go back to the unnamed."""
    who, body = await mutation(request)
    _on()
    name, gid = _name(body), _id(body, "group")
    out = ids_from({"ids": body["except"]}, IDS_MAX) if body.get("except") else []
    c = conn()
    with db.immediate(c):
        ids = [r["id"] for r in c.execute(
            f"SELECT f.id FROM faces f WHERE f.group_id=? AND {faces.UNNAMED}", (gid,))]
        todo = [(i,) for i in ids if i not in set(out)]
        if not todo:
            return api_error(409, "GROUP_CHANGED", "That group has been rebuilt. The list is refreshed.")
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
    """Strangers, posters, dolls: the group is not shown again."""
    who, body = await mutation(request)
    _on()
    gid = _id(body, "group")
    c = conn()
    with db.immediate(c):
        n = c.execute("UPDATE faces SET ignored=1, group_id=NULL, group_rank=NULL, guess_id=NULL, guess_sim=NULL, "
                      "guess_alt=NULL WHERE group_id=? AND person_id IS NULL AND ignored=0", (gid,)).rowcount
        if not n:
            return api_error(409, "GROUP_CHANGED", "That group has been rebuilt. The list is refreshed.")
        db.audit(c, who, "people-ignore", {"faces": n})
    return {"faces": n}


@router.post("/api/people/unignore")
async def unignore(request: Request):
    """Bring every ignored face back; the next grouping shows them again."""
    who, _ = await mutation(request)
    _on()
    c = conn()
    with db.immediate(c):
        n = c.execute("UPDATE faces SET ignored=0 WHERE ignored=1").rowcount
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
        db.audit(c, who, "people-yes" if yes else "people-no", {"person": pid, "ids": ids, "n": n})
    return {"updated": n}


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
        db.audit(c, who, "people-remove", {"person": pid, "faces": n})
    return {"faces": n}
