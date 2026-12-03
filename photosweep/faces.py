"""People: the service that finds faces, groups them and guesses who they are.

    python -m photosweep.faces             # the service
    python -m photosweep.faces --forget    # delete every face, name and crop

A process of its own, beside the scanner: it loads a 260 MB model, works for
hours on the first pass, and must not slow the sorting or take it down. Off
unless FACES=yes, because a face embedding is biometric data.

One pass over the photos stores each face (a box, an embedding, a small crop).
Unnamed faces are then grouped (facegroup.group). The owner names a group on
the People page, which names its faces; every other unnamed face close enough
to a named person becomes a guess the owner confirms or refuses. The machine
never names a face by itself.

Group ids are never reused, so a page showing a group that has since been
rebuilt gets "no such group" rather than naming someone else's faces.
"""
import argparse
import logging
import os
import shutil
import signal
import time

import numpy as np

from . import config, db, facegroup, facenet

log = logging.getLogger("photosweep.faces")
_stop = False

# Photos and kept pictures, once fingerprinted: no screenshots, memes or papers.
WANTED = (f"{db.LIVE} AND dhash IS NOT NULL AND (coalesce(category, 'photo') = 'photo' OR kept = 1)")
# A face on the page: its picture is still in the library.
ON_DISK = "f.file_id IN (SELECT id FROM files WHERE " + db.LIVE + ")"
UNNAMED = "f.person_id IS NULL AND f.ignored = 0"
# A face the owner drew keeps score -1 until the scanner re-detects inside the
# box (embed_drawn): it then becomes a real face (score > 0, learned from) or, if
# no face is there, a plain drawn one (score 0). While score <= 0 it has no usable
# embedding, so it is always named and is never grouped, guessed or learned from.
DRAWN = "score <= 0"
GROUP_EVERY = 2000  # new faces before the groups are rebuilt while the first pass runs
REFERENCES = 400    # faces of one person a guess compares against, spread over the library


def _on_term(_sig, _frame):
    global _stop
    _stop = True


def crop_path(face_id):
    return os.path.join(config.FACE_DIR, f"{face_id % 256:02x}", f"{face_id}.jpg")


def pack(vec):
    return np.asarray(vec, np.float16).tobytes()


def matrix(rows):
    """The embeddings of `rows` (a vec column), as unit-length float32 rows."""
    X = np.frombuffer(b"".join(r["vec"] for r in rows), np.float16).reshape(len(rows), facenet.DIM).astype(np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)


# -------------------------------------------------------------- scanning ----

def next_files(conn, n=16):
    return conn.execute(f"SELECT id, rel FROM files WHERE {WANTED} AND face_scan IS NULL ORDER BY id LIMIT ?",
                        (n,)).fetchall()


def scan_one(conn, net, row):
    """Find and store one picture's faces. Returns how many. A picture that
    cannot be read is marked so and not tried again."""
    root = os.path.realpath(config.PICS_ROOT)
    full = os.path.realpath(os.path.join(root, row["rel"]))
    found, mark = [], facenet.VERSION
    if not full.startswith(root + os.sep):
        mark = "unreadable"
    else:
        try:
            found = net.faces(full)
        except FileNotFoundError:
            if not os.path.isdir(root) or not os.listdir(root):
                # the mount is down, not the picture gone: stop, do not mark the library unreadable
                raise RuntimeError(f"{root} is missing or empty; is the mount up?")
            mark = "unreadable"  # the walk marks it gone, and tidy() clears this
        except Exception as exc:  # any decoder failure is this file's problem
            log.warning("faces failed id=%d err=%s", row["id"], type(exc).__name__)
            mark = "unreadable"
    ids = []
    try:
        with db.immediate(conn):
            claimed = conn.execute("UPDATE files SET face_scan=? WHERE id=? AND face_scan IS NULL",
                                   (mark, row["id"])).rowcount
            if not claimed:
                return 0
            for f in found:
                face_id = conn.execute(
                    "INSERT INTO faces (file_id, x, y, w, h, score, vec) VALUES (?,?,?,?,?,?,?)",
                    (row["id"], *f["box"], f["score"], pack(f["vec"]))).lastrowid
                ids.append(face_id)
                path = crop_path(face_id)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as out:
                    out.write(f["crop"])
    except BaseException:
        _drop_crops(ids)  # the rows rolled back; do not leave a face on disk with no row
        raise
    return len(found)


def _drop_crops(ids):
    for i in ids:
        try:
            os.remove(crop_path(i))
        except FileNotFoundError:
            pass


def embed_drawn(conn, net, batch=8):
    """Give faces the owner drew the embedding their box lacked, by re-detecting
    inside the box at full resolution (facenet.detect_in_box). On success the
    face becomes real (score > 0): a reference, learned from and guessed against,
    with a sharper crop replacing the owner's. When no face is found there it
    settles to a plain drawn face (score 0), named-only as before. Returns how
    many pending faces were resolved; bumps names_changed when any gained an
    embedding, so the new reference is guessed from."""
    rows = conn.execute(
        "SELECT f.id, f.x, f.y, f.w, f.h, p.rel FROM faces f JOIN files p ON p.id = f.file_id "
        f"WHERE f.score = -1 AND {db.LIVE} ORDER BY f.id LIMIT ?", (batch,)).fetchall()
    if not rows:
        return 0
    root = os.path.realpath(config.PICS_ROOT)
    embedded = resolved = 0
    for r in rows:
        if _stop:
            break
        full = os.path.realpath(os.path.join(root, r["rel"]))
        res = None
        if full.startswith(root + os.sep):
            try:
                res = net.detect_in_box(full, (r["x"], r["y"], r["w"], r["h"]))
            except FileNotFoundError:
                if not os.path.isdir(root) or not os.listdir(root):
                    # the mount is down, not the picture gone: stop, settle nothing
                    raise RuntimeError(f"{root} is missing or empty; is the mount up?")
            except Exception as exc:  # a decoder failure or a face that will not embed is this file's problem
                log.warning("embed_drawn failed id=%d err=%s", r["id"], type(exc).__name__)
        done = 0
        with db.immediate(conn):
            if res is None:
                resolved += conn.execute("UPDATE faces SET score=0 WHERE id=? AND score=-1", (r["id"],)).rowcount
            else:
                done = conn.execute("UPDATE faces SET score=?, vec=?, x=?, y=?, w=?, h=? WHERE id=? AND score=-1",
                                    (res["score"], pack(res["vec"]), *res["box"], r["id"])).rowcount
        if done:
            path = crop_path(r["id"])
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as out:
                out.write(res["crop"])
            embedded += 1
            resolved += 1
    if embedded:
        with db.immediate(conn):
            names_changed(conn)
    return resolved


def drop_unnamed_drawn(conn):
    """A drawn face that has lost its name means nothing: forget it. Called in
    the transaction that took the name; returns the crops to remove after it."""
    ids = [r["id"] for r in conn.execute(f"SELECT id FROM faces WHERE person_id IS NULL AND {DRAWN}")]
    conn.executemany("DELETE FROM faces WHERE id=?", [(i,) for i in ids])
    return ids


def tidy(conn):
    """Forget the faces of pictures the owner deleted, and look again at a
    picture that was unreadable only because it was away. Returns faces
    forgotten. `gone` rows keep theirs: a mount that was briefly incomplete
    must not cost the owner's names, and the page hides them meanwhile."""
    ids = [r["id"] for r in conn.execute(
        "SELECT id FROM faces WHERE file_id IN (SELECT id FROM files WHERE status='deleted')")]
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        with db.immediate(conn):
            conn.execute(f"DELETE FROM faces WHERE id IN ({','.join('?' * len(chunk))})", chunk)
        _drop_crops(chunk)
    conn.execute("UPDATE files SET face_scan=NULL WHERE status='gone' AND face_scan='unreadable'")
    return len(ids)


# --------------------------------------------------- grouping and guessing ----

def match_ignored(conn):
    """Hide new faces that are the ones the owner ignored (a doll, a poster, a
    stranger). Much stricter than a guess, and never a face at least as alike to
    someone named. ignored=2 marks these; only the owner's own ignores (1) are
    matched against, so a mistake cannot spread. Returns faces hidden."""
    refs = conn.execute("SELECT id, vec FROM faces WHERE ignored=1 ORDER BY id").fetchall()
    rows = conn.execute(f"SELECT f.id, f.vec FROM faces f WHERE {UNNAMED} ORDER BY f.id").fetchall()
    if len(refs) < config.FACE_GROUP_MIN or not rows:
        return 0
    refs = [refs[int(i)] for i in np.linspace(0, len(refs) - 1, min(len(refs), 5 * REFERENCES))]
    X = matrix(rows)
    _, s = facegroup.guess(X, matrix(refs), np.zeros(len(refs), int))
    s = s[:, 0]
    named = references(conn)
    if named:
        _, t = facegroup.guess(X, matrix(named), np.array([r["person_id"] for r in named]))
        s = np.where(t.max(1) >= s, -1.0, s)
    hide = [(rows[k]["id"],) for k in np.nonzero(s >= config.FACE_IGNORE_CUT)[0]]
    with db.immediate(conn):
        conn.executemany("UPDATE faces SET ignored=2, group_id=NULL, group_rank=NULL, guess_id=NULL, guess_sim=NULL, "
                         "guess_alt=NULL WHERE id=? AND person_id IS NULL AND ignored=0", hide)
    return len(hide)


def regroup(conn):
    """Rebuild the groups of unnamed faces. Returns (faces, groups)."""
    upto = conn.execute("SELECT coalesce(max(id), 0) FROM faces").fetchone()[0]
    rows = conn.execute(f"SELECT f.id, f.vec FROM faces f WHERE {UNNAMED} AND {ON_DISK} ORDER BY f.id").fetchall()
    ids = [r["id"] for r in rows]
    X = matrix(rows) if rows else np.zeros((0, facenet.DIM), np.float32)
    del rows
    groups = facegroup.group(X, config.FACE_GROUP_CUT, config.FACE_GROUP_MIN)
    with db.immediate(conn):
        db.set_setting(conn, "faces_grouped_to", upto)
        conn.execute("UPDATE faces SET group_id=NULL, group_rank=NULL WHERE group_id IS NOT NULL")
        conn.execute("DELETE FROM face_groups")
        for g in groups:
            gid = conn.execute("INSERT INTO face_groups DEFAULT VALUES").lastrowid
            # named or ignored while this was working: the owner's answer stands
            conn.executemany("UPDATE faces SET group_id=?, group_rank=? "
                             "WHERE id=? AND person_id IS NULL AND ignored=0",
                             [(gid, k, ids[i]) for k, i in enumerate(facegroup.typical_first(X, g))])
    return len(ids), len(groups)


def waiting(conn):
    """Unnamed faces found since the groups were last built. Read from the
    database, not counted in memory, so a restart loses none of them."""
    return conn.execute(f"SELECT count(*) FROM faces f WHERE {UNNAMED} AND f.id > ?",
                        (int(db.get_setting(conn, "faces_grouped_to", "0")),)).fetchone()[0]


def references(conn):
    """The named faces guesses are made from: at most REFERENCES a person,
    evenly spaced, so someone in thousands of pictures costs no more."""
    by = {}
    for r in conn.execute(f"SELECT id, person_id FROM faces WHERE person_id IS NOT NULL AND NOT {DRAWN} ORDER BY id"):
        by.setdefault(r["person_id"], []).append(r["id"])
    ids = [g[int(i)] for g in by.values() for i in np.linspace(0, len(g) - 1, min(len(g), REFERENCES))]
    out = []
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        out += conn.execute("SELECT id, person_id, vec FROM faces WHERE person_id IS NOT NULL "
                            f"AND id IN ({','.join('?' * len(chunk))})", chunk).fetchall()
    return out


def reguess(conn):
    """Guess who each unnamed face is, from the named ones. Returns how many
    faces carry a guess. A guess needs FACE_GUESS_CUT; a person the owner has
    said no to for that face is passed over, and so is anyone already named in
    the same picture; two faces of one picture never both get the same person.
    guess_alt names a runner-up within FACE_GUESS_MARGIN, which the page shows
    as a close call."""
    named = references(conn)
    rows = conn.execute(f"SELECT f.id, f.file_id, f.vec FROM faces f WHERE {UNNAMED} ORDER BY f.id").fetchall()
    sets = []
    if named and rows:
        people, scores = facegroup.guess(matrix(rows), matrix(named), np.array([r["person_id"] for r in named]))
        at = {r["id"]: k for k, r in enumerate(rows)}
        col = {int(p): c for c, p in enumerate(people)}
        for r in conn.execute("SELECT face_id, person_id FROM face_no"):
            if r["face_id"] in at and r["person_id"] in col:
                scores[at[r["face_id"]], col[r["person_id"]]] = -1.0
        there = {}
        for r in conn.execute("SELECT DISTINCT file_id, person_id FROM faces WHERE person_id IS NOT NULL"):
            there.setdefault(r["file_id"], []).append(r["person_id"])
        for k, r in enumerate(rows):
            for p in there.get(r["file_id"], ()):
                if p in col:
                    scores[k, col[p]] = -1.0
        top = {}  # (picture, person) -> the most alike face there
        for k, r in enumerate(rows):
            b = int(np.argmax(scores[k]))
            if (r["file_id"], b) not in top or scores[k, b] > scores[top[r["file_id"], b], b]:
                top[r["file_id"], b] = k
        order = np.argsort(-scores, axis=1)
        for k, r in enumerate(rows):
            best = order[k, 0]
            s = float(scores[k, best])
            if s < config.FACE_GUESS_CUT or top[r["file_id"], int(best)] != k:
                continue
            alt = None
            if len(people) > 1 and s - float(scores[k, order[k, 1]]) < config.FACE_GUESS_MARGIN:
                alt = int(people[order[k, 1]])
            sets.append((int(people[best]), round(s, 4), alt, r["id"], int(people[best])))
    with db.immediate(conn):
        conn.execute("UPDATE faces SET guess_id=NULL, guess_sim=NULL, guess_alt=NULL WHERE guess_id IS NOT NULL")
        # the guard covers what the owner did meanwhile: a name given, a no
        # said, a person removed (which would break the foreign key)
        have = {r["id"] for r in conn.execute("SELECT id FROM people")}
        conn.executemany(
            "UPDATE faces SET guess_id=?, guess_sim=?, guess_alt=? WHERE id=? AND person_id IS NULL AND ignored=0 "
            "AND NOT EXISTS (SELECT 1 FROM face_no n WHERE n.face_id=faces.id AND n.person_id=?)",
            [(p, s, a if a in have else None, i, q) for p, s, a, i, q in sets if p in have])
    return len(sets)


def names_changed(conn):
    """Called by the People page inside its transaction: ask for new guesses."""
    db.set_setting(conn, "faces_named", str(int(db.get_setting(conn, "faces_named", "0")) + 1))


# --------------------------------------------------------------- service ----

def forget(conn):
    """Delete every face, name, group and crop. Pictures are untouched."""
    with db.immediate(conn):
        n = conn.execute("SELECT count(*) FROM faces").fetchone()[0]
        for t in ("face_no", "faces", "face_groups", "people"):
            conn.execute(f"DELETE FROM {t}")
        conn.execute("UPDATE files SET face_scan=NULL WHERE face_scan IS NOT NULL")
        conn.execute("DELETE FROM settings WHERE key LIKE 'faces\\_%' ESCAPE '\\'")
        db.audit(conn, "owner", "faces-forget", {"faces": n})
    conn.execute("VACUUM")  # the deleted embeddings' pages go too, not only their rows
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    shutil.rmtree(config.FACE_DIR, ignore_errors=True)
    return n


def step(conn, net, state):
    """One turn of the service. Returns True when there was something to do."""
    if db.get_setting(conn, "paused", "0") == "1":
        return False
    version = db.get_setting(conn, "faces_named", "0")
    if version != state.get("named"):
        t = time.monotonic()
        n = reguess(conn)
        state["named"] = version
        log.info("guesses=%d in %.1fs", n, time.monotonic() - t)
        return True
    if not _stop and embed_drawn(conn, net):
        return True
    rows = next_files(conn)
    for r in rows:
        if _stop:
            return True
        scan_one(conn, net, r)
        state["scanned"] = state.get("scanned", 0) + 1
        if state["scanned"] % 500 == 0:
            log.info("pictures scanned=%d", state["scanned"])
    new = waiting(conn)
    if new >= GROUP_EVERY or (new and not rows):
        t = time.monotonic()
        tidy(conn)
        hidden = match_ignored(conn)
        faces, groups = regroup(conn)
        guesses = reguess(conn)
        log.info("grouped faces=%d groups=%d guesses=%d matched_ignored=%d in %.1fs", faces, groups, guesses, hidden,
                 time.monotonic() - t)
        return True
    return bool(rows)


def run():
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    if not config.FACES:
        raise SystemExit("People is off. Set FACES=yes to allow face scanning.")
    if not facenet.available():
        raise SystemExit(f"no face models in {config.FACES_MODELS}: run python -m photosweep.fetch_faces there")
    os.makedirs(config.FACE_DIR, mode=0o750, exist_ok=True)
    conn = db.connect(config.DB_PATH)
    net = facenet.FaceNet(config.FACE_THREADS)
    log.info("face models loaded version=%s", facenet.VERSION)
    state = {}
    swept = time.monotonic()
    while not _stop:
        if step(conn, net, state):
            continue
        if time.monotonic() - swept > 600:
            swept = time.monotonic()
            n = tidy(conn)
            if n:
                log.info("forgot faces of deleted pictures=%d", n)
        time.sleep(3)


def main():
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                        format='{"t":"%(asctime)s","lvl":"%(levelname)s","src":"%(name)s","msg":"%(message)s"}')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--forget", action="store_true", help="delete every face, name and crop, and exit")
    if ap.parse_args().forget:
        print(f"forgot {forget(db.connect(config.DB_PATH))} faces. Stop the faces service first, or it starts again.")
        return
    run()


if __name__ == "__main__":
    main()
