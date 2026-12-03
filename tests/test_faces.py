"""People, the service side: grouping, guessing, and what a scan stores. No
model is loaded: faces are made-up unit vectors around made-up people."""
import os

import numpy as np
import pytest

from photosweep import config, db, facegroup, facenet, faces

DIM = facenet.DIM


def person(seed):
    v = np.random.default_rng(seed).normal(size=DIM)
    return v / np.linalg.norm(v)


def shots(centre, n, alike, seed):
    """n unit vectors about `alike` similar to each other, around centre."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        noise = rng.normal(size=DIM)
        noise -= noise @ centre * centre
        noise /= np.linalg.norm(noise)
        out.append(np.sqrt(alike) * centre + np.sqrt(1 - alike) * noise)
    return np.array(out, np.float32)


def look_alike(centre, sim, seed):
    other = person(seed)
    other -= other @ centre * centre
    other /= np.linalg.norm(other)
    return sim * centre + np.sqrt(1 - sim * sim) * other


# ------------------------------------------------------------- grouping ----

def test_two_look_alikes_stay_apart_and_merge_only_below_their_likeness():
    a = person(1)
    b = look_alike(a, 0.6, 2)  # shots of a and b: 0.5 alike within, 0.30 between
    X = np.vstack([shots(a, 60, 0.5, 3), shots(b, 50, 0.5, 4), shots(person(5), 8, 0.5, 6)])
    got = facegroup.group(X, 0.36, 5)
    assert [set(g) for g in got] == [set(range(60)), set(range(60, 110)), set(range(110, 118))]
    assert len(facegroup.group(X, 0.25, 5)) == 2  # the pilot's merge, reproduced


def test_one_face_in_between_does_not_chain_two_people():
    a, b = person(1), person(2)
    X = np.vstack([shots(a, 20, 0.6, 3), shots(b, 20, 0.6, 4), [(a + b) / np.linalg.norm(a + b)]]).astype(np.float32)
    got = facegroup.group(X, 0.36, 5)
    assert len(got) == 2 and not any(set(g) & set(range(20)) and set(g) & set(range(20, 40)) for g in got)


def test_halves_that_share_no_near_neighbour_still_join():
    a = person(1)
    X = shots(a, 120, 0.5, 3)
    assert len(facegroup.group(X, 0.36, 5, k=2)) == 1


@pytest.mark.parametrize("n", [0, 1, 2])
def test_tiny_inputs(n):
    X = shots(person(1), n, 0.9, 2).reshape(n, DIM)
    assert sum(len(g) for g in facegroup.group(X, 0.36)) == n


def test_upright_puts_the_points_on_the_template_and_never_mirrors():
    turn = np.deg2rad(30)
    R = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    moved = facenet.TEMPLATE @ R.T * 3 + [200, 50]
    M = facenet.upright(moved)
    assert np.allclose(moved @ M[:, :2].T + M[:, 2], facenet.TEMPLATE, atol=1e-6)
    flipped = facenet.TEMPLATE * [-1, 1] + [300, 0]
    assert np.linalg.det(facenet.upright(flipped)[:, :2]) > 0
    with pytest.raises(ValueError):
        facenet.upright(np.ones((5, 2)))


# -------------------------------------------------------------- service ----

@pytest.fixture
def lib(tmp_path, monkeypatch):
    root = tmp_path / "pics"
    root.mkdir()
    (root / "x.jpg").write_bytes(b"x")
    monkeypatch.setattr(config, "PICS_ROOT", str(root))
    monkeypatch.setattr(config, "FACE_DIR", str(tmp_path / "faces"))
    monkeypatch.setattr(faces, "_stop", False)
    conn = db.connect(str(tmp_path / "t.db"))
    return conn


def add_file(conn, rel, status="done", category="photo", kept=0, dhash="00"):
    return conn.execute("INSERT INTO files (rel, size, mtime, status, category, kept, dhash) VALUES (?,1,'x',?,?,?,?)",
                        (rel, status, category, kept, dhash)).lastrowid


def add_face(conn, vec, rel=None, person_id=None):
    fid = add_file(conn, rel or f"f{conn.execute('SELECT count(*) FROM files').fetchone()[0]}.jpg")
    conn.execute("UPDATE files SET face_scan='v' WHERE id=?", (fid,))
    return conn.execute("INSERT INTO faces (file_id, x, y, w, h, score, vec, person_id) VALUES (?,0,0,.1,.1,.9,?,?)",
                        (fid, faces.pack(vec), person_id)).lastrowid


class FakeNet:
    def __init__(self, result):
        self.result, self.asked = result, []

    def faces(self, path):
        self.asked.append(os.path.basename(path))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


ONE = [{"box": [.1, .1, .2, .2], "score": .9, "vec": person(1), "crop": b"jpeg"}]


class DrawNet:
    """Stands in for FaceNet.detect_in_box: hands back a canned result (a dict,
    None for 'no face found there', or an Exception to raise)."""
    def __init__(self, result):
        self.result, self.asked = result, []

    def detect_in_box(self, path, box):
        self.asked.append((os.path.basename(path), box))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def add_drawn(conn, person_id, rel="drawn.jpg"):
    """A face the owner drew: pending (score -1), named, placeholder embedding."""
    fid = add_file(conn, rel)
    conn.execute("UPDATE files SET face_scan='v' WHERE id=?", (fid,))
    return conn.execute("INSERT INTO faces (file_id, x, y, w, h, score, vec, person_id) "
                        "VALUES (?,.3,.3,.1,.1,-1,?,?)", (fid, bytes(2 * DIM), person_id)).lastrowid


def test_only_photos_and_kept_pictures_are_scanned(lib):
    want = [add_file(lib, "a.jpg"), add_file(lib, "b.png", category="screenshot", kept=1),
            add_file(lib, "c.jpg", status="pending", category=None)]
    add_file(lib, "d.png", category="screenshot")
    add_file(lib, "e.jpg", status="deleted")
    add_file(lib, "f.jpg", status="pending", category=None, dhash=None)
    assert [r["id"] for r in faces.next_files(lib)] == want


def test_a_scanned_picture_stores_its_faces_and_crops_once(lib):
    fid = add_file(lib, "a.jpg")
    row = faces.next_files(lib)[0]
    assert faces.scan_one(lib, FakeNet(ONE), row) == 1
    face = lib.execute("SELECT * FROM faces").fetchone()
    assert face["file_id"] == fid and face["person_id"] is None and len(face["vec"]) == 2 * DIM
    assert open(faces.crop_path(face["id"]), "rb").read() == b"jpeg"
    assert faces.scan_one(lib, FakeNet(ONE), row) == 0  # already claimed
    assert lib.execute("SELECT count(*) FROM faces").fetchone()[0] == 1
    assert faces.next_files(lib) == []


def test_an_unreadable_picture_is_tried_once(lib):
    add_file(lib, "a.jpg")
    assert faces.scan_one(lib, FakeNet(ValueError("bad")), faces.next_files(lib)[0]) == 0
    assert faces.next_files(lib) == []


def test_a_missing_mount_stops_the_service_and_marks_nothing(lib, monkeypatch, tmp_path):
    add_file(lib, "a.jpg")
    (tmp_path / "empty").mkdir()
    monkeypatch.setattr(config, "PICS_ROOT", str(tmp_path / "empty"))
    with pytest.raises(RuntimeError):
        faces.scan_one(lib, FakeNet(FileNotFoundError()), faces.next_files(lib)[0])
    assert len(faces.next_files(lib)) == 1


def test_a_path_outside_the_library_is_never_opened(lib):
    add_file(lib, "../secret.jpg")
    net = FakeNet(ONE)
    faces.scan_one(lib, net, faces.next_files(lib)[0])
    assert net.asked == []


def test_regroup_leaves_named_and_ignored_faces_out_and_never_reuses_an_id(lib):
    a = [add_face(lib, v) for v in shots(person(1), 6, 0.6, 2)]
    b = [add_face(lib, v) for v in shots(person(3), 7, 0.6, 4)]
    assert faces.regroup(lib) == (13, 2) and faces.waiting(lib) == 0
    old = {r[0] for r in lib.execute("SELECT id FROM face_groups")}
    lib.execute("UPDATE faces SET ignored=1 WHERE id IN (%s)" % ",".join(map(str, b)))
    assert faces.regroup(lib) == (6, 1)
    new = {r[0] for r in lib.execute("SELECT id FROM face_groups")}
    assert not old & new
    assert {r[0] for r in lib.execute("SELECT id FROM faces WHERE group_id IS NOT NULL")} == set(a)


def test_faces_found_before_a_restart_still_count_as_waiting(lib):
    for v in shots(person(1), 6, 0.6, 2):
        add_face(lib, v)
    assert faces.waiting(lib) == 6  # from the database, not a counter in the process
    faces.step(lib, FakeNet([]), {"named": "0"})
    assert faces.waiting(lib) == 0 and lib.execute("SELECT count(*) FROM face_groups").fetchone()[0] == 1


def test_guesses_need_the_cut_respect_a_no_and_flag_close_calls(lib):
    a = person(1)
    b = look_alike(a, 0.95, 2)
    for i, name in enumerate(("Ann", "Bea"), 1):
        lib.execute("INSERT INTO people (id, name, created_at) VALUES (?,?,'x')", (i, name))
    for v in shots(a, 8, 0.6, 3):
        add_face(lib, v, person_id=1)
    for v in shots(b, 8, 0.6, 4):
        add_face(lib, v, person_id=2)
    close = add_face(lib, shots(a, 1, 0.6, 5)[0])
    stranger = add_face(lib, person(99))
    assert faces.reguess(lib) == 1
    row = lib.execute("SELECT * FROM faces WHERE id=?", (close,)).fetchone()
    assert {row["guess_id"], row["guess_alt"]} == {1, 2} and row["person_id"] is None
    assert lib.execute("SELECT guess_id FROM faces WHERE id=?", (stranger,)).fetchone()[0] is None
    lib.execute("INSERT INTO face_no VALUES (?,?)", (close, row["guess_id"]))
    faces.reguess(lib)
    again = lib.execute("SELECT * FROM faces WHERE id=?", (close,)).fetchone()
    assert again["guess_id"] == row["guess_alt"] and again["guess_alt"] is None


def test_references_are_capped_and_spread(lib, monkeypatch):
    monkeypatch.setattr(faces, "REFERENCES", 5)
    lib.execute("INSERT INTO people (id, name, created_at) VALUES (1,'Ann','x')")
    ids = [add_face(lib, v, person_id=1) for v in shots(person(1), 21, 0.6, 2)]
    got = [r["id"] for r in faces.references(lib)]
    assert len(got) == 5 and got[0] == ids[0] and got[-1] == ids[-1]


def test_a_drawn_face_is_embedded_by_redetection_and_becomes_a_reference(lib):
    lib.execute("INSERT INTO people (id, name, created_at) VALUES (1,'Ann','x')")
    fid = add_drawn(lib, person_id=1)
    assert faces.references(lib) == []  # pending: placeholder vec, not yet a reference
    net = DrawNet({"box": [.25, .25, .12, .12], "vec": person(7), "crop": b"newjpeg", "score": .72})
    assert faces.embed_drawn(lib, net) == 1
    row = lib.execute("SELECT score, vec, x FROM faces WHERE id=?", (fid,)).fetchone()
    assert row["score"] == pytest.approx(.72) and row["x"] == pytest.approx(.25)
    assert len(row["vec"]) == 2 * DIM and row["vec"] != bytes(2 * DIM)
    assert open(faces.crop_path(fid), "rb").read() == b"newjpeg"  # the sharper crop replaced the owner's
    assert [r["id"] for r in faces.references(lib)] == [fid]  # now learned from
    assert int(db.get_setting(lib, "faces_named", "0")) == 1  # a new reference to guess from
    assert faces.embed_drawn(lib, net) == 0 and net.asked and len(net.asked) == 1  # nothing left pending


def test_a_drawn_face_with_no_face_found_settles_to_plain_drawn(lib):
    lib.execute("INSERT INTO people (id, name, created_at) VALUES (1,'Ann','x')")
    fid = add_drawn(lib, person_id=1)
    assert faces.embed_drawn(lib, DrawNet(None)) == 1
    assert lib.execute("SELECT score FROM faces WHERE id=?", (fid,)).fetchone()[0] == 0  # plain drawn
    assert faces.references(lib) == [] and not os.path.exists(faces.crop_path(fid))
    assert int(db.get_setting(lib, "faces_named", "0")) == 0  # nothing new to guess from
    assert faces.embed_drawn(lib, DrawNet(None)) == 0  # settled, not retried


def test_an_unembeddable_face_settles_without_taking_down_the_scan(lib):
    lib.execute("INSERT INTO people (id, name, created_at) VALUES (1,'Ann','x')")
    fid = add_drawn(lib, person_id=1)
    assert faces.embed_drawn(lib, DrawNet(ValueError("the five points are one point"))) == 1
    assert lib.execute("SELECT score FROM faces WHERE id=?", (fid,)).fetchone()[0] == 0


def test_the_service_drains_a_pending_drawn_face_before_scanning(lib):
    lib.execute("INSERT INTO people (id, name, created_at) VALUES (1,'Ann','x')")
    fid = add_drawn(lib, person_id=1)
    net = DrawNet({"box": [.3, .3, .1, .1], "vec": person(7), "crop": b"j", "score": .6})
    assert faces.step(lib, net, {"named": db.get_setting(lib, "faces_named", "0")}) is True
    assert lib.execute("SELECT score FROM faces WHERE id=?", (fid,)).fetchone()[0] == pytest.approx(.6)


def test_an_unnamed_drawn_or_pending_face_is_forgotten(lib):
    pending = add_drawn(lib, person_id=None)          # score -1, never named
    settled = add_drawn(lib, person_id=None, rel="d2.jpg")
    lib.execute("UPDATE faces SET score=0 WHERE id=?", (settled,))  # score 0, plain drawn
    assert set(faces.drop_unnamed_drawn(lib)) == {pending, settled}
    assert lib.execute("SELECT count(*) FROM faces").fetchone()[0] == 0


def test_deleted_pictures_lose_their_faces_and_gone_ones_keep_them(lib):
    for fid, status in ((add_face(lib, person(1)), "deleted"), (add_face(lib, person(2)), "gone")):
        lib.execute("UPDATE files SET status=? WHERE id=(SELECT file_id FROM faces WHERE id=?)", (status, fid))
        path = faces.crop_path(fid)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "wb").close()
    assert faces.tidy(lib) == 1
    left = lib.execute("SELECT id FROM faces").fetchall()
    assert len(left) == 1 and os.path.exists(faces.crop_path(left[0]["id"]))
    assert not os.path.exists(faces.crop_path(1))


def test_forget_removes_everything_and_lets_a_scan_start_over(lib):
    fid = add_file(lib, "a.jpg")
    faces.scan_one(lib, FakeNet(ONE), faces.next_files(lib)[0])
    lib.execute("INSERT INTO people (name, created_at) VALUES ('Ann','x')")
    db.set_setting(lib, "paused", "0")
    assert faces.forget(lib) == 1
    assert [lib.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("faces", "people", "face_no")] == [0, 0, 0]
    assert not os.path.exists(config.FACE_DIR) and [r["id"] for r in faces.next_files(lib)] == [fid]
    assert db.get_setting(lib, "paused") == "0" and db.verify_audit(lib)[0]


def test_paused_means_no_face_work(lib):
    add_file(lib, "a.jpg")
    db.set_setting(lib, "paused", "1")
    net = FakeNet(ONE)
    assert faces.step(lib, net, {}) is False and net.asked == []


def test_the_service_refuses_to_start_unless_switched_on(monkeypatch):
    monkeypatch.setattr(config, "FACES", False)
    with pytest.raises(SystemExit):
        faces.run()


def test_nobody_is_guessed_twice_in_one_picture(lib):
    lib.execute("INSERT INTO people (id, name, created_at) VALUES (1,'Ann','x')")
    for v in shots(person(1), 8, 0.6, 3):
        add_face(lib, v, person_id=1)
    a, b, c = (add_face(lib, v) for v in shots(person(1), 3, 0.6, 5))
    lib.execute("UPDATE faces SET file_id=(SELECT file_id FROM faces WHERE id=?), x=.5 WHERE id=?", (a, b))
    lib.execute("UPDATE faces SET file_id=(SELECT min(file_id) FROM faces), x=.5 WHERE id=?", (c,))
    faces.reguess(lib)
    guessed = {r[0] for r in lib.execute("SELECT id FROM faces WHERE guess_id=1")}
    assert len(guessed & {a, b}) == 1 and c not in guessed  # c's picture already has Ann


def test_new_faces_matching_ignored_ones_are_hidden_but_not_someone_named(lib):
    doll = person(1)
    for v in shots(doll, 8, 0.9, 3):
        lib.execute("UPDATE faces SET ignored=1 WHERE id=?", (add_face(lib, v),))
    again = add_face(lib, shots(doll, 1, 0.9, 4)[0])
    child = add_face(lib, shots(look_alike(doll, 0.5, 5), 1, 0.9, 6)[0])
    assert faces.match_ignored(lib) == 1
    state = dict(lib.execute("SELECT id, ignored FROM faces WHERE id IN (?,?)", (again, child)).fetchall())
    assert state == {again: 2, child: 0}
    # the same face, once someone named is at least as alike, is left alone
    lib.execute("UPDATE faces SET ignored=0 WHERE id=?", (again,))
    lib.execute("INSERT INTO people (id, name, created_at) VALUES (1,'Ann','x')")
    for _ in range(5):
        vec = np.frombuffer(lib.execute("SELECT vec FROM faces WHERE id=?", (again,)).fetchone()[0], np.float16)
        add_face(lib, vec, person_id=1)
    assert faces.match_ignored(lib) == 0



def test_only_the_owners_ignores_are_matched_against(lib):
    for v in shots(person(1), 8, 0.9, 3):
        lib.execute("UPDATE faces SET ignored=2 WHERE id=?", (add_face(lib, v),))
    add_face(lib, shots(person(1), 1, 0.9, 4)[0])
    assert faces.match_ignored(lib) == 0
