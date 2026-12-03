"""People, the page's routes: naming a group, answering guesses, and what a
stale page, a stranger or a switched-off install gets instead."""
import importlib
import json
import sys

import pytest
from fastapi.testclient import TestClient

OP = "owner@example.com"
HEAD = {"Tailscale-User-Login": OP}
WRITE = {**HEAD, "Origin": "http://testserver", "X-Photosweep": "1", "Content-Type": "application/json"}
READS = ["/api/people/photo/1", "/api/people/merge-check?person=1&into=2", "/api/people/likely?id=1", "/api/people/photos?kind=group&id=1", "/api/people", "/api/people/groups", "/api/people/faces?kind=group&id=1", "/face/1"]
G1, G2 = list(range(1, 7)), list(range(7, 13))
WRITES = ["face", "draw", "merge", "delete", "name", "ignore", "unignore", "answer", "rename", "remove"]


def make(tmp_path, monkeypatch, on="yes"):
    for k, v in {"DATA_DIR": str(tmp_path), "PICS_ROOT": str(tmp_path / "pics"), "OPERATORS": OP,
                 "AUTH_MODE": "header", "FACES": on}.items():
        monkeypatch.setenv(k, v)
    for name in [m for m in sys.modules if m.startswith("photosweep")]:
        del sys.modules[name]
    web = importlib.import_module("photosweep.web")
    from photosweep import db
    c = db.connect(web.config.DB_PATH)
    c.execute("INSERT INTO face_groups DEFAULT VALUES")
    c.execute("INSERT INTO face_groups DEFAULT VALUES")
    for i in range(1, 13):  # faces 1-6 in group 1, 7-12 in group 2
        c.execute("INSERT INTO files (id, rel, size, mtime, status, category, dhash, year) "
                  "VALUES (?,?,1,'x','done','photo','00',2024)", (i, f"2024/{i}.jpg"))
        c.execute("INSERT INTO faces (id, file_id, x, y, w, h, score, vec, group_id, group_rank) "
                  "VALUES (?,?,0,0,.1,.1,.9,?,?,?)", (i, i, b"\0" * 1024, 1 if i < 7 else 2, i))
    return TestClient(web.app), c


@pytest.fixture
def page(tmp_path, monkeypatch):
    return make(tmp_path, monkeypatch)


def post(client, route, body, head=None):
    return client.post(f"/api/people/{route}", content=json.dumps(body), headers=head or WRITE)


def named(c, pid):
    return {r[0] for r in c.execute("SELECT id FROM faces WHERE person_id=?", (pid,))}


def test_every_route_needs_an_operator_and_every_write_the_origin(page):
    client, _ = page
    for path in READS:
        assert client.get(path).status_code == 401, path
    for route in WRITES:
        assert post(client, route, {}, {k: v for k, v in WRITE.items() if k != "Tailscale-User-Login"}).status_code == 401
        assert post(client, route, {}, {**WRITE, "Origin": "https://evil.example"}).status_code == 403


@pytest.mark.parametrize("on", ["", "no", "1", "true", "y"])
def test_off_unless_it_says_yes(tmp_path, monkeypatch, on):
    client, _ = make(tmp_path, monkeypatch, on)
    assert all(client.get(p, headers=HEAD).status_code == 404 for p in READS)
    assert all(post(client, r, {"faces": G1, "name": "Ann"}).status_code == 404 for r in WRITES)
    s = client.get("/api/summary", headers=HEAD).json()
    assert s["faces"] is False and "people" not in s["counts"]


def test_groups_largest_first_and_the_summary_counts_them(page):
    client, c = page
    c.execute("UPDATE files SET status='deleted' WHERE id=1")  # group 1 falls to five
    g = client.get("/api/people/groups", headers=HEAD).json()
    assert [(x["id"], x["faces"]) for x in g["groups"]] == [(2, 6), (1, 5)] and 1 not in g["groups"][1]["covers"]
    c.execute("UPDATE files SET status='gone' WHERE id=2")     # four: too small to show
    assert client.get("/api/people/groups", headers=HEAD).json()["total"] == 1
    assert client.get("/api/summary", headers=HEAD).json()["counts"]["people"] == 1


def test_naming_takes_the_group_but_the_faces_left_out(page):
    client, c = page
    r = post(client, "name", {"faces": G1, "name": "  Ann   Lee ", "except": [3]}).json()
    assert (r["name"], r["new"], r["faces"]) == ("Ann Lee", True, 5)
    assert named(c, r["person"]) == {1, 2, 4, 5, 6}
    assert [tuple(x) for x in c.execute("SELECT * FROM face_no")] == [(3, r["person"])]
    again = post(client, "name", {"faces": G2, "name": "ann lee"}).json()  # same person, whatever the case
    assert again["person"] == r["person"] and again["new"] is False and again["name"] == "Ann Lee"
    assert len(named(c, r["person"])) == 11


def test_faces_already_answered_are_refused(page):
    client, c = page
    post(client, "name", {"faces": G1, "name": "Ann"})
    for route, body in (("name", {"faces": G1, "name": "Ben"}), ("ignore", {"faces": G1}), ("ignore", {"faces": [77]})):
        r = post(client, route, body)
        assert r.status_code == 409 and r.json()["code"] == "GROUP_CHANGED"
    assert c.execute("SELECT count(*) FROM people").fetchone()[0] == 1


@pytest.mark.parametrize("name", ["", "   ", "x" * 61, "a/b", "a\\b", "..", "a\x00b", "a‮b", None, 7])
def test_bad_names_are_refused(page, name):
    client, c = page
    assert post(client, "name", {"faces": G1, "name": name}).status_code == 400
    assert c.execute("SELECT count(*) FROM people").fetchone()[0] == 0


def test_yes_names_and_never_takes_a_face_from_someone_else(page):
    client, c = page
    ann = post(client, "name", {"faces": G1, "name": "Ann"}).json()["person"]
    c.execute("INSERT INTO people (name, created_at) VALUES ('Ben','x')")
    ben = c.execute("SELECT id FROM people WHERE name='Ben'").fetchone()[0]
    assert post(client, "answer", {"ids": [1, 7], "person": ben, "yes": True}).json() == {"updated": 1}
    assert named(c, ben) == {7} and 1 in named(c, ann)
    assert post(client, "answer", {"ids": [8], "person": 999, "yes": True}).status_code == 404
    assert post(client, "answer", {"ids": [8], "person": ben}).status_code == 400


def test_no_removes_the_name_or_the_guess_and_is_remembered(page):
    client, c = page
    ann = post(client, "name", {"faces": G1, "name": "Ann"}).json()["person"]
    c.execute("UPDATE faces SET guess_id=?, guess_sim=.5 WHERE id=7", (ann,))
    assert post(client, "answer", {"ids": [1, 7], "person": ann, "yes": False}).json() == {"updated": 2}
    assert named(c, ann) == {2, 3, 4, 5, 6}
    assert {r[0] for r in c.execute("SELECT face_id FROM face_no WHERE person_id=?", (ann,))} == {1, 7}
    assert c.execute("SELECT guess_id FROM faces WHERE id=7").fetchone()[0] is None


def test_guesses_list_the_clear_ones_before_the_close_calls(page):
    client, c = page
    ann = post(client, "name", {"faces": G1, "name": "Ann"}).json()["person"]
    c.execute("INSERT INTO people (id, name, created_at) VALUES (50,'Ben','x')")
    c.execute("UPDATE faces SET guess_id=?, guess_sim=.9, guess_alt=50 WHERE id=7", (ann,))
    c.execute("UPDATE faces SET guess_id=?, guess_sim=.45 WHERE id=8", (ann,))
    body = client.get(f"/api/people/faces?kind=guess&id={ann}", headers=HEAD).json()
    assert [(f["id"], f["alt"]) for f in body["faces"]] == [(8, None), (7, "Ben")]
    me = client.get("/api/people", headers=HEAD).json()["people"][0]
    assert (me["name"], me["pictures"], me["guesses"]) == ("Ann", 6, 2)
    assert client.get("/api/people/faces?kind=nope&id=1", headers=HEAD).status_code == 400


def test_rename_refuses_a_taken_name_and_remove_gives_the_faces_back(page):
    client, c = page
    ann = post(client, "name", {"faces": G1, "name": "Ann"}).json()["person"]
    ben = post(client, "name", {"faces": G2, "name": "Ben"}).json()["person"]
    assert post(client, "rename", {"person": ben, "name": "ANN"}).json()["code"] == "NAME_TAKEN"
    assert post(client, "rename", {"person": ben, "name": "BEN"}).json()["name"] == "BEN"
    assert post(client, "remove", {"person": ann}).json() == {"faces": 6}
    from photosweep import faces
    assert faces.waiting(c) == 6  # so the service groups them again
    assert post(client, "remove", {"person": ann}).status_code == 404


def test_ignore_hides_a_group_and_unignore_brings_it_back(page):
    client, c = page
    assert post(client, "ignore", {"faces": G1}).json() == {"faces": 6}
    assert client.get("/api/people/groups", headers=HEAD).json()["total"] == 1
    assert post(client, "unignore", {}).json() == {"faces": 6}
    from photosweep import faces
    assert faces.waiting(c) == 12


def test_the_audit_log_never_holds_a_name(page):
    client, c = page
    p = post(client, "name", {"faces": G1, "name": "Zebedee"}).json()["person"]
    post(client, "rename", {"person": p, "name": "Zachariah"})
    post(client, "remove", {"person": p})
    log = " ".join(r["detail"] for r in c.execute("SELECT detail FROM audit"))
    assert "Zebedee" not in log and "Zachariah" not in log
    from photosweep import db
    assert c.execute("SELECT count(*) FROM audit").fetchone()[0] == 3 and db.verify_audit(c)[0]


def rebuild(c):
    """What regroup does under an open page: same faces, new group ids."""
    for old, new in ((1, 11), (2, 12)):
        c.execute("INSERT INTO face_groups (id) VALUES (?)", (new,))
        c.execute("UPDATE faces SET group_id=? WHERE group_id=?", (new, old))
    c.execute("DELETE FROM face_groups WHERE id < 11")


def test_a_rebuild_under_the_page_costs_nothing(page):
    client, c = page
    rebuild(c)
    c.execute("UPDATE faces SET group_id=11 WHERE id=7")  # and a face the page never showed joined
    assert post(client, "ignore", {"faces": G2}).json() == {"faces": 6}
    assert post(client, "name", {"faces": G1, "name": "Ann"}).json()["faces"] == 6
    assert named(c, 1) == set(G1)


def test_see_all_finds_its_group_again_with_the_doubtful_first(page):
    client, c = page
    rebuild(c)
    c.execute("UPDATE faces SET file_id=1, x=.3 WHERE id=3")  # 1 and 3 are now in one picture
    r = client.get("/api/people/faces?kind=group&id=1&face=2", headers=HEAD).json()
    assert r["id"] == 11 and r["ids"] == G1
    assert [(f["id"], f["twice"]) for f in r["faces"]] == [(3, 1), (1, 1), (6, 0), (5, 0), (4, 0), (2, 0)]


def test_a_group_mostly_guessed_one_person_is_one_question(page):
    client, c = page
    ann = post(client, "name", {"faces": G1, "name": "Ann"}).json()["person"]
    c.execute("UPDATE faces SET guess_id=?, guess_sim=.5 WHERE id IN (7,8)", (ann,))
    url = f"/api/people/faces?kind=guess&id={ann}"
    assert client.get(f"/api/people/likely?id={ann}", headers=HEAD).json()["groups"] == []
    assert client.get(url, headers=HEAD).json()["total"] == 2
    c.execute("UPDATE faces SET guess_id=?, guess_sim=.5 WHERE id=9", (ann,))  # now half of group 2
    g = client.get(f"/api/people/likely?id={ann}", headers=HEAD).json()["groups"]
    assert [x["ids"] for x in g] == [G2] and client.get(url, headers=HEAD).json()["total"] == 0


# ------------------------------------------------- review and delete ----

@pytest.fixture
def trash(page, monkeypatch, tmp_path):
    """Nextcloud, faked: what would have been deleted, by path."""
    from photosweep import config, writes
    client, c = page
    gone = []

    class Nc:
        def __enter__(self): return self
        def __exit__(self, *a): return False

    secret = tmp_path / "nc"
    secret.write_text("x" * 30)
    monkeypatch.setattr(config, "NC_SECRET_FILE", str(secret))
    monkeypatch.setattr(config, "nextcloud_configured", lambda: True)
    monkeypatch.setattr(writes.nextcloud, "client", lambda *a: Nc())
    monkeypatch.setattr(writes.nextcloud, "delete", lambda nc, base, user, prefix, rel: gone.append(rel) or "deleted")
    ann = c.execute("INSERT INTO people (name, created_at) VALUES ('Ann','x')").lastrowid

    def add(file_id, person=None):
        c.execute("INSERT INTO faces (file_id, x, y, w, h, score, vec, person_id) VALUES (?,.5,.5,.1,.1,.9,?,?)",
                  (file_id, b"\0" * 1024, person))
    add(2)            # picture 2: another face, unnamed
    add(3, ann)       # picture 3: with Ann
    c.execute("UPDATE files SET kept=1 WHERE id=4")
    return client, c, gone


def test_photos_are_sorted_by_who_else_is_in_them(trash):
    client, c, _ = trash
    c.execute("UPDATE faces SET file_id=5, x=.3 WHERE id=6")  # twice in picture 5: one is someone else
    got = {p["id"]: (p["bucket"], p["others"], p["names"])
           for p in client.get("/api/people/photos?kind=group&id=1", headers=HEAD).json()["photos"]}
    assert got == {1: ("solo", 0, []), 2: ("others", 1, []), 3: ("named", 1, ["Ann"]), 4: ("named", 0, []),
                   5: ("others", 1, [])}


def test_bulk_never_deletes_a_photo_with_someone_named_or_kept(trash):
    client, c, gone = trash
    r = post(client, "delete", {"kind": "group", "id": 1, "ids": [1, 2, 3, 4], "bulk": [1, 2, 3, 4]}).json()
    assert r["deleted"] == 2 and r["skippedIds"] == [3, 4] and gone == ["2024/1.jpg", "2024/2.jpg"]


def test_one_chosen_by_hand_can_go_but_never_a_photo_they_are_not_in(trash):
    client, c, gone = trash
    r = post(client, "delete", {"kind": "group", "id": 1, "ids": [3, 8], "bulk": []}).json()
    assert r["deleted"] == 1 and r["skippedIds"] == [8] and gone == ["2024/3.jpg"]
    assert post(client, "delete", {"kind": "guess", "id": 1, "ids": [1]}).status_code == 400


def test_delete_needs_a_nextcloud_password(page):
    client, c = page
    assert post(client, "delete", {"kind": "group", "id": 1, "ids": [1]}).json()["code"] == "NEXTCLOUD_NOT_CONFIGURED"
    assert c.execute("SELECT count(*) FROM files WHERE status='done'").fetchone()[0] == 12


def test_bringing_back_includes_the_matched_ones(page):
    client, c = page
    c.execute("UPDATE faces SET ignored=2 WHERE id=1")
    post(client, "ignore", {"faces": G2})
    assert client.get("/api/people", headers=HEAD).json()["ignored"] == {"yours": 6, "matched": 1}
    assert post(client, "unignore", {}).json() == {"faces": 7}

# ------------------------------------------------- one photo, and merging ----

def test_a_photo_lists_every_face_and_one_can_be_corrected(page):
    client, c = page
    ann = post(client, "name", {"faces": G1, "name": "Ann"}).json()["person"]
    c.execute("UPDATE faces SET file_id=1, x=.5, ignored=1 WHERE id=7")
    got = client.get("/api/people/photo/1", headers=HEAD).json()["faces"]
    assert [(f["id"], f["name"], f["ignored"]) for f in got] == [(1, "Ann", 0), (7, None, 1)]
    ben = post(client, "face", {"face": 1, "name": "Ben"}).json()["person"]
    assert named(c, ben) == {1} and 1 not in named(c, ann)
    assert [tuple(r) for r in c.execute("SELECT * FROM face_no")] == [(1, ann)]
    post(client, "face", {"face": 1, "name": "ann"})  # changed back: the no goes
    assert 1 in named(c, ann) and [tuple(r) for r in c.execute("SELECT * FROM face_no")] == [(1, ben)]
    post(client, "face", {"face": 7, "name": "Ben"})  # naming an ignored face brings it back
    assert c.execute("SELECT ignored FROM faces WHERE id=7").fetchone()[0] == 0
    assert post(client, "face", {"face": 999, "name": "Ben"}).status_code == 404


@pytest.fixture
def picture(page, tmp_path):
    from PIL import Image
    (tmp_path / "pics" / "2024").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (400, 300), "teal").save(tmp_path / "pics" / "2024" / "1.jpg")
    return page


BOX = {"file": 1, "x": .5, "y": .5, "w": .2, "h": .2, "name": "Ann"}


def test_a_drawn_face_counts_but_teaches_nothing_and_goes_with_its_name(picture):
    from photosweep import faces
    client, c = picture
    r = post(client, "draw", BOX).json()
    assert r["name"] == "Ann" and named(c, r["person"]) == {r["face"]}
    assert client.get(f"/face/{r['face']}", headers=HEAD).status_code == 200
    assert c.execute("SELECT score FROM faces WHERE id=?", (r["face"],)).fetchone()[0] == -1  # pending re-detection
    assert faces.references(c) == []  # teaches nothing until the scanner embeds it
    assert post(client, "draw", {**BOX, "x": .52}).json()["code"] == "FACE_THERE"
    post(client, "answer", {"ids": [r["face"]], "person": r["person"], "yes": False})
    assert c.execute("SELECT 1 FROM faces WHERE id=?", (r["face"],)).fetchone() is None
    assert client.get(f"/face/{r['face']}", headers=HEAD).status_code == 404
    again = post(client, "draw", BOX).json()
    post(client, "remove", {"person": again["person"]})
    assert c.execute("SELECT count(*) FROM faces WHERE score <= 0").fetchone()[0] == 0


@pytest.mark.parametrize("bad", [{"x": -1}, {"w": 0}, {"x": .9}, {"y": "a"}, {"h": True}, {"w": float("inf")}])
def test_bad_boxes_are_refused(picture, bad):
    client, c = picture
    assert post(client, "draw", {**BOX, **bad}).status_code == 400
    assert c.execute("SELECT count(*) FROM people").fetchone()[0] == 0


def test_drawing_needs_a_picture_in_the_library(picture, tmp_path):
    client, c = picture
    (tmp_path / "out.jpg").write_bytes((tmp_path / "pics" / "2024" / "1.jpg").read_bytes())  # real, but not in it
    assert post(client, "draw", {**BOX, "file": 99}).status_code == 404
    c.execute("UPDATE files SET rel='../out.jpg' WHERE id=2")
    assert post(client, "draw", {**BOX, "file": 2}).status_code == 404


def test_merge_moves_the_faces_and_keeps_the_noes_that_still_hold(page):
    client, c = page
    ann = post(client, "name", {"faces": G1, "name": "Ann", "except": [6]}).json()["person"]
    dup = post(client, "name", {"faces": [6, 7, 8], "name": "Anne"}).json()["person"]
    c.execute("INSERT INTO face_no VALUES (9, ?)", (dup,))
    c.execute("UPDATE faces SET file_id=1, x=.5 WHERE id=7")
    assert client.get(f"/api/people/merge-check?person={dup}&into={ann}", headers=HEAD).json() == {"both": 1}
    assert post(client, "merge", {"person": dup, "into": ann}).json() == {"faces": 3, "name": "Ann"}
    assert named(c, ann) == {1, 2, 3, 4, 5, 6, 7, 8}
    assert [tuple(r) for r in c.execute("SELECT * FROM face_no")] == [(9, ann)]  # 6 is hers after all
    assert post(client, "merge", {"person": dup, "into": ann}).status_code == 404
    assert post(client, "merge", {"person": ann, "into": ann}).status_code == 400
