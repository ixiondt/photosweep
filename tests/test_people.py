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
READS = ["/api/people", "/api/people/groups", "/api/people/faces?kind=group&id=1", "/face/1"]
WRITES = ["name", "ignore", "unignore", "answer", "rename", "remove"]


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
    assert all(post(client, r, {"group": 1, "name": "Ann"}).status_code == 404 for r in WRITES)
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
    r = post(client, "name", {"group": 1, "name": "  Ann   Lee ", "except": [3]}).json()
    assert (r["name"], r["new"], r["faces"]) == ("Ann Lee", True, 5)
    assert named(c, r["person"]) == {1, 2, 4, 5, 6}
    assert [tuple(x) for x in c.execute("SELECT * FROM face_no")] == [(3, r["person"])]
    again = post(client, "name", {"group": 2, "name": "ann lee"}).json()  # same person, whatever the case
    assert again["person"] == r["person"] and again["new"] is False and again["name"] == "Ann Lee"
    assert len(named(c, r["person"])) == 11


def test_a_rebuilt_group_names_nobody(page):
    client, c = page
    post(client, "name", {"group": 1, "name": "Ann"})
    for route, body in (("name", {"group": 1, "name": "Ben"}), ("ignore", {"group": 1}), ("ignore", {"group": 77})):
        r = post(client, route, body)
        assert r.status_code == 409 and r.json()["code"] == "GROUP_CHANGED"
    assert c.execute("SELECT count(*) FROM people").fetchone()[0] == 1


@pytest.mark.parametrize("name", ["", "   ", "x" * 61, "a/b", "a\\b", "..", "a\x00b", "a‮b", None, 7])
def test_bad_names_are_refused(page, name):
    client, c = page
    assert post(client, "name", {"group": 1, "name": name}).status_code == 400
    assert c.execute("SELECT count(*) FROM people").fetchone()[0] == 0


def test_yes_names_and_never_takes_a_face_from_someone_else(page):
    client, c = page
    ann = post(client, "name", {"group": 1, "name": "Ann"}).json()["person"]
    c.execute("INSERT INTO people (name, created_at) VALUES ('Ben','x')")
    ben = c.execute("SELECT id FROM people WHERE name='Ben'").fetchone()[0]
    assert post(client, "answer", {"ids": [1, 7], "person": ben, "yes": True}).json() == {"updated": 1}
    assert named(c, ben) == {7} and 1 in named(c, ann)
    assert post(client, "answer", {"ids": [8], "person": 999, "yes": True}).status_code == 404
    assert post(client, "answer", {"ids": [8], "person": ben}).status_code == 400


def test_no_removes_the_name_or_the_guess_and_is_remembered(page):
    client, c = page
    ann = post(client, "name", {"group": 1, "name": "Ann"}).json()["person"]
    c.execute("UPDATE faces SET guess_id=?, guess_sim=.5 WHERE id=7", (ann,))
    assert post(client, "answer", {"ids": [1, 7], "person": ann, "yes": False}).json() == {"updated": 2}
    assert named(c, ann) == {2, 3, 4, 5, 6}
    assert {r[0] for r in c.execute("SELECT face_id FROM face_no WHERE person_id=?", (ann,))} == {1, 7}
    assert c.execute("SELECT guess_id FROM faces WHERE id=7").fetchone()[0] is None


def test_guesses_list_the_clear_ones_before_the_close_calls(page):
    client, c = page
    ann = post(client, "name", {"group": 1, "name": "Ann"}).json()["person"]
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
    ann = post(client, "name", {"group": 1, "name": "Ann"}).json()["person"]
    ben = post(client, "name", {"group": 2, "name": "Ben"}).json()["person"]
    assert post(client, "rename", {"person": ben, "name": "ANN"}).json()["code"] == "NAME_TAKEN"
    assert post(client, "rename", {"person": ben, "name": "BEN"}).json()["name"] == "BEN"
    assert post(client, "remove", {"person": ann}).json() == {"faces": 6}
    from photosweep import faces
    assert faces.waiting(c) == 6  # so the service groups them again
    assert post(client, "remove", {"person": ann}).status_code == 404


def test_ignore_hides_a_group_and_unignore_brings_it_back(page):
    client, c = page
    assert post(client, "ignore", {"group": 1}).json() == {"faces": 6}
    assert client.get("/api/people/groups", headers=HEAD).json()["total"] == 1
    assert post(client, "unignore", {}).json() == {"faces": 6}
    from photosweep import faces
    assert faces.waiting(c) == 12


def test_the_audit_log_never_holds_a_name(page):
    client, c = page
    p = post(client, "name", {"group": 1, "name": "Zebedee"}).json()["person"]
    post(client, "rename", {"person": p, "name": "Zachariah"})
    post(client, "remove", {"person": p})
    log = " ".join(r["detail"] for r in c.execute("SELECT detail FROM audit"))
    assert "Zebedee" not in log and "Zachariah" not in log
    from photosweep import db
    assert c.execute("SELECT count(*) FROM audit").fetchone()[0] == 3 and db.verify_audit(c)[0]
