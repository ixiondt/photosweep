"""The map recognize_sync writes is the map the node engine accepts, byte for byte.

The cases come from the engine's own test script (tests/recognize_engine_cases.py
says where). A map the engine would refuse is refused here first, naming the
entry by its position and never printing the name in it.
"""
import hashlib
import io
import sqlite3

import pytest

import recognize_engine_cases as cases
from photosweep import db
from photosweep import recognize_sync as rs

ALL_REFUSED = {**cases.REFUSED_MAPS, **cases.big_maps()}

# A word from each refused map that must never appear in a refusal message.
SECRETS = ("Ann", "Bob", "Brien", "Jos", "DROP", "extra", "copy")


@pytest.mark.parametrize("name", sorted(ALL_REFUSED))
def test_the_map_check_refuses_every_map_the_engine_refuses(name):
    with pytest.raises(rs.MapRefused) as e:
        rs.check_map(ALL_REFUSED[name])
    assert not any(s in str(e.value) for s in SECRETS), str(e.value)


@pytest.mark.parametrize("name", sorted(cases.ACCEPTED_MAPS))
def test_the_map_check_accepts_every_map_the_engine_accepts(name):
    data = cases.ACCEPTED_MAPS[name]
    assert rs.check_map(data) == data.count(b"\n")


def _canonical(data):
    """What the engine hashes: the same lines, sorted under LC_ALL=C (by bytes)."""
    return b"".join(sorted(data.splitlines(keepends=True)))


@pytest.mark.parametrize("name", ["honest run", "edge rows", "reordered map"])
def test_the_map_written_is_the_engines_canonical_bytes(name):
    data = cases.ACCEPTED_MAPS[name]
    entries = [(int(i), t.decode("ascii")) for i, t in
               (line.split(b"\t") for line in data.splitlines())]
    out = rs.map_bytes(list(reversed(entries)))
    assert out == _canonical(data)
    assert hashlib.sha256(out).hexdigest() == hashlib.sha256(_canonical(data)).hexdigest()


def test_an_empty_map_is_empty_bytes():
    assert rs.map_bytes([]) == b""


# The titles inside the engine's refused maps, one per entry.
BAD_TITLES = {
    "a quote": "O'Brien",
    "a semicolon": "Ann; DROP TABLE oc_users",
    "a backslash command": "\\! id",
    "a backslash mid-title": "An\\n",
    "an end-of-data mark": "Ann\\.x",
    "a NULL escape": "A\\N",
    "a newline": "Ann\n\\copy psmap FROM PROGRAM id",
    "a CR": "Ann\r",
    "a NUL": "A\x00nn",
    "a third column": "Ann\textra",
    "an empty title": "",
    "a leading space": " Ann",
    "81 characters": "A" * 81,
    "an accent": "Jos\u00e9",
}


@pytest.mark.parametrize("kind", sorted(BAD_TITLES))
def test_a_bad_title_is_refused_by_its_position_without_its_text(kind):
    with pytest.raises(rs.MapRefused) as e:
        rs.map_bytes([(10, "Alfred Example"), (11, BAD_TITLES[kind])])
    msg = str(e.value)
    assert "entry 2" in msg
    assert not any(s in msg for s in SECRETS + ("Alfred",)), msg


@pytest.mark.parametrize("did", [-1, 0, 10 ** 18, "010", "1a", True])
def test_a_bad_detection_id_is_refused(did):
    with pytest.raises(rs.MapRefused) as e:
        rs.map_bytes([(did, "Ann")])
    assert "entry 1" in str(e.value)


def test_a_repeated_detection_id_names_both_entries():
    with pytest.raises(rs.MapRefused) as e:
        rs.map_bytes([(10, "Ann"), (11, "Bea"), (10, "Bob")])
    assert "entries 1 and 3" in str(e.value) and "Bob" not in str(e.value)


def test_the_row_title_and_size_limits():
    assert rs.map_bytes([(i, "Ann") for i in range(1, 50001)]).count(b"\n") == 50000
    with pytest.raises(rs.MapRefused, match="50,000"):
        rs.map_bytes([(i, "Ann") for i in range(1, 50002)])
    assert rs.map_bytes([(i, f"P{i}") for i in range(1, 501)]).count(b"\n") == 500
    with pytest.raises(rs.MapRefused, match="500"):
        rs.map_bytes([(i, f"P{i}") for i in range(1, 502)])
    # within the row and title limits, but long ids and titles pass 4 MiB
    big = [(10 ** 17 + i, f"P{i % 500:03d}" + "x" * 76) for i in range(50000)]
    with pytest.raises(rs.MapRefused, match="4194304"):
        rs.map_bytes(big)


def test_a_refused_map_writes_no_file(tmp_path):
    m, s = tmp_path / "map.tsv", tmp_path / "apply.sql"
    with pytest.raises(rs.MapRefused):
        rs.write_outputs([(10, "Ann"), (11, "O'Brien")], str(m), str(s), "someuser")
    assert not m.exists() and not s.exists()


def test_a_non_canonical_id_in_the_extract_is_refused_by_line(tmp_path):
    p = tmp_path / "rec.tsv"
    p.write_text("a.jpg\t5\t0.1\t0.1\t0.2\t0.2\t-1\t\n"
                 "a.jpg\t06\t0.5\t0.5\t0.1\t0.1\t-1\t\n", encoding="utf-8")
    with pytest.raises(rs.MapRefused, match="line 2"):
        rs.load_recognize(str(p))


# ---- the whole matcher, as the node runs it ----------------------------------

def _library(tmp_path, names):
    """A photosweep database with one named face per name, each in its own photo,
    and the Recognize extract with one overlapping detection per photo."""
    path = str(tmp_path / "ps.db")
    conn = db.connect(path)
    rec = []
    for i, name in enumerate(names, start=1):
        fid = conn.execute("INSERT INTO files (rel, size, mtime) VALUES (?, 1, '2026')",
                           (f"2024/{i}.jpg",)).lastrowid
        pid = conn.execute("INSERT INTO people (name, created_at) VALUES (?, '2026')", (name,)).lastrowid
        conn.execute("INSERT INTO faces (file_id, x, y, w, h, score, vec, person_id) "
                     "VALUES (?, 0.1, 0.1, 0.2, 0.2, 1, x'00', ?)", (fid, pid))
        rec.append(f"2024/{i}.jpg\t{100 + i}\t0.11\t0.11\t0.2\t0.2\t-1\t\n")
    conn.close()
    (tmp_path / "rec.tsv").write_text("".join(rec), encoding="utf-8")
    return path


def _main(tmp_path, dbpath, *extra):
    return rs.main(["--recognize", str(tmp_path / "rec.tsv"), "--db", dbpath, "--user", "someuser",
                    "--out-map", str(tmp_path / "map.tsv"), "--out-sql", str(tmp_path / "apply.sql"),
                    *extra])


def test_the_matcher_refuses_a_name_the_engine_would_refuse(tmp_path, capsys):
    dbpath = _library(tmp_path, ["Alfred Example", "Jos\u00e9 Example"])
    assert _main(tmp_path, dbpath) == rs.EXIT_MAP_REFUSED
    err = capsys.readouterr().err
    assert "entry" in err and "Jos" not in err
    assert not (tmp_path / "map.tsv").exists()


def test_a_family_mapping_to_an_ascii_title_lets_it_through(tmp_path):
    dbpath = _library(tmp_path, ["Alfred Example", "Jos\u00e9 Example"])
    assert _main(tmp_path, dbpath, "--family", "Jos\u00e9 Example=Jose Example") == 0
    data = (tmp_path / "map.tsv").read_bytes()
    assert data == b"101\tAlfred Example\n102\tJose Example\n"
    assert rs.check_map(data) == 2


def test_the_report_fits_the_engines_cap_and_its_numbers_come_first(tmp_path, capsys):
    # 3,000 people with long names would print a table far over 64 KiB
    names = [f"Person {i:04d} " + "\u00e9" * 60 for i in range(3000)]
    named = [(i, n, f"{i}.jpg", (0.1, 0.1, 0.2, 0.2)) for i, n in enumerate(names)]
    rec = {f"{i}.jpg": [(i + 1, (0.1, 0.1, 0.2, 0.2), "")] for i in range(3000)}
    matches, unmatched, conflicts = rs.match(named, rec)
    buf = io.StringIO()
    rs.report(named, matches, unmatched, conflicts, {}, out=buf)
    text = buf.getvalue()
    assert len(text.encode("utf-8")) <= rs.REPORT_BUDGET < rs.REPORT_MAX_BYTES
    lines = text.splitlines()
    assert "matched: 3000   unmatched: 0   conflicts: 0" in lines
    counts = next(i for i, ln in enumerate(lines) if "new cluster: 3000" in ln)
    first_row = next(i for i, ln in enumerate(lines) if ln.startswith("Person "))
    assert counts < first_row
    assert any("more people not shown" in ln for ln in lines)


def test_main_is_unchanged_for_a_good_library(tmp_path, capsys):
    dbpath = _library(tmp_path, ["Alfred Example", "Bramble"])
    assert _main(tmp_path, dbpath) == 0
    out = capsys.readouterr().out
    assert "matched: 2" in out
    assert (tmp_path / "map.tsv").read_bytes() == b"101\tAlfred Example\n102\tBramble\n"
    assert sqlite3.connect(dbpath).execute("SELECT count(*) FROM faces").fetchone()[0] == 2
