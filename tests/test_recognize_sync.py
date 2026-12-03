"""recognize_sync matching logic. No model, no Nextcloud: made-up boxes."""
import io

import pytest

from photosweep import recognize_sync as rs


def test_iou_basics():
    assert rs.iou((0, 0, 1, 1), (0, 0, 1, 1)) == pytest.approx(1.0)
    assert rs.iou((0, 0, 1, 1), (2, 2, 1, 1)) == 0.0
    assert rs.iou((0, 0, 1, 1), (0.5, 0, 1, 1)) == pytest.approx(0.5 / 1.5)


def test_match_pairs_same_file_overlapping_box():
    named = [(1, "Ann", "a.jpg", (0.10, 0.10, 0.20, 0.20))]
    rec = {"a.jpg": [(500, (0.11, 0.11, 0.20, 0.20), "")]}
    matches, unmatched, conflicts = rs.match(named, rec)
    assert len(matches) == 1 and matches[0][2] == 500 and not unmatched and not conflicts


def test_no_overlap_is_unmatched():
    named = [(1, "Ann", "a.jpg", (0.0, 0.0, 0.1, 0.1))]
    rec = {"a.jpg": [(7, (0.8, 0.8, 0.1, 0.1), "")]}
    matches, unmatched, conflicts = rs.match(named, rec)
    assert not matches and unmatched[1] == 1


def test_a_detection_is_never_claimed_by_two_people():
    # two people in one photo; each must take a different detection, not the same best one
    named = [(1, "Ann", "p.jpg", (0.10, 0.10, 0.20, 0.20)),
             (2, "Bea", "p.jpg", (0.60, 0.60, 0.20, 0.20))]
    rec = {"p.jpg": [(10, (0.11, 0.11, 0.20, 0.20), ""), (11, (0.61, 0.61, 0.20, 0.20), "")]}
    matches, unmatched, conflicts = rs.match(named, rec)
    assert not conflicts
    assert {(pid, did) for pid, _n, did, _t, _j in matches} == {(1, 10), (2, 11)}


def test_more_people_than_detections_leaves_one_unmatched():
    named = [(1, "Ann", "p.jpg", (0.10, 0.10, 0.20, 0.20)),
             (2, "Bea", "p.jpg", (0.12, 0.12, 0.20, 0.20))]  # both near the only detection
    rec = {"p.jpg": [(10, (0.11, 0.11, 0.20, 0.20), "")]}
    matches, unmatched, _ = rs.match(named, rec)
    assert len(matches) == 1 and sum(unmatched.values()) == 1  # best IoU wins the one detection


def test_targets_apply_family_mapping():
    matches = [(1, "Al", 10, "", 0.9), (2, "Bramble", 11, "", 0.8)]
    fam = {"Al": "Alfred Example"}  # reuse an existing cluster named by hand
    assert rs.targets(matches, fam) == [(10, "Alfred Example"), (11, "Bramble")]


def test_parse_family():
    assert rs.parse_family("A=B, C = D") == {"A": "B", "C": "D"}
    assert rs.parse_family("") == {}
    with pytest.raises(ValueError):
        rs.parse_family("bogus")


def test_load_recognize_reads_tsv(tmp_path):
    p = tmp_path / "rec.tsv"
    p.write_text("2024/x.jpg\t5\t0.1\t0.2\t0.3\t0.4\t-1\t\n"
                 "2024/x.jpg\t6\t0.5\t0.5\t0.1\t0.1\t9\tAnn\n", encoding="utf-8")
    by = rs.load_recognize(str(p))
    assert len(by["2024/x.jpg"]) == 2 and by["2024/x.jpg"][1] == (6, (0.5, 0.5, 0.1, 0.1), "Ann")


def test_report_counts(capsys):
    named = [(1, "Ann", "a.jpg", (0.1, 0.1, 0.2, 0.2)), (1, "Ann", "b.jpg", (0.1, 0.1, 0.2, 0.2))]
    rec = {"a.jpg": [(10, (0.1, 0.1, 0.2, 0.2), "")]}
    matches, unmatched, conflicts = rs.match(named, rec)
    buf = io.StringIO()
    rs.report(named, matches, unmatched, conflicts, {}, out=buf)
    text = buf.getvalue()
    assert "named faces: 2" in text and "matched: 1" in text and "NEW 'Ann'" in text


def test_write_outputs(tmp_path):
    tgts = [(10, "Alfred Example"), (11, "Bramble")]
    m = tmp_path / "map.tsv"; s = tmp_path / "apply.sql"
    rs.write_outputs(tgts, str(m), str(s), "someuser")
    assert m.read_text(encoding="utf-8") == "10\tAlfred Example\n11\tBramble\n"
    sql = s.read_text(encoding="utf-8")
    assert "user_id = 'someuser'" in sql and "BEGIN;" in sql and "COMMIT;" in sql
    with pytest.raises(ValueError):
        rs.write_outputs(tgts, str(m), str(s), "bad'user")
