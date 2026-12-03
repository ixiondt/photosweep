"""Teach Nextcloud Recognize the people named here.

Recognize runs its own face detector, so its faces are not photosweep's: the two
are matched by **same file + overlapping box** (both store x/y/w/h as fractions).
Each matched Recognize detection is then assigned to that person's Recognize
cluster. Recognize's cluster row carries no derived state (id, title, user_id
only), so a `cluster_id` reassignment is complete, and reversible from a table
backup; this tool emits the apply map and the transactional SQL rather than
writing to the live database itself.

photosweep (its guest) cannot reach the Nextcloud database directly, so the
Recognize side is handed in as a TSV extracted on the Nextcloud host. The full
extract / apply / undo runbook is in scripts/README-recognize-sync.md.

Faces Recognize never detected cannot be taught (there is nothing to label);
they are reported as unmatched. Nothing here reads a photo.
"""
import argparse
import collections
import sys

from . import config, db

IOU_CUT = 0.30


def iou(a, b):
    """Overlap of two (x, y, w, h) boxes, 0..1."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def load_recognize(path):
    """rel -> [(det_id, (x, y, w, h), current_title)] from a TSV whose columns are
    rel, det_id, x, y, width, height, cluster_id, title (title '' when none)."""
    by = collections.defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 8:
                continue
            rel, did, x, y, w, h, _cid, title = p[:8]
            by[rel].append((int(did), (float(x), float(y), float(w), float(h)), title))
    return by


def load_named_faces(conn):
    """[(person_id, name, rel, (x, y, w, h))] for every named face in photosweep."""
    return [(pid, name, rel, (x, y, w, h)) for pid, name, rel, x, y, w, h in conn.execute(
        "SELECT f.person_id, pe.name, p.rel, f.x, f.y, f.w, f.h FROM faces f "
        "JOIN files p ON p.id = f.file_id JOIN people pe ON pe.id = f.person_id "
        "WHERE f.person_id IS NOT NULL")]


def match(named, rec_by_rel, iou_cut=IOU_CUT):
    """Match photosweep's named faces to Recognize detections, one-to-one within
    each photo (a detection is never claimed by two people). Returns
    (matches, unmatched, conflicts): matches is a list of
    (person_id, name, det_id, current_title, iou); unmatched is a Counter by
    person_id; conflicts maps a det_id to the people set when one slipped through."""
    by_rel = collections.defaultdict(list)
    for pid, name, rel, box in named:
        by_rel[rel].append((pid, name, box))
    matches, unmatched, claims = [], collections.Counter(), collections.defaultdict(set)
    for rel, faces in by_rel.items():
        dets = rec_by_rel.get(rel, [])
        pairs = []
        for fi, (pid, name, fbox) in enumerate(faces):
            for di, (did, dbox, title) in enumerate(dets):
                j = iou(fbox, dbox)
                if j >= iou_cut:
                    pairs.append((j, fi, di))
        pairs.sort(reverse=True)
        usedf, usedd = set(), set()
        for j, fi, di in pairs:
            if fi in usedf or di in usedd:
                continue
            usedf.add(fi)
            usedd.add(di)
            pid, name, _ = faces[fi]
            did, _, title = dets[di]
            matches.append((pid, name, did, title, j))
            claims[did].add(pid)
        for fi, (pid, name, _box) in enumerate(faces):
            if fi not in usedf:
                unmatched[pid] += 1
    conflicts = {d: ps for d, ps in claims.items() if len(ps) > 1}
    return matches, unmatched, conflicts


def targets(matches, family=None):
    """(det_id, target_title) per match. `family` maps a photosweep name to an
    existing Recognize cluster title, so the same person is not duplicated."""
    family = family or {}
    return [(did, family.get(name, name)) for _pid, name, did, _title, _j in matches]


def parse_family(spec):
    """'A=B,C=D' -> {'A': 'B', 'C': 'D'} (whitespace around each side trimmed)."""
    out = {}
    for part in filter(None, (s.strip() for s in (spec or "").split(","))):
        if "=" not in part:
            raise ValueError(f"family entry needs 'name=cluster': {part!r}")
        k, v = part.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def report(named, matches, unmatched, conflicts, family, out=sys.stdout):
    """Human-readable dry run. Names are the owner's own; nothing is a photo."""
    family = family or {}
    named_per = collections.Counter(pid for pid, *_ in named)
    name_of = {pid: name for pid, name, *_ in named}
    per = collections.defaultdict(lambda: {"matched": 0, "cur": collections.Counter()})
    for pid, name, did, title, j in matches:
        per[pid]["matched"] += 1
        per[pid]["cur"][title or "(unnamed/unassigned)"] += 1
    w = out.write
    w("=== DRY RUN: photosweep -> Recognize ===\n")
    w(f"named faces: {len(named)}   people: {len(named_per)}\n")
    w(f"matched: {len(matches)}   unmatched: {sum(unmatched.values())}   conflicts: {len(conflicts)}\n")
    if matches:
        js = sorted(j for *_, j in matches)
        w(f"match IoU: min {js[0]:.2f}  median {js[len(js) // 2]:.2f}  (cut {IOU_CUT})\n")
    w("\n")
    w(f"{'person':20} {'named':>5} {'match':>5} {'unmat':>5}  target cluster\n")
    w("-" * 72 + "\n")
    reuse = new = 0
    for pid in sorted(named_per, key=lambda p: -per[p]["matched"]):
        nm = name_of[pid]
        tgt = family.get(nm, nm)
        if nm in family:
            label = f"REUSE '{tgt}'"
            reuse += 1
        else:
            label = f"NEW '{tgt}'"
            new += 1
        w(f"{nm[:20]:20} {named_per[pid]:5d} {per[pid]['matched']:5d} {unmatched[pid]:5d}  {label}\n")
    w(f"\nreuse existing cluster: {reuse}   new cluster: {new}\n")
    if conflicts:
        w(f"WARNING: {len(conflicts)} detection(s) claimed by >1 person; left unassigned above is false -- investigate\n")


APPLY_SQL = """\
-- Generated by photosweep.recognize_sync. Run with psql on the Nextcloud host.
-- Transactional: any error rolls the whole thing back. Undo = restore the
-- table backup taken before this (see scripts/README-recognize-sync.md).
\\set ON_ERROR_STOP on
BEGIN;
CREATE TEMP TABLE psmap(det_id bigint, title text);
\\copy psmap FROM '{map_path}' WITH (FORMAT text)
SELECT 'map_rows' AS k, count(*) AS v FROM psmap;
INSERT INTO oc_recognize_face_clusters (title, user_id)
  SELECT DISTINCT m.title, '{user}' FROM psmap m
  WHERE NOT EXISTS (SELECT 1 FROM oc_recognize_face_clusters c
                    WHERE c.title = m.title AND c.user_id = '{user}');
WITH upd AS (
  UPDATE oc_recognize_face_detections d SET cluster_id = c.id
  FROM psmap m JOIN oc_recognize_face_clusters c
    ON c.title = m.title AND c.user_id = '{user}'
  WHERE d.id = m.det_id AND d.user_id = '{user}'
  RETURNING d.id)
SELECT 'detections_updated' AS k, count(*) AS v FROM upd;
COMMIT;
"""


def write_outputs(tgts, map_path, sql_path, user):
    with open(map_path, "w", encoding="utf-8", newline="\n") as f:
        for did, title in tgts:
            f.write(f"{did}\t{title}\n")
    if "'" in user:
        raise ValueError("user id must not contain a quote")
    with open(sql_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(APPLY_SQL.format(map_path=map_path.replace("\\", "/"), user=user))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Match photosweep names to Recognize detections (dry run; emits apply map + SQL).")
    ap.add_argument("--recognize", required=True, help="TSV of Recognize detections extracted on the Nextcloud host")
    ap.add_argument("--db", default=None, help="photosweep database (default: configured DB_PATH)")
    ap.add_argument("--user", required=True, help="Nextcloud user id the faces belong to")
    ap.add_argument("--iou", type=float, default=IOU_CUT)
    ap.add_argument("--family", default="", help="name=cluster pairs to reuse existing clusters, comma-separated")
    ap.add_argument("--out-map", default="apply_map.tsv")
    ap.add_argument("--out-sql", default="apply.sql")
    a = ap.parse_args(argv)
    family = parse_family(a.family)
    conn = db.connect(a.db or config.DB_PATH)
    named = load_named_faces(conn)
    rec = load_recognize(a.recognize)
    matches, unmatched, conflicts = match(named, rec, a.iou)
    report(named, matches, unmatched, conflicts, family)
    tgts = targets(matches, family)
    write_outputs(tgts, a.out_map, a.out_sql, a.user)
    sys.stdout.write(f"\nwrote {a.out_map} ({len(tgts)} rows) and {a.out_sql}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
