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
import re
import sys

from . import config, db

IOU_CUT = 0.30

# The map contract, exactly as the node engine enforces it (its README, "The map
# photosweep must write", and its validate_map). A map that breaks any of these
# is refused here, before it is written, so the engine never sees it.
ID_RE = re.compile(r"[1-9][0-9]{0,17}")                    # no sign, no leading zero, fits a bigint
TITLE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._-]{0,79}")  # ASCII only, 1-80 characters
LINE_RE = re.compile(rb"[1-9][0-9]{0,17}\t[A-Za-z0-9][A-Za-z0-9 ._-]{0,79}")
MAP_MAX_BYTES = 4194304
MAP_MAX_ROWS = 50000
MAP_MAX_TITLES = 500
REPORT_MAX_BYTES = 65536    # the engine refuses a longer report
REPORT_BUDGET = 48 * 1024   # what this report allows itself, well inside that
EXIT_MAP_REFUSED = 65       # EX_DATAERR: the engine shows it as "match failed ... (exit 65)"


class MapRefused(ValueError):
    """The map would be refused by the engine. The message names an entry or a
    line by its position, never its contents (titles are people's names)."""


def check_map(data):
    """The engine's validate_map on the bytes of a map: refuse on the first thing
    wrong, in the engine's order. Returns the row count."""
    if len(data) > MAP_MAX_BYTES:
        raise MapRefused(f"map refused: over {MAP_MAX_BYTES} bytes")
    if data and not data.endswith(b"\n"):
        raise MapRefused("map refused: the last line has no newline")
    if any(b not in (9, 10) and not 32 <= b <= 126 for b in data):
        raise MapRefused("map refused: a control character or a byte above 0x7f")
    lines = data.split(b"\n")[:-1] if data else []
    for n, line in enumerate(lines, start=1):
        if not LINE_RE.fullmatch(line):
            raise MapRefused(f"map refused: line {n} is not <id><TAB><title of 1-80 [A-Za-z0-9 ._-]>")
    if len(lines) > MAP_MAX_ROWS:
        raise MapRefused(f"map refused: {len(lines):,} rows, over {MAP_MAX_ROWS:,}")
    ids = [line.split(b"\t", 1)[0] for line in lines]
    if len(set(ids)) != len(ids):
        raise MapRefused("map refused: a detection id appears twice (a conflict)")
    titles = {line.split(b"\t", 1)[1] for line in lines}
    if len(titles) > MAP_MAX_TITLES:
        raise MapRefused(f"map refused: {len(titles)} distinct titles, over {MAP_MAX_TITLES}")
    return len(lines)


def map_bytes(tgts):
    """[(det_id, title)] -> the map's bytes, in the engine's canonical form: one
    `<id><TAB><title><LF>` per entry, ASCII, sorted by bytes (the order the node's
    `LC_ALL=C sort` gives), so the file written is the very bytes the node
    hashes. Each entry is checked by the engine's rule first and a bad one is
    named by its 1-based position in the match list."""
    first = {}
    for n, (did, title) in enumerate(tgts, start=1):
        if isinstance(did, bool) or not isinstance(did, int) or not ID_RE.fullmatch(str(did)):
            raise MapRefused(f"entry {n}: the detection id is not 1-18 digits without a leading zero")
        if not isinstance(title, str) or not TITLE_RE.fullmatch(title):
            raise MapRefused(f"entry {n}: the name is not 1-80 characters of A-Z a-z 0-9 space . _ - "
                             "starting with a letter or digit; rename the person, or map the name "
                             "to such a title with --family")
        if did in first:
            raise MapRefused(f"entries {first[did]} and {n} name the same detection")
        first[did] = n
    if len(tgts) > MAP_MAX_ROWS:
        raise MapRefused(f"map refused: {len(tgts):,} rows, over {MAP_MAX_ROWS:,}")
    if len({t for _d, t in tgts}) > MAP_MAX_TITLES:
        raise MapRefused(f"map refused: more than {MAP_MAX_TITLES} distinct names")
    data = b"".join(sorted(f"{did}\t{title}\n".encode("ascii") for did, title in tgts))
    check_map(data)   # the engine's own check, on the exact bytes to be written
    return data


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
        for n, line in enumerate(f, start=1):
            p = line.rstrip("\n").split("\t")
            if len(p) < 8:
                continue
            rel, did, x, y, w, h, _cid, title = p[:8]
            # The map must carry the id exactly as the extract has it, and the
            # engine takes only the canonical form; int() would quietly rewrite one.
            if not ID_RE.fullmatch(did):
                raise MapRefused(f"line {n} of the Recognize extract has a detection id that is not "
                                 "1-18 digits without a leading zero")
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


def report(named, matches, unmatched, conflicts, family, out=None):
    """Human-readable dry run. Names are the owner's own; nothing is a photo.

    The node reads this (capped at REPORT_MAX_BYTES, or it refuses the run) for
    the numbers on the `matched:` line and the `new cluster:` / `reuse existing
    cluster:` line, taking the first line that carries each. Both are printed
    before the per-person table, so no name in the table can be read as a
    number, and the table stops at REPORT_BUDGET bytes."""
    out = out or sys.stdout
    family = family or {}
    named_per = collections.Counter(pid for pid, *_ in named)
    name_of = {pid: name for pid, name, *_ in named}
    per = collections.defaultdict(lambda: {"matched": 0, "cur": collections.Counter()})
    for pid, name, did, title, j in matches:
        per[pid]["matched"] += 1
        per[pid]["cur"][title or "(unnamed/unassigned)"] += 1
    reuse = sum(1 for pid in named_per if name_of[pid] in family)
    new = len(named_per) - reuse
    head = ["=== DRY RUN: photosweep -> Recognize ===\n",
            f"named faces: {len(named)}   people: {len(named_per)}\n",
            f"matched: {len(matches)}   unmatched: {sum(unmatched.values())}   conflicts: {len(conflicts)}\n",
            f"reuse existing cluster: {reuse}   new cluster: {new}\n"]
    if matches:
        js = sorted(j for *_, j in matches)
        head.append(f"match IoU: min {js[0]:.2f}  median {js[len(js) // 2]:.2f}  (cut {IOU_CUT})\n")
    if conflicts:
        head.append(f"WARNING: {len(conflicts)} detection(s) claimed by >1 person; investigate\n")
    head += ["\n", f"{'person':20} {'named':>5} {'match':>5} {'unmat':>5}  target cluster\n", "-" * 72 + "\n"]
    text = "".join(head)
    used = len(text.encode("utf-8"))
    order = sorted(named_per, key=lambda p: -per[p]["matched"])
    shown = 0
    for pid in order:
        nm = name_of[pid]
        tgt = family.get(nm, nm)
        label = f"REUSE '{tgt}'" if nm in family else f"NEW '{tgt}'"
        row = f"{nm[:20]:20} {named_per[pid]:5d} {per[pid]['matched']:5d} {unmatched[pid]:5d}  {label[:90]}\n"
        size = len(row.encode("utf-8"))
        if used + size > REPORT_BUDGET - 100:
            break
        text += row
        used += size
        shown += 1
    if shown < len(order):
        text += f"... {len(order) - shown} more people not shown\n"
    out.write(text)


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
    """Write the map (only if the engine would accept it) and the manual-runbook SQL."""
    data = map_bytes(tgts)
    if "'" in user:
        raise ValueError("user id must not contain a quote")
    with open(map_path, "wb") as f:
        f.write(data)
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
    try:
        rec = load_recognize(a.recognize)
        matches, unmatched, conflicts = match(named, rec, a.iou)
        report(named, matches, unmatched, conflicts, family)
        tgts = targets(matches, family)
        write_outputs(tgts, a.out_map, a.out_sql, a.user)
    except MapRefused as e:
        # Nothing is written; the node reports "match failed ... (exit 65)" and
        # the button says a name needs renaming. The message names a position only.
        sys.stderr.write(f"\nrefused, no map written: {e}\n")
        return EXIT_MAP_REFUSED
    sys.stdout.write(f"\nwrote {a.out_map} ({len(tgts)} rows) and {a.out_sql}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
