# recognize_sync — teach Nextcloud Recognize the people named in photosweep

photosweep and the Nextcloud **Recognize** app each run their own face detector,
so their faces are different objects. This tool matches a photosweep-named face
to the Recognize detection in the **same photo whose box overlaps it**, then
assigns that detection to the person's Recognize cluster — giving your photosweep
names to Nextcloud Photos → People.

It is **read-only by itself**: it prints a dry run and writes two files —
`apply_map.tsv` (detection → cluster title) and `apply.sql` (a transaction you
run on the Nextcloud database). Recognize's cluster row has no derived state
(`id, title, user_id`), so a `cluster_id` reassignment is complete and fully
reversible from a table backup.

Faces Recognize never detected can't be taught (nothing to label); they show up
as `unmatched`.

## 1. Extract the Recognize detections (on the Nextcloud host)

Recognize stores detections in `oc_recognize_face_detections` (coords are
fractions) and names in `oc_recognize_face_clusters (id, title, user_id)`. Dump
the detections for one user, joined to their file paths, as TSV:

```sh
cd /var/www/nextcloud            # your Nextcloud root
occ(){ sudo -u www-data php occ "$@"; }
export PGPASSWORD="$(occ config:system:get dbpassword)"
psql -t -A -F$'\t' -h "$(occ config:system:get dbhost)" \
     -U "$(occ config:system:get dbuser)" -d "$(occ config:system:get dbname)" -c \
"SELECT substring(fc.path from 'files/Pics/(.*)'), d.id, d.x, d.y, d.width, d.height,
        coalesce(d.cluster_id,-1), coalesce(cl.title,'')
 FROM oc_recognize_face_detections d
 JOIN oc_filecache fc ON fc.fileid = d.file_id
 LEFT JOIN oc_recognize_face_clusters cl ON cl.id = d.cluster_id
 WHERE d.user_id = '<USER>' AND fc.path LIKE 'files/Pics/%';" > rec_dets.tsv
```

`files/Pics/` is the album root under which photosweep's `rel` paths live; change
it if your library sits elsewhere. Copy `rec_dets.tsv` to where photosweep runs.

## 2. Dry run + emit the apply files (where photosweep runs)

```sh
python -m photosweep.recognize_sync \
  --recognize rec_dets.tsv --user <USER> \
  --family "Shortname A=Full Cluster A,Shortname B=Full Cluster B" \
  --out-map apply_map.tsv --out-sql apply.sql
```

`--family` reuses clusters you already named by hand in Recognize, so a person
isn't duplicated: map each photosweep name onto its existing Recognize cluster
title. Everyone else gets a new cluster named as in photosweep. Read the printed
report: `matched`, `unmatched`, per-person target, and the median match IoU
(expect ~0.8; a low median means the two detectors disagree — raise `--iou`).

The map is written only in the form the host-side engine accepts, so the
button and this manual path take the same file: ASCII, one
`<detection id><TAB><title>` line each, sorted by bytes, LF endings, each id
once, at most 50,000 lines, 500 distinct titles and 4 MiB. A title is 1-80
characters of `A-Z a-z 0-9`, space, `.`, `_` and `-`, starting with a letter or
digit. A name outside that (an apostrophe, an accent) stops the run with exit
**65** and no map written; the message gives the entry's position in the match
list, never the name. Rename the person, or map the name to an ASCII title with
`--family`. The report printed to stdout stays under 64 KiB, its counts above
the per-person table.

## 3. Back up, then apply (on the Nextcloud host)

**Back up the two tables first — this is the undo:**

```sh
PGPASSWORD="$(occ config:system:get dbpassword)" pg_dump \
  -h "$(occ config:system:get dbhost)" -U "$(occ config:system:get dbuser)" \
  -d "$(occ config:system:get dbname)" \
  -t oc_recognize_face_detections -t oc_recognize_face_clusters > recognize-backup.sql
```

Copy `apply_map.tsv` next to `apply.sql`, then run the transaction (it rolls back
whole on any error and prints `detections_updated`):

```sh
PGPASSWORD="$(occ config:system:get dbpassword)" psql \
  -h "$(occ config:system:get dbhost)" -U "$(occ config:system:get dbuser)" \
  -d "$(occ config:system:get dbname)" -f apply.sql
```

Refresh Nextcloud Photos → People; the names appear (no reindex). Re-running is
idempotent: existing clusters are reused, already-correct detections are no-ops.

## Undo

```sh
PGPASSWORD="$(occ config:system:get dbpassword)" psql \
  -h "$(occ config:system:get dbhost)" -U "$(occ config:system:get dbuser)" \
  -d "$(occ config:system:get dbname)" -f recognize-backup.sql
```

## Notes

- Titled clusters survive Recognize's re-clustering, so taught names persist.
- `apply_map.tsv` pairs a detection id with a person's name — treat it as private
  and delete it when done.
- The tool reads photosweep's own database and the extracted TSV; it never reads
  a photo and never writes to Nextcloud itself.
