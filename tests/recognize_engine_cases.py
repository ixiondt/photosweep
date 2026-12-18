"""The node engine's own map cases, copied here as data.

Source: the engine's offline test script, test-recognize-sync.sh, at engine
revision cbba467 (its "honest run", "hostile or malformed maps", "edge rows",
"reordered map" and "empty map" cases), plus the exact text of the status lines
and refusal messages its run script prints. Every name below is invented, as it
is there. If the engine's script changes these cases, change them here in the
same piece of work: the tests that read this file are what keeps the map
photosweep writes and the map the engine accepts from drifting apart.

The engine prints some messages with a node path or a guest id in them; those
parts are replaced here with <...> placeholders. The app never matches on them.
"""

# Maps the engine refuses, byte for byte as its script writes them (printf
# escapes resolved). name -> bytes.
REFUSED_MAPS = {
    "a quote in a title": b"10\tAnn\n11\tO'Brien\n",
    "a semicolon in a title": b"10\tAnn; DROP TABLE oc_users\n",
    "a backslash command line": b"10\tAnn\n\\! id\n",
    "a backslash in a title": b"10\t\\! id\n",
    "a backslash mid-title": b"10\tAn\\n\n",
    "an end-of-data mark mid-title": b"10\tAnn\\.x\n",
    "a NULL escape mid-title": b"10\tA\\N\n",
    "a newline inside a title": b"10\tAnn\n\\copy psmap FROM PROGRAM id\n",
    "a CR (CRLF line)": b"10\tAnn\r\n",
    "a NUL byte": b"10\tA\x00nn\n",
    "a third column": b"10\tAnn\textra\n",
    "a non-digit id": b"1a\tAnn\n",
    "a negative id": b"-1\tAnn\n",
    "a zero-led id": b"010\tAnn\n",
    "an empty title": b"10\t\n",
    "a blank line": b"10\tAnn\n\n11\tBob\n",
    "a title over 80 characters": b"10\t" + b"A" * 81 + b"\n",
    "a non-ASCII title": b"10\tJos\xc3\xa9\n",
    "an unterminated last line": b"10\tAnn",
    "a duplicate detection id": b"10\tAnn\n10\tBob\n",
}


def big_maps():
    """The engine's generated refusals: `yes '7<TAB>Ann' | head -c 4300000`,
    `seq 1 50001` rows of Ann, and `seq 1 501` rows each with its own title."""
    return {
        "a file over 4 MiB": (b"7\tAnn\n" * 716667)[:4300000],
        "50,001 rows": b"".join(b"%d\tAnn\n" % i for i in range(1, 50002)),
        "501 distinct titles": b"".join(b"%d\tP%d\n" % (i, i) for i in range(1, 502)),
    }


# Cases the engine refuses that are not a property of the map alone, so the
# map check cannot see them: the report's `matched` disagreeing with the row
# count, an id the node never extracted, and no map written at all. The app's
# side of each is covered elsewhere (the report and map come from one list; ids
# come only from the extract; a refused map exits non-zero).
CROSS_CHECK_ONLY = ("a report that disagrees", "an id the node never extracted", "no map written")

# Maps the engine accepts.
ACCEPTED_MAPS = {
    "honest run": b"10\tAlfred Example\n11\tBramble\n",
    "edge rows": b"123456789012345678\t" + b"A" * 80 + b"\n1\tJr. A-B_c 9\n",
    "empty map (previews as nothing to do)": b"",
    "reordered map": b"11\tBramble\n10\tAlfred Example\n",
}

# What the engine prints, per exit status. (exit status, stdout line)
ENGINE_BUSY = (75, '{"status":"busy","verb":"apply","code":"BUSY",'
                   '"message":"another recognize-sync run is in progress; try again when it has finished"}')
ENGINE_DENIED = (1, '{"status":"error","code":"DENIED","message":"verb takes no arguments"}')
ENGINE_UNKNOWN_VERB = (2, '{"status":"error","code":"UNKNOWN_VERB","message":"unknown verb"}')


def engine_error(message, verb="apply"):
    """The line the engine's fail() prints (exit 1)."""
    return '{"status":"error","verb":"%s","message":"%s"}' % (verb, message)


# fail() messages, verbatim apart from the placeholders.
MSG_DAILY_LIMIT = "apply refused: 3 applies today already, the daily limit"
MSG_CAP_CHANGES = ("would change 1001 detections, over the cap of 1000; an operator can raise it "
                   "for one apply in <override file>")
MSG_CAP_CLUSTERS = ("would create 26 new clusters, over the cap of 25; an operator can raise it "
                    "for one apply in <override file>")
MSG_NO_DRY = "apply refused: no dry run on record; run dry first"
MSG_OTHER_MAP = "apply refused: this map is not the one the last dry run previewed; run dry again"
MSG_DRY_OLD = "apply refused: the dry run is older than 3600 seconds; run dry again"
MSG_EMPTY = "nothing to apply: the map is empty"
MSG_BAD_LINE = "apply map refused: line 2 is not <id><TAB><title of 1-80 [A-Za-z0-9 ._-]>"
MSG_MATCH_EXIT = "match failed on <guest> (exit {rc})"
MSG_STOPPED = "stopped during: match on <guest> (exit 143)"

# A clean dry run's status line (exit 0).
DRY_OK = ('{"status":"ok","verb":"dry","ts":"20261217-120000","detections":4,"matched":2,'
          '"unmatched":0,"changes":2,"new_clusters":2,"reuse_clusters":0,"max_changes":1000,'
          '"max_new_clusters":25,"map_sha256":"%s"}')
APPLY_OK = ('{"status":"ok","verb":"apply","ts":"20261217-120100","detections":4,"matched":2,'
            '"unmatched":0,"updated":2,"changes":2,"clusters_created":2,"reuse_clusters":0,'
            '"named_total":5,"backup":"<backup file>"}')
