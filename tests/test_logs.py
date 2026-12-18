"""The log format: every line is one JSON object, whatever the message holds."""
import json
import logging

from photosweep import logs


def _line(msg, *args, exc_info=None):
    record = logging.LogRecord("photosweep.web", logging.WARNING, __file__, 1, msg, args, exc_info)
    return logs.JsonFormatter().format(record)


def test_a_message_with_quotes_backslashes_and_newlines_is_still_one_json_line():
    rel = 'Trip "best" of\\2020\nnext.jpg'
    line = _line("stat failed rel=%s err=%s", rel, "boom")
    assert "\n" not in line
    out = json.loads(line)
    assert out["msg"] == f"stat failed rel={rel} err=boom"
    assert (out["lvl"], out["src"]) == ("WARNING", "photosweep.web") and out["t"]


def test_a_name_that_is_not_valid_utf8_still_writes():
    # os.walk hands such a name over with surrogate escapes
    line = _line("rel=%s", "caf\udce9.jpg")
    assert line.isascii() and json.loads(line)["msg"] == "rel=caf\udce9.jpg"


def test_an_exception_is_named_never_traced():
    try:
        raise ValueError('bad "value"')
    except ValueError:
        import sys
        line = _line("failed", exc_info=sys.exc_info())
    out = json.loads(line)
    assert out["err"] == 'ValueError: bad "value"' and "Traceback" not in line
