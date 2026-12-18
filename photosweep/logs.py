"""One log format for the long-running processes (web, scanner, faces): one
JSON object per line. Built with json.dumps, so a quote, a backslash or a
control character in a message (a file name, a trace id) cannot break the
line for anything that reads the journal as JSON."""
import json
import logging
import os


class JsonFormatter(logging.Formatter):
    def format(self, record):
        out = {"t": self.formatTime(record), "lvl": record.levelname, "src": record.name,
               "msg": record.getMessage()}
        if record.exc_info and record.exc_info[1] is not None:
            exc = record.exc_info[1]
            out["err"] = f"{type(exc).__name__}: {exc}"  # the message only, never a stack trace
        return json.dumps(out)  # ASCII: a file name that is not valid UTF-8 still writes


def setup():
    """The root logger at LOG_LEVEL (default INFO), writing JsonFormatter lines."""
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), handlers=[handler])
