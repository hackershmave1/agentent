"""Structured logs for every event of a turn, with secrets scrubbed.

Every part writes events through log(kind, **fields): the classifier, the token
server, the enforcement point, each tool's own token check, the model calls and
the chat session. Events go to one JSON-lines file per day under logs/ (git-ignored),
tagged with the turn they belong to, and are kept in memory per turn so the chat UI
can show a turn's log.

What is never logged: API keys, the OAuth client secret, Hydra's secret, or a
full token. A token is logged as its jti and a short SHA-256 fingerprint. Every
record passes through redact() before it is written, which also catches any of
those values that slip into an error message.

    AGENTENT_LOG_DIR    where the files go (default: logs/ in the repo); "off" disables files
    AGENTENT_LOG_LEVEL  console lines: info (default), debug, or off
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import os
import re
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parent.parent
SECRET_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENROUTER_API_KEY", "AGENTENT_CLIENT_SECRET",
              "HYDRA_SECRETS_SYSTEM")
PATTERNS = [
    (re.compile(r"eyJ[\w-]+\.eyJ[\w-]+\.[\w-]+"), "[jwt]"),             # any JWT
    (re.compile(r"sk-(?:ant|or)-[\w-]{8,}"), "[api-key]"),                # Anthropic / OpenRouter keys
    (re.compile(r"(?i)(bearer|basic)\s+[\w.+/=-]{8,}"), r"\1 [redacted]"),
    (re.compile(r"(?i)(client_secret|api[_-]?key|password|secret)(['\"]?\s*[:=]\s*['\"]?)[^\s'\",}]+"), r"\1\2[redacted]"),
]
MAX_STR = 2000
SLOW_MS = int(os.environ.get("AGENTENT_SLOW_MS", "15000"))  # a model call slower than this is flagged
# The classifier answers one short schema before anything else can start, so it's flagged sooner.
SLOW_CLASSIFIER_MS = int(os.environ.get("AGENTENT_SLOW_CLASSIFIER_MS", "8000"))

_turn: contextvars.ContextVar[str | None] = contextvars.ContextVar("agentent_turn", default=None)
_lock = threading.Lock()
_by_turn: dict[str, list[dict]] = {}
_MAX_TURNS_KEPT = 200


def fingerprint(token: str) -> str:
    """A short, non-reversible handle for a token: enough to match log lines, useless to an attacker."""
    return "sha256:" + hashlib.sha256(token.encode()).hexdigest()[:12]


def _secret_values() -> list[str]:
    return [v for k in SECRET_ENV if (v := os.environ.get(k)) and len(v) >= 6]


def redact(value: Any, max_str: int | None = MAX_STR) -> Any:
    """Scrub secrets out of any value; long strings are cut at max_str (None: never cut)."""
    if isinstance(value, dict):
        return {k: ("[redacted]" if re.search(r"(?i)secret|api_key|password|authorization|^token$", str(k))
                    else redact(v, max_str)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v, max_str) for v in value]
    if isinstance(value, str):
        s = scrub(value)
        return s if max_str is None or len(s) <= max_str else s[:max_str] + f"... [{len(s) - max_str} more chars]"
    return value


def scrub(text: str) -> str:
    """Remove keys, secrets and tokens from a whole text (a report, an export), without cutting it."""
    for secret in _secret_values():
        text = text.replace(secret, "[redacted]")
    for pat, rep in PATTERNS:
        text = pat.sub(rep, text)
    return text


def _log_dir() -> Path | None:
    d = os.environ.get("AGENTENT_LOG_DIR", "")
    if d.lower() == "off":
        return None
    return Path(d) if d else ROOT / "logs"


def _console(rec: dict) -> None:
    level = os.environ.get("AGENTENT_LOG_LEVEL", "info").lower()
    if level == "off":
        return
    important = (rec["kind"].endswith(("error", "denied", "failed", ".fail")) or rec.get("ok") is False
                 or rec.get("slow") is True)
    if level != "debug" and not important and rec["kind"] not in ("turn.start", "turn.end", "token.issued"):
        return
    bits = " ".join(f"{k}={v}" for k, v in rec.items() if k not in ("ts", "kind", "turn", "trace") and not isinstance(v, (dict, list)))
    print(f"[agentent] {rec['kind']} {bits}"[:300], file=sys.stderr, flush=True)


def log(kind: str, **fields: Any) -> dict:
    rec = {"ts": round(time.time(), 3), "turn": _turn.get(), "kind": kind, **fields}
    rec = redact(rec)
    with _lock:
        if rec["turn"]:
            _by_turn.setdefault(rec["turn"], []).append(rec)
            while len(_by_turn) > _MAX_TURNS_KEPT:
                _by_turn.pop(next(iter(_by_turn)))
        d = _log_dir()
        if d is not None:
            try:
                d.mkdir(parents=True, exist_ok=True)
                with open(d / f"agentent-{time.strftime('%Y-%m-%d')}.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, default=str) + "\n")
            except OSError:
                pass  # logging must never break a run
    try:
        _console(rec)
    except Exception:
        pass
    return rec


@contextlib.contextmanager
def turn(turn_id: str | None = None, **fields: Any) -> Iterator[str]:
    """Tag every event in this block (this thread) with one turn id; logs start and end."""
    tid = turn_id or uuid.uuid4().hex[:12]
    tok = _turn.set(tid)
    t0 = time.time()
    log("turn.start", **fields)
    try:
        yield tid
    except BaseException as e:
        log("turn.error", error=f"{type(e).__name__}: {e}")
        raise
    finally:
        log("turn.end", duration_ms=round((time.time() - t0) * 1000))
        _turn.reset(tok)


def events_for(turn_id: str) -> list[dict]:
    with _lock:
        return list(_by_turn.get(turn_id, []))


@contextlib.contextmanager
def timed(kind: str, **fields: Any) -> Iterator[dict]:
    """Log one event when the block ends, with how long it took and whether it raised."""
    extra: dict = {}
    t0 = time.time()
    try:
        yield extra
    except Exception as e:
        log(kind, ok=False, ms=round((time.time() - t0) * 1000), error=f"{type(e).__name__}: {e}", **fields, **extra)
        raise
    log(kind, ok=True, ms=round((time.time() - t0) * 1000), **fields, **extra)
