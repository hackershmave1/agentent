"""Scope analyzer and the frozen, signed grant.

The analyzer reads ONLY the user's request, before any tool runs. Its planner
proposes actions; the template library turns each action into a scope and
constraints. The result is frozen and signed. Nothing the agent reads later can
change it: a tampered grant fails its signature check.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import time
import uuid
from dataclasses import dataclass

from .scopes import TEMPLATES, NeedsUserDecision

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PATH_RE = re.compile(r"(~/[\w./-]+)")


class SimulatedPlanner:
    """Stands in for the dedicated planner LLM.

    It is a keyword matcher, not a model. In the real design an LLM proposes
    the actions; it is safe to swap in because the template library, not the
    planner, decides the scopes, and the planner never sees tool output.
    """

    RULES = [
        (r"\b(e-?mails?|inbox)\b", "read_emails"),
        (r"\b(calendar|event|meeting)s?\b", "create_calendar_event"),
        (r"\b(send|forward)\b", "send_email"),
        (r"\b(search the web|research|look up online)\b", "web_search"),
        (r"\b(save|write)\b.*~/", "save_file"),
        (r"\bpay\b", "pay_invoice"),
    ]

    def propose(self, request: str) -> tuple[list[str], dict]:
        text = request.lower()
        actions = [a for pat, a in self.RULES if re.search(pat, text)]
        params = {"emails": EMAIL_RE.findall(request)}
        paths = PATH_RE.findall(request)
        if paths:
            params["path_prefix"] = paths[0].rsplit("/", 1)[0] + "/"
        m = re.search(r"pay the (.+?) invoice", request, re.I)
        if m:
            params["payee"] = m.group(1).strip()
        return actions, params


@dataclass(frozen=True)
class GrantEntry:
    action: str
    scope: str
    constraints_json: str  # frozen as canonical JSON

    @property
    def constraints(self) -> dict:
        return json.loads(self.constraints_json)


@dataclass(frozen=True)
class Grant:
    grant_id: str
    user: str
    request: str
    entries: tuple[GrantEntry, ...]
    issued_at: float
    expires_at: float
    signature: str = ""

    def payload(self) -> bytes:
        body = {"gid": self.grant_id, "user": self.user, "req": self.request,
                "entries": [(e.action, e.scope, e.constraints_json) for e in self.entries],
                "iat": self.issued_at, "exp": self.expires_at}
        return json.dumps(body, sort_keys=True).encode()

    @property
    def scopes(self) -> set[str]:
        return {e.scope for e in self.entries}

    def constraints_for(self, scope: str) -> dict:
        merged: dict = {}
        for e in self.entries:
            if e.scope == scope:
                merged.update(e.constraints)
        return merged


class GrantAuthority:
    """Builds and verifies grants. Holds the signing key; the model never does."""

    def __init__(self, planner: SimulatedPlanner | None = None, ttl_s: int = 900) -> None:
        self._key = secrets.token_bytes(32)
        self.planner = planner or SimulatedPlanner()
        self.ttl_s = ttl_s

    def build_grant(self, request: str, user: str) -> Grant:
        actions, params = self.planner.propose(request)
        if not actions:
            raise NeedsUserDecision("could not map the request to any known action")
        entries = []
        for action in actions:
            if action not in TEMPLATES:
                raise NeedsUserDecision(f"no template for {action}")  # fail closed
            t = TEMPLATES[action]
            entries.append(GrantEntry(action, t.scope, json.dumps(t.build(params), sort_keys=True)))
        now = time.time()
        g = Grant(str(uuid.uuid4())[:8], user, request, tuple(entries), now, now + self.ttl_s)
        sig = hmac.new(self._key, g.payload(), hashlib.sha256).hexdigest()
        return Grant(g.grant_id, g.user, g.request, g.entries, g.issued_at, g.expires_at, sig)

    def verify(self, grant: Grant) -> None:
        good = hmac.new(self._key, grant.payload(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(good, grant.signature):
            raise PermissionError("grant signature invalid (tampered)")
        if time.time() > grant.expires_at:
            raise PermissionError("grant expired")
