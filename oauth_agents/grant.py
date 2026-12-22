"""The grant: intent classifier in, token from the token server out.

Three parts, each with one job:

1. The classifier reads ONLY the user's request, before any tool runs, in any
   language. Its output must validate as an IntentClassification (Pydantic):
   actions from a fixed list, nothing else. Anything else means no grant.
2. The template library (scopes.py), not the classifier, turns each action into
   a scope and argument limits. Limits only use values copied word for word
   from the request.
3. The token server (Ory Hydra, or the in-process stand-in) issues a short-lived
   JWT with only those scopes, for only those tools. Its signing key never
   leaves the server. The app holds the token; the agent and the model never do.

Argument limits stay on the app side, bound to the token's jti. The enforcement
point looks them up by the jti of a token it has just verified, so editing the
Grant object changes nothing: scopes come from the signed token, limits from
the authority's own table.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol

from .classifier import ClassificationError, IntentClassification, grant_params
from .scopes import TEMPLATES, NeedsUserDecision
from .tokens import TokenError
from .world import TOOLS


class Classifier(Protocol):
    name: str
    raw: dict

    def classify(self, request: str) -> IntentClassification: ...


class TokenServer(Protocol):
    name: str

    def issue(self, scopes: list[str], audiences: list[str], ttl_s: int = ...) -> str: ...

    def verify(self, token: str, audience: str | None = None, scope: str | None = None) -> dict: ...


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
    token: str                       # the JWT the token server signed
    token_server: str
    user: str
    request: str
    entries: tuple[GrantEntry, ...]  # a copy for display; the PEP doesn't read it
    claims_json: str

    @property
    def claims(self) -> dict:
        return json.loads(self.claims_json)

    @property
    def jti(self) -> str:
        return self.claims["jti"]

    @property
    def grant_id(self) -> str:
        return self.jti[:8]

    @property
    def scopes(self) -> set[str]:
        return set(self.claims.get("scp", []))

    @property
    def expires_at(self) -> int:
        return self.claims["exp"]


def audiences_for(scopes: list[str]) -> list[str]:
    """The tools (resource servers) that accept these scopes."""
    return sorted({t.audience for t in TOOLS.values() if t.scope in scopes})


class GrantAuthority:
    """Runs the classifier, asks the token server for a token, keeps the limits."""

    def __init__(self, classifier: Classifier, token_server: TokenServer):
        self.classifier = classifier
        self.token_server = token_server
        self._limits: dict[str, tuple[GrantEntry, ...]] = {}

    def build_grant(self, request: str, user: str) -> Grant:
        try:
            c = self.classifier.classify(request)
        except ClassificationError as e:
            raise NeedsUserDecision(str(e)) from e  # fail closed
        actions, params = grant_params(c, request)
        if not actions:
            raise NeedsUserDecision("the classifier found no known action in the request")
        entries = []
        for action in actions:
            t = TEMPLATES[action]  # every Action label has a template; validation already ran
            entries.append(GrantEntry(action, t.scope, json.dumps(t.build(params), sort_keys=True)))
        scopes = sorted({e.scope for e in entries})
        token = self.token_server.issue(scopes, audiences_for(scopes))
        claims = self.token_server.verify(token)
        granted = set(claims.get("scp", []))
        kept = tuple(e for e in entries if e.scope in granted)
        self._limits[claims["jti"]] = kept
        return Grant(token, self.token_server.name, user, request, kept, json.dumps(claims, sort_keys=True))

    def verify(self, grant: Grant) -> dict:
        """Signature, expiry and issuer, checked against the token server's keys."""
        return self.token_server.verify(grant.token)

    def limits_for(self, jti: str, scope: str) -> dict:
        merged: dict = {}
        for e in self._limits.get(jti, ()):
            if e.scope == scope:
                merged.update(e.constraints)
        return merged

    def knows(self, jti: str) -> bool:
        return jti in self._limits


__all__ = ["Grant", "GrantAuthority", "GrantEntry", "NeedsUserDecision", "TokenError", "audiences_for"]
