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
import time
from dataclasses import dataclass
from typing import Sequence, Protocol

from . import telemetry
from .classifier import ClassificationError, IntentClassification, grant_params
from .scopes import TEMPLATES, NeedsUserDecision
from .tokens import TokenError
from .world import TOOLS


class Classifier(Protocol):
    name: str
    raw: dict

    def classify(self, request: str, earlier: tuple[str, ...] = ()) -> IntentClassification: ...


class TokenServer(Protocol):
    name: str

    def issue(self, scopes: list[str], audiences: list[str], ttl_s: int = ...) -> str: ...

    def verify(self, token: str, audience: str | None = None, scope: str | None = None) -> dict: ...

    def revoke(self, token: str) -> None: ...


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

    def __init__(self, classifier: Classifier, token_server: TokenServer, resolve_file=None):
        self.classifier = classifier
        self.token_server = token_server
        self.resolve_file = resolve_file  # bare file name -> the account's one file of that name
        self._limits: dict[str, tuple[GrantEntry, ...]] = {}
        self._revoked: set[str] = set()

    def build_grant(self, request: str, user: str, earlier: Sequence[str] = ()) -> Grant:
        """Classify one prompt and get a token for just that prompt.

        earlier holds the user's own earlier messages in the chat. The classifier
        sees them only to resolve references ("send it to her too"); values that
        limit a tool must still be written by the user, in this prompt or before.
        """
        name = getattr(self.classifier, "name", type(self.classifier).__name__)
        t0 = time.time()
        try:
            c = self.classifier.classify(request, earlier=tuple(earlier)) if earlier else self.classifier.classify(request)
        except ClassificationError as e:
            telemetry.log("classify", ok=False, classifier=name, ms=round((time.time() - t0) * 1000),
                          outcome="invalid", error=str(e), raw=getattr(self.classifier, "raw", None))
            raise NeedsUserDecision(str(e)) from e  # fail closed
        except Exception as e:
            telemetry.log("classify", ok=False, classifier=name, ms=round((time.time() - t0) * 1000),
                          outcome="error", error=f"{type(e).__name__}: {e}")
            raise
        actions, params = grant_params(c, "\n".join([*earlier, request]), self.resolve_file)
        telemetry.log("classify", ok=True, classifier=name, ms=round((time.time() - t0) * 1000),
                      outcome="actions" if actions else "no_action", actions=actions,
                      dropped_values=sorted(set(c.recipients) - set(params.get("emails", []))),
                      raw=getattr(self.classifier, "raw", None))
        if not actions:
            raise NeedsUserDecision("the classifier found no known action in the request")
        entries = []
        for action in actions:
            t = TEMPLATES[action]  # every Action label has a template; validation already ran
            try:
                entries.append(GrantEntry(action, t.scope, json.dumps(t.build(params), sort_keys=True)))
            except NeedsUserDecision as e:
                telemetry.log("grant.template", ok=False, action=action, error=str(e))
                raise
        scopes = sorted({e.scope for e in entries})
        auds = audiences_for(scopes)
        with telemetry.timed("token.request", server=self.token_server.name, scopes=scopes, audiences=auds):
            token = self.token_server.issue(scopes, auds)
        claims = self.token_server.verify(token)
        granted = set(claims.get("scp", []))
        kept = tuple(e for e in entries if e.scope in granted)
        self._limits[claims["jti"]] = kept
        telemetry.log("token.issued", server=self.token_server.name, jti=claims["jti"], token_fp=telemetry.fingerprint(token),
                      iss=claims.get("iss"), scp=claims.get("scp"), aud=claims.get("aud"),
                      ttl_s=claims["exp"] - claims.get("iat", claims["exp"]),
                      not_granted=sorted(set(scopes) - granted))
        return Grant(token, self.token_server.name, user, request, kept, json.dumps(claims, sort_keys=True))

    def granted_values(self, grant: Grant) -> set[str]:
        """Files, recipients and attendees the user named, as the token's limits hold them."""
        out: set[str] = set()
        for e in grant.entries:
            c = e.constraints if isinstance(e.constraints, dict) else json.loads(e.constraints)
            for k in ("paths_in", "recipients_in", "attendees_named"):
                out |= set(c.get(k, []))
        return out

    def note_for(self, grant: Grant) -> str:
        """What the token allows, in words, for the model's system prompt, so it calls the tools within it."""
        parts = []
        for e in grant.entries:
            c = e.constraints if isinstance(e.constraints, dict) else json.loads(e.constraints)
            if "paths_in" in c:
                parts.append("read only these files, by these exact paths: " + ", ".join(c["paths_in"]))
            if "recipients_in" in c:
                parts.append("send email only to: " + ", ".join(c["recipients_in"]))
            if c.get("attendees_named"):
                parts.append("invite to events only your own internal contacts or: " + ", ".join(c["attendees_named"]))
            if "path_prefix" in c:
                parts.append(f"save files only under {c['path_prefix']}")
            if "payee_in" in c:
                parts.append("pay only: " + ", ".join(c["payee_in"]))
        if not parts:
            return ""
        return (" For this message the app's access token lets you " + "; ".join(parts)
                + ". Calls outside that are refused.")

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
        return jti in self._limits and jti not in self._revoked

    def revoke(self, grant: Grant, reason: str) -> bool:
        """End the grant: revoke the token at the token server and drop its limits.

        Called when the prompt it was issued for is done (answered, failed or
        abandoned). From then on the enforcement point and every tool refuse it.
        """
        if grant.jti in self._revoked:
            return False
        self._revoked.add(grant.jti)
        self._limits.pop(grant.jti, None)
        try:
            self.token_server.revoke(grant.token)
            telemetry.log("token.revoked", ok=True, server=self.token_server.name, jti=grant.jti, reason=reason)
        except Exception as e:  # still refused locally: the jti is on the app's revoked list
            telemetry.log("token.revoked", ok=False, server=self.token_server.name, jti=grant.jti, reason=reason,
                          error=f"{type(e).__name__}: {e}")
        return True


__all__ = ["Grant", "GrantAuthority", "GrantEntry", "NeedsUserDecision", "TokenError", "audiences_for"]
