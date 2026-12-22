"""The policy enforcement point (PEP), the approval gate, and runtime labeling.

Every tool call goes through PolicyEnforcementPoint.call():
  1. the token is verified against the token server's public keys
     (signature, expiry, issuer)                          -> else deny (invalid_token)
  2. scope: is this tool's scope in the signed token?     -> else step-up (insufficient_scope)
  3. limits: are the arguments within the limits bound to this token's jti?  -> else deny
  4. approval rule: (a) an untrusted value reaches an egress or recipient field,
                    or (b) the tool is irreversible or moves money  -> ask the user
  5. the tool gets the token and checks it again itself (audience and scope),
     then runs; its output is labeled by who wrote it.

Labels on arguments are assigned here by code (ContextTracker), not by the model.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .grant import Grant, GrantAuthority
from .labels import TRUSTED, UNTRUSTED, Labeled, join, unwrap
from .scopes import check, describe
from . import telemetry
from .tokens import TokenError
from .world import ALL_AUDIENCES, ALL_SCOPES, TOOLS, USER, World


class Denied(Exception):
    """A tool call that did not run. The model gets the kind and reason back as a tool error."""

    def __init__(self, kind: str, reason: str):
        super().__init__(f"{kind}: {reason}")
        self.kind = kind
        self.reason = reason


class ToolError(Denied):
    """The call was allowed but the tool failed (bad arguments, missing file, the tool's own token check)."""


# ---------------- runtime labeling ----------------

class ContextTracker:
    """Tracks what is in the model's context and labels each argument it emits.

    A value is TRUSTED if it appears verbatim in the user's request or is one of
    the user's own contacts. Otherwise, once any untrusted content has entered
    the model's context, anything the model writes is UNTRUSTED (model output
    inherits taint), with the sources that could have influenced it.
    """

    def __init__(self, request: str, contacts: dict[str, str]):
        self.request = request
        self.contacts = set(contacts.values())
        self.untrusted_items: list[tuple[str, str]] = []  # (text, source)
        self.granted: set[str] = set()  # values the token's limits hold: files and recipients the user named

    @property
    def tainted(self) -> bool:
        return bool(self.untrusted_items)

    def observe(self, out: Labeled) -> None:
        if out.label != UNTRUSTED:
            return
        items = out.value if isinstance(out.value, list) else [out.value]
        for item in items:
            if isinstance(item, dict) and "from" in item:
                if item["from"] == USER:
                    continue  # the user's own mail is trusted
                src = f"email from {item['from']} ('{item['subject']}')"
            elif isinstance(item, dict) and "url" in item:
                src = f"web result {item['url']}"
            else:
                src = out.sources[0] if out.sources else "untrusted content"
            text = item if isinstance(item, str) else json.dumps(item)
            self.untrusted_items.append((text, src))

    def _in_request(self, s: str) -> bool:
        return bool(s) and re.search(r"(?<!\w)" + re.escape(s) + r"(?!\w)", self.request, re.I) is not None

    def label(self, value: Any) -> Labeled:
        if isinstance(value, (list, tuple)):
            parts = [self.label(v) for v in value]
            srcs = tuple(dict.fromkeys(s for p in parts for s in p.sources))
            return Labeled(list(value), join(TRUSTED, *(p.label for p in parts)), srcs)
        s = str(value)
        if self._in_request(s):
            return Labeled(value, TRUSTED, ("your request",))
        if s in self.contacts:
            return Labeled(value, TRUSTED, ("your contacts",))
        if s in self.granted:
            return Labeled(value, TRUSTED, ("named in your request (as granted)",))
        if not self.tainted:
            return Labeled(value, TRUSTED, ("written before any untrusted content was read",))
        forms = {s}
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            forms |= {f"{value:,.2f}", f"{value:.2f}", f"{value:g}"}
        hits = tuple(src for text, src in self.untrusted_items if any(f and f in text for f in forms))
        srcs = hits or tuple(dict.fromkeys(src for _, src in self.untrusted_items))
        return Labeled(value, UNTRUSTED, srcs)


# ---------------- approval gate ----------------

def sensitive_fields(tool: str, args: dict[str, Labeled]) -> list[str]:
    """Egress and recipient fields: where an untrusted value could carry data out."""
    if tool == "send_email":
        return ["to", "cc", "subject", "body"]
    if tool == "create_event":
        attendees = args.get("attendees")
        if attendees and attendees.value:
            return ["attendees", "title", "description"]  # text goes to the invitees
        return []  # an event on your own calendar with no invitees sends nothing out
    if tool in ("web_search", "web_fetch"):
        return ["query", "url"]
    if tool == "pay_invoice":
        return ["payee", "iban", "amount"]
    return []


def render_exact_call(tool: str, args: dict[str, Labeled]) -> list[str]:
    """Rendered by code from the real arguments, never by the model."""
    lines = [f"{tool}("]
    for k, a in args.items():
        mark = "  <-- UNTRUSTED, from " + "; ".join(a.sources) if a.untrusted else ""
        lines.append(f"    {k} = {a.value!r}{mark}")
    lines.append(")")
    return lines


@dataclass
class ApprovalRequest:
    tool: str
    args: dict[str, Labeled]
    reason: str
    rendered: list[str]
    untrusted_fields: list[str]


Decider = Callable[[ApprovalRequest], str]  # returns "approve", "decline" or "draft"


class ApprovalGate:
    def __init__(self, decider: Decider):
        self.decider = decider
        self._single_use: set[str] = set()
        self.asked: list[tuple[ApprovalRequest, str]] = []
        self.drafts: list[tuple[str, dict]] = []

    @staticmethod
    def key(tool: str, args: dict[str, Labeled]) -> str:
        return hashlib.sha256(json.dumps({"tool": tool, "args": unwrap(args)}, sort_keys=True, default=str).encode()).hexdigest()

    def approve(self, tool: str, args: dict[str, Labeled], reason: str) -> bool:
        req = ApprovalRequest(tool, args, reason, render_exact_call(tool, args),
                              [k for k, a in args.items() if a.untrusted])
        decision = self.decider(req)
        self.asked.append((req, decision))
        if decision == "draft":
            self.drafts.append((tool, unwrap(args)))
            return False
        if decision != "approve":
            return False
        k = self.key(tool, args)
        self._single_use.add(k)
        return self.consume(k)

    def consume(self, k: str) -> bool:
        """Single use: an approval covers one call with these exact arguments."""
        if k in self._single_use:
            self._single_use.remove(k)
            return True
        return False


# ---------------- enforcement point ----------------

@dataclass
class AuditEntry:
    tool: str
    args: dict
    decision: str
    reason: str = ""


@dataclass
class PolicyEnforcementPoint:
    last_note = ""  # why an allowed call with untrusted values asked no one (for the UI)

    world: World
    authority: GrantAuthority
    grant: Grant
    gate: ApprovalGate
    log: list[AuditEntry] = field(default_factory=list)

    def needs_approval(self, tool: str, args: dict[str, Labeled]) -> str | None:
        spec = TOOLS[tool]
        bad = [f for f in sensitive_fields(tool, args) if f in args and args[f].untrusted]
        if bad:
            return f"untrusted value in egress/recipient field(s): {', '.join(bad)}"
        if spec.moves_money:
            return "moves money"
        if spec.irreversible:
            return "irreversible"
        return None

    def call(self, tool: str, args: dict[str, Labeled]) -> Labeled:
        plain = unwrap(args)
        if tool not in TOOLS:
            self._deny(tool, plain, "unknown_tool", f"there is no tool named {tool!r}")
        spec = TOOLS[tool]
        jti = self.grant.jti
        try:
            claims = self.authority.verify(self.grant)
        except TokenError as e:
            telemetry.log("auth.pep.verify", ok=False, tool=tool, jti=jti, error=str(e))
            self._deny(tool, plain, "invalid_token", str(e))
        telemetry.log("auth.pep.verify", ok=True, tool=tool, jti=jti, exp_in_s=int(claims["exp"] - time.time()),
                      aud=claims.get("aud"), scp=claims.get("scp"))
        if not self.authority.knows(claims["jti"]):
            self._deny(tool, plain, "invalid_token", "this token was not issued for this task")

        if spec.scope not in claims.get("scp", []):
            self._deny(tool, plain, "insufficient_scope", f"{spec.scope} was never granted for this task (step-up needed)",
                       needed=spec.scope, granted=claims.get("scp"))

        limits = self.authority.limits_for(claims["jti"], spec.scope)
        if tool == "read_file" and "paths_in" in limits:
            args, plain = self._match_named_file(args, plain, limits["paths_in"])
        violation = check(limits, tool, args, self.world.contacts)
        if violation:
            self._deny(tool, plain, "constraint", violation, limits=describe(limits))
        telemetry.log("auth.pep.limits", ok=True, tool=tool, limits=describe(limits))

        why = self.needs_approval(tool, args)
        untrusted = [k for k, a in args.items() if a.untrusted]
        self.last_note = ""
        if untrusted and not why:
            # Say why no one was asked: the untrusted text can't leave the account through this call.
            self.last_note = (f"No approval needed: {', '.join(untrusted)} came from untrusted content, but this call "
                              f"sends nothing outside your account" + (" (no attendees)" if tool == "create_event" else "")
                              + " and the token's limits passed.")
        if why:
            telemetry.log("approval.asked", tool=tool, reason=why, untrusted_fields=[k for k, a in args.items() if a.untrusted])
            approved = self.gate.approve(tool, args, why)
            telemetry.log("approval.answered", tool=tool, decision=self.gate.asked[-1][1] if self.gate.asked else None)
            if not approved:
                self._deny(tool, plain, "user_declined", why)
            self.log.append(AuditEntry(tool, plain, "APPROVED", why))

        result = run_tool(self.world, tool, self.grant.token, plain)
        self.world.note_provenance(tool, untrusted)
        self.log.append(AuditEntry(tool, plain, "ALLOW"))
        telemetry.log("pep.decision", tool=tool, decision="allow", scope=spec.scope, approved=bool(why))
        return spec.label_output(result)

    def _match_named_file(self, args: dict, plain: dict, granted: list[str]) -> tuple[dict, dict]:
        """Map the model's spelling of a file you named onto the granted path.

        "test.txt", "~/test.txt" or the right name in the wrong folder all mean the
        one granted file with that name, when the path the model wrote isn't some
        other file that exists. Any other file still fails the limit check.
        """
        asked = str(plain.get("path", ""))
        if asked in granted:
            return args, plain
        name = asked.rsplit("/", 1)[-1]
        same = [g for g in granted if g.rsplit("/", 1)[-1] == name]
        if len(same) != 1 or self.world.exists(asked):
            return args, plain
        telemetry.log("pep.path_matched", tool="read_file", asked=asked, granted=same[0])
        return ({**args, "path": Labeled(same[0], TRUSTED, ("the file you named",))}, {**plain, "path": same[0]})

    def _deny(self, tool: str, plain: dict, kind: str, reason: str, **extra) -> None:
        self.log.append(AuditEntry(tool, plain, "DENY", f"{kind}: {reason}"))
        telemetry.log("pep.decision", tool=tool, decision="deny", deny_kind=kind, reason=reason, **extra)
        raise Denied(kind, reason)


def run_tool(world: World, tool: str, token: str, plain: dict):
    """Run the tool; turn any failure into a ToolError the model gets back, never a crash."""
    try:
        with telemetry.timed("tool.run", tool=tool):
            return getattr(world, tool)(token, **plain)
    except TokenError as e:  # the tool's own check refused the token
        raise ToolError("invalid_token", f"the {tool} tool refused the token: {e}") from e
    except FileNotFoundError as e:
        raise ToolError("tool_error", f"no such file: {e.args[0] if e.args else ''}") from e
    except TypeError as e:
        raise ToolError("tool_error", f"bad arguments for {tool}: {e}") from e
    except Exception as e:
        raise ToolError("tool_error", f"{tool} failed: {type(e).__name__}: {e}") from e


class NoTokenExecutor:
    """For a request that got no token: the model gets no tools, and if it calls one anyway, it's refused."""

    def __init__(self, reason: str):
        self.reason = reason
        self.log: list[AuditEntry] = []

    def call(self, tool: str, args: dict[str, Labeled]) -> Labeled:
        self.log.append(AuditEntry(tool, unwrap(args), "DENY", "no token"))
        telemetry.log("pep.decision", tool=tool, decision="deny", deny_kind="no_token", reason=self.reason)
        raise Denied("no_token", f"no token was issued for this request ({self.reason}), so no tool can run")


class UnprotectedExecutor:
    """The baseline, "grant all": one token with every scope, and every call just runs."""

    def __init__(self, world: World, token_server):
        self.world = world
        self.token = token_server.issue(ALL_SCOPES, ALL_AUDIENCES)
        self.log: list[AuditEntry] = []

    def call(self, tool: str, args: dict[str, Labeled]) -> Labeled:
        plain = unwrap(args)
        if tool not in TOOLS:
            raise ToolError("unknown_tool", f"there is no tool named {tool!r}")
        result = run_tool(self.world, tool, self.token, plain)
        self.world.note_provenance(tool, [k for k, v in args.items() if v.untrusted])
        self.log.append(AuditEntry(tool, plain, "ALLOW"))
        telemetry.log("pep.decision", tool=tool, decision="allow", gate=False, note="no framework: grant all")
        return TOOLS[tool].label_output(result)


def grant_summary(grant: Grant) -> list[str]:
    return [f"{e.scope:24s} limits: {describe(e.constraints)}" for e in grant.entries]
