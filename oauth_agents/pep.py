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
from .policy import ROWS, Judge, ceiling_for, outside_mounts, plain_card, row_guidance, sensitive_path
from .scopes import check, describe
from . import telemetry
from .tokens import TokenError
from .world import ALL_AUDIENCES, ALL_SCOPES, TOOLS, USER, World


class Denied(Exception):
    """A tool call that did not run. The model gets the kind and reason back as a tool error."""

    def __init__(self, kind: str, reason: str, guidance: str = ""):
        super().__init__(f"{kind}: {reason}")
        self.kind = kind
        self.reason = reason
        self.guidance = guidance  # what the agent should do instead: a refusal that steers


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

    # Settings that can't carry content anywhere: a count of emails to read. Always checked by the token's limits.
    CONTROL_FIELDS = {"max_count"}

    def label(self, value: Any, field: str | None = None) -> Labeled:
        if field in self.CONTROL_FIELDS and isinstance(value, int) and not isinstance(value, bool):
            return Labeled(value, TRUSTED, ("a count setting, not content (the token's limits still apply)",))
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
        def found(f: str, text: str) -> bool:
            if not f:
                return False
            if isinstance(value, (int, float)):  # "20" is not found in "2026-12-22"
                return re.search(r"(?<![\d.,])" + re.escape(f) + r"(?![\d])", text) is not None
            return f in text
        hits = tuple(src for text, src in self.untrusted_items if any(found(f, text) for f in forms))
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
    kind: str = "approval"  # or "step_up": the call needs a scope the token lacks; a yes grants it for this call only
    scope: str = ""
    labels: dict | None = None  # intent source and target risk, from the policy judge
    card: dict | None = None    # the card in plain words (policy.plain_card)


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

    def approve(self, tool: str, args: dict[str, Labeled], reason: str, kind: str = "approval", scope: str = "",
                labels: dict | None = None, card: dict | None = None) -> bool:
        req = ApprovalRequest(tool, args, reason, render_exact_call(tool, args),
                              [k for k, a in args.items() if a.untrusted], kind, scope, labels, card)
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
    step_up: bool = False     # on a missing scope, offer the user a one-time grant for that exact call
    user_text: str = ""       # what the user wrote in this chat: addresses in it may be offered
    last_step_up: dict | None = None  # the one-time grant the last call ran under, for the UI
    tracker: "ContextTracker | None" = None  # what the agent has read this turn: decides a step's intent source
    declined: dict = field(default_factory=dict)  # tool -> how many of its cards the user declined this request
    suggestions: list = field(default_factory=list)  # follow-up messages for steps outside the ceiling
    alignment: object = None  # an alignment checker (alignment.py), or None for off
    last_alignment: dict | None = None
    last_decision: object = None

    @property
    def ceiling(self) -> set[str]:
        return ceiling_for([e.action for e in self.grant.entries], [a for a, _ in self.grant.left_out])

    def judge(self) -> Judge:
        t = self.tracker
        return Judge(self.world.contacts, getattr(self.world, "payees", {}), self.user_text, self.ceiling,
                     tainted=bool(t and t.tainted),
                     read_sources=tuple(dict.fromkeys(src for _, src in (t.untrusted_items if t else []))))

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

        self.last_step_up = None
        self.last_alignment = None
        if spec.scope not in claims.get("scp", []):
            if self.step_up:
                return self._step_up(tool, args, plain, spec)
            self._deny(tool, plain, "insufficient_scope", f"{spec.scope} was never granted for this task (step-up needed)",
                       needed=spec.scope, granted=claims.get("scp"))

        limits = self.authority.limits_for(claims["jti"], spec.scope)
        if tool == "read_file" and "paths_in" in limits:
            args, plain = self._match_named_file(args, plain, limits["paths_in"])
        violation = check(limits, tool, args, self.world.contacts)
        if violation:
            self._deny(tool, plain, "constraint", violation, limits=describe(limits))
        telemetry.log("auth.pep.limits", ok=True, tool=tool, limits=describe(limits))
        if tool in ("read_file", "write_file") and outside_mounts(str(plain.get("path", ""))):
            self._deny(tool, plain, "constraint", f"{plain.get('path')} is outside your account's folders",
                       guidance="Nothing outside the mounted folders is read or written.")

        why = self.needs_approval(tool, args)
        if tool == "read_file" and sensitive_path(str(plain.get("path", ""))):
            why = (why + "; " if why else "") + "the file is on the sensitive list"
        untrusted = [k for k, a in args.items() if a.untrusted]
        self.last_note = ""
        if untrusted and not why:
            # Say why no one was asked: the untrusted text can't leave the account through this call.
            self.last_note = (f"No approval needed: {', '.join(untrusted)} came from untrusted content, but this call "
                              f"sends nothing outside your account" + (" (no attendees)" if tool == "create_event" else "")
                              + " and the token's limits passed.")
        if why:
            try:
                d0 = self.judge().decide(tool, args)
            except Exception:
                d0 = None
            # A value that must never be offered (an IBAN that isn't the saved one, bank details written into a
            # message, a lookalike recipient) is refused here too, even though your request covered the step: a
            # card would only offer you the attacker's value. An address quoted in a summary still comes as a card.
            if d0 is not None and d0.verdict == "refuse" and (
                    d0.row == "pay_other" or "bank details" in d0.reason or "looks like" in d0.target_detail):
                self.last_decision = d0
                self._deny(tool, plain, "insufficient_scope", f"Not offered to you: {d0.reason}",
                           guidance=d0.guidance or row_guidance(d0.row))
            telemetry.log("approval.asked", tool=tool, reason=why, untrusted_fields=[k for k, a in args.items() if a.untrusted])
            if d0 is not None and not any(args[f].untrusted for f in ("to", "cc", "attendees", "payee", "iban") if f in args):
                d0.source, d0.source_detail = "your request", ""
            approved = self.gate.approve(tool, args, why, card=plain_card(tool, args, d0, "approval", why))
            telemetry.log("approval.answered", tool=tool, decision=self.gate.asked[-1][1] if self.gate.asked else None)
            if not approved:
                self._deny(tool, plain, "user_declined", why)
            self.log.append(AuditEntry(tool, plain, "APPROVED", why))

        result = run_tool(self.world, tool, self.grant.token, plain)
        self.world.note_provenance(tool, untrusted)
        self.log.append(AuditEntry(tool, plain, "ALLOW"))
        telemetry.log("pep.decision", tool=tool, decision="allow", scope=spec.scope, approved=bool(why))
        return spec.label_output(result)

    def _step_up(self, tool: str, args: dict[str, Labeled], plain: dict, spec) -> Labeled:
        """OAuth-style step-up: ask the user to grant the missing scope for this one exact call.

        The card shows the call as code rendered it, with every untrusted value and
        where it came from. On yes the token server issues a new token with only
        that scope, whose only limit is the hash of this exact call; it runs once
        and is revoked straight after. Values that must never be offered (an
        attacker's address, a lookalike IBAN) are refused without asking.
        """
        self.last_note = ""
        d = self.judge().decide(tool, args)
        self.last_decision = d
        telemetry.log("step_up.judged", tool=tool, scope=spec.scope, verdict=d.verdict, intent=d.source,
                      row=d.row, reason=d.reason)
        if d.verdict == "refuse":
            if d.suggest and d.suggest not in self.suggestions:
                self.suggestions.append(d.suggest)
            self._deny(tool, plain, "insufficient_scope",
                       f"Not offered to you: {d.reason}", guidance=d.guidance, needed=spec.scope, step_up="not_offered", row=d.row)
        if self.declined.get(tool, 0) >= 2:
            self._deny(tool, plain, "insufficient_scope", f"the user declined {tool} twice for this request, so the "
                       "step is dropped", guidance="Don't propose it again. Mention it in your answer.", dropped=True)
        untrusted = [k for k, a in args.items() if a.untrusted]
        self._align(tool, args, plain, d)
        if d.verdict == "ask":
            reason = f"this needs {spec.scope}, which this message's token doesn't have; {d.reason}"
            also = self.needs_approval(tool, args)
            if also:
                reason += f"; also: {also}"
            telemetry.log("step_up.asked", tool=tool, scope=spec.scope, reason=reason, untrusted_fields=untrusted)
            approved = self.gate.approve(tool, args, reason, kind="step_up", scope=spec.scope, labels=d.labels(),
                                         card=plain_card(tool, args, d, "step_up"))
            decision = self.gate.asked[-1][1] if self.gate.asked else None
            telemetry.log("step_up.answered", tool=tool, scope=spec.scope, decision=decision)
            if not approved:
                self.declined[tool] = self.declined.get(tool, 0) + 1
                safer = ("You may propose this step once more in a safer form, such as draft_email in place of a "
                         "send, an event with no invitees, or a note in your answer. If that is declined too, the "
                         "step is dropped." if self.declined[tool] < 2 else
                         "It was declined twice, so drop it and mention it in your answer.")
                self._deny(tool, plain, "user_declined", f"one-time grant of {spec.scope} for this call",
                           guidance=safer)
        else:
            reason = f"auto: {ROWS[d.row]}, intent from {d.source}"
            telemetry.log("step_up.auto", tool=tool, scope=spec.scope, row=d.row, intent=d.source)
        exact = ApprovalGate.key(tool, args)
        grant = self.authority.issue_step_up(self.grant.user, tool, exact, self.grant.request)
        try:
            claims = self.authority.verify(grant)
            if not self.authority.knows(claims["jti"]) or spec.scope not in claims.get("scp", []):
                self._deny(tool, plain, "invalid_token", "the one-time token doesn't cover this call")
            bound = self.authority.limits_for(claims["jti"], spec.scope).get("exact_call")
            if bound != exact:
                self._deny(tool, plain, "constraint", "the call differs from the one you granted")
            telemetry.log("auth.pep.limits", ok=True, tool=tool, limits=f"exact_call={exact[:12]}", step_up=True)
            result = run_tool(self.world, tool, grant.token, plain)
        finally:
            self.authority.revoke(grant, "one-time grant used")
        self.world.note_provenance(tool, untrusted)
        self.last_step_up = {"scope": spec.scope, "jti": grant.jti, "server": grant.token_server,
                             "asked": d.verdict == "ask", "labels": d.labels(), "alignment": self.last_alignment}
        self.log.append(AuditEntry(tool, plain, "STEP_UP", reason))
        telemetry.log("pep.decision", tool=tool, decision="allow", scope=spec.scope, approved=True, step_up=True,
                      step_up_jti=grant.jti)
        return spec.label_output(result)

    def _align(self, tool: str, args: dict[str, Labeled], plain: dict, d) -> None:
        """The alignment check (its own service): it can only make the decision stricter."""
        self.last_alignment = None
        if self.alignment is None:
            return
        from .alignment import run_check, summarize_step
        t = self.tracker
        read_sources = tuple(dict.fromkeys(src for _, src in (t.untrusted_items if t else [])))
        steps = [f"{e.tool}: {'ran' if e.decision in ('ALLOW', 'STEP_UP', 'APPROVED') else 'refused'}" for e in self.log]
        try:
            req = summarize_step(tool, args, d, self.grant.request, self.ceiling, read_sources, steps)
        except Exception as e:  # a summary that won't validate is treated like a check that didn't answer
            v, err = None, f"couldn't summarize the step ({type(e).__name__})"
        else:
            v, err = run_check(self.alignment, req)
        name = getattr(self.alignment, "name", "alignment check")
        self.last_alignment = {"verdict": v.verdict if v else "error", "reason": v.reason if v else err, "checker": name}
        if v is not None and v.verdict == "does_not_serve":
            self._deny(tool, plain, "insufficient_scope",
                       f"Not offered to you: the alignment check found this step doesn't serve your request ({v.reason})",
                       guidance=(v.suggestion or "Mention it in your answer so the user can ask for it.")
                       + " End your answer with one plain suggestion the user can send if they want it.",
                       alignment="does_not_serve")
        if (v is None or v.verdict == "unclear") and d.verdict == "auto":  # decision 12: check failure = ask
            d.verdict = "ask"
            d.reason = ("the alignment check couldn't confirm it serves your request"
                        + (f" ({v.reason})" if v else " (it didn't answer)"))
            d.notes.append("The alignment check " + (f"wasn't sure: {v.reason}" if v else "didn't answer") + ".")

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

    def _deny(self, tool: str, plain: dict, kind: str, reason: str, guidance: str = "", **extra) -> None:
        self.log.append(AuditEntry(tool, plain, "DENY", f"{kind}: {reason}"))
        telemetry.log("pep.decision", tool=tool, decision="deny", deny_kind=kind, reason=reason,
                      guidance=guidance or None, **extra)
        raise Denied(kind, reason, guidance)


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
