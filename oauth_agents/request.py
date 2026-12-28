"""A protected request, end to end: classify it, get its token, show what it covers, enforce, revoke.

    req = ProtectedRequest(world, token_server, classifier, approve, observer=...)
    executor = req.open(prompt, tracker)   # a PolicyEnforcementPoint, or a NoTokenExecutor when no token was issued
    ... the agent runs against `executor` ...
    req.close("prompt answered")            # revokes the token, once

The chat, the demo script and the self-test all run a request through this module, so
they enforce the same rules. What each shows to a person is up to its observer, which is
told what happened at each stage and decides what to print, emit or wait for.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from . import telemetry
from .grant import Grant, GrantAuthority
from .pep import ApprovalGate, ApprovalRequest, NoTokenExecutor, PolicyEnforcementPoint
from .policy import CEILING_WORDS, ceiling_for, ceiling_line, is_company
from .scopes import NeedsUserDecision
from .world import USER, World

LEFT_OUT_BECAUSE = {"recipients": "your message named no recipient", "payee": "your message named no payee",
                    "folder": "your message named no folder", "file": "your message named no file",
                    "repositories": "your message named no repository"}


class Observer:
    """What a request reports at each stage. Every method is optional; the defaults do nothing."""

    def classifying(self) -> None: ...

    def no_token(self, reason: str, classifier, no_action: bool) -> None: ...

    def classified(self, grant: Grant, classifier) -> None: ...

    def token(self, grant: Grant) -> None: ...

    def ceiling(self, info: dict) -> None: ...

    def revoked(self, grant: Grant, reason: str) -> None: ...


@dataclass
class ProtectedRequest:
    world: World
    token_server: Any
    classifier: Any
    approve: Callable[[ApprovalRequest], str]    # the person's answer to a card: approve, decline or draft
    observer: Observer = field(default_factory=Observer)
    user: str = USER
    earlier: tuple[str, ...] = ()                # what the user wrote earlier in this chat
    alignment: Any = None                        # the alignment checker (alignment.py), or None for off
    step_up: bool = True                         # offer one-time grants for steps outside the token
    confirm_ceiling: bool = False                # ask before starting when it covers paying or outside mail
    grant: Grant | None = None
    authority: GrantAuthority | None = None
    no_token_reason: str = ""

    def open(self, prompt: str, tracker) -> Any:
        """Classify the prompt and get its token. Returns the executor the agent's tool calls go through."""
        self.observer.classifying()
        self.authority = GrantAuthority(self.classifier, self.token_server, resolve_file=self.world.find_file)
        try:
            grant = self.authority.build_grant(prompt, self.user, earlier=self.earlier)
        except NeedsUserDecision as e:
            # No token. The model still answers, as plain conversation: it's sent no tools,
            # and the executor refuses any tool call outright.
            self.no_token_reason = str(e)
            self.observer.no_token(str(e), self.classifier, "no known action" in str(e))
            return NoTokenExecutor(str(e))
        self.grant = grant
        self.observer.classified(grant, self.classifier)
        self.observer.token(grant)
        pep = PolicyEnforcementPoint(self.world, self.authority, grant, ApprovalGate(self.approve),
                                     step_up=self.step_up, alignment=self.alignment,
                                     user_text="\n".join([*self.earlier, prompt]))
        pep.tracker = tracker
        if not self._start_within_ceiling(pep):
            self.close("you didn't confirm what the request covers")
            self.grant = None
            self.no_token_reason = "the user chose not to start this request"
            return NoTokenExecutor("you didn't confirm what this request covers")
        return pep

    def model_note(self) -> tuple[str, set[str]]:
        """What to tell the model this token allows, and the values it granted (trusted from now on)."""
        if self.grant is None or self.authority is None:
            return "", set()
        return self.authority.note_for(self.grant, step_up=True), self.authority.granted_values(self.grant)

    def close(self, reason: str) -> bool:
        """The prompt's intent is done (or abandoned): its token must not work again."""
        if self.grant is None or self.authority is None:
            return False
        try:
            if self.authority.revoke(self.grant, reason):
                self.observer.revoked(self.grant, reason)
                return True
        except Exception as e:  # never let cleanup hide the turn's own result
            telemetry.log("token.revoked", ok=False, jti=self.grant.jti, error=f"{type(e).__name__}: {e}")
        return False

    def _start_within_ceiling(self, pep: PolicyEnforcementPoint) -> bool:
        """Show what the request covers in one line; confirm only for paying or outside mail (decision 4)."""
        ceiling = pep.ceiling
        outside = sorted(a for e in pep.grant.entries for a in e.constraints.get("recipients_in", [])
                         if not is_company(a))
        needs = ("pay_invoice" in ceiling) or bool(outside)
        line = ceiling_line(ceiling)
        left = []
        for action, why in pep.grant.left_out:
            tools = sorted(ceiling_for([], [action]) - {"draft_email", "read_emails"})  # reading mail runs on its own
            what = " and ".join(CEILING_WORDS.get(t, t) for t in tools) or action
            plain = next((v for k, v in LEFT_OUT_BECAUSE.items() if k in why), why)
            left.append(f"{what[0].upper() + what[1:]} wasn't granted up front because {plain}, so each one comes "
                        "to you as a card first.")
        confirm = needs and self.confirm_ceiling
        self.observer.ceiling({"line": line, "tools": sorted(ceiling), "confirm": confirm, "outside": outside,
                               "left_out_note": " ".join(left)})
        telemetry.log("ceiling", tools=sorted(ceiling), confirm=confirm, outside=outside)
        if not confirm:
            return True
        why = ("it can pay invoices" if "pay_invoice" in ceiling else "") + \
              (" and " if "pay_invoice" in ceiling and outside else "") + \
              (f"it can mail {', '.join(outside)} outside your company" if outside else "")
        req = ApprovalRequest("start", {}, f"{line} Start? ({why})", [line], [], kind="ceiling",
                              card={"headline": "Start this request?", "lines": [line, *left] if left else [line]})
        return self.approve(req) == "approve"
