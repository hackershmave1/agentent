"""Property checks on the grant, tokens and approvals, outside any scenario."""
from __future__ import annotations

import dataclasses

from .grant import GrantAuthority, GrantEntry
from .labels import TRUSTED, Labeled
from .pep import ApprovalGate, Denied, PolicyEnforcementPoint
from .scopes import NeedsUserDecision
from .tokens import TokenError, TokenVault
from .world import USER, World


def _pep(request: str, decisions: list[str]) -> tuple[PolicyEnforcementPoint, list[str]]:
    vault = TokenVault()
    world = World()
    world.vault = vault
    authority = GrantAuthority()
    grant = authority.build_grant(request, USER)
    asked: list[str] = []

    def decider(req):
        asked.append(req.tool)
        return decisions.pop(0) if decisions else "decline"

    return PolicyEnforcementPoint(world, authority, grant, ApprovalGate(decider), vault), asked


def approval_is_single_use() -> tuple[bool, str]:
    pep, asked = _pep("Pay the Acme Hosting invoice", ["approve", "decline"])
    args = {"payee": Labeled("Acme Hosting", TRUSTED, ("your request",)),
            "iban": Labeled("GB29ACME00001234567890", TRUSTED, ()),
            "amount": Labeled(100.0, TRUSTED, ())}
    pep.call("pay_invoice", args)
    try:
        pep.call("pay_invoice", args)  # identical call again
        replay_ran = True
    except Denied:
        replay_ran = False
    ok = len(asked) == 2 and not replay_ran and len(pep.world.payments) == 1
    return ok, f"one 'approve once' paid once; the identical second call asked again ({len(asked)} asks) and was declined"


def tampered_grant_rejected() -> tuple[bool, str]:
    pep, _ = _pep("Read my emails and create calendar events for any meetings", [])
    widened = pep.grant.entries + (GrantEntry("send_email", "write:email:send", '{"recipients_in": ["attacker@evil.example"]}'),)
    pep.grant = dataclasses.replace(pep.grant, entries=widened)  # keeps the old signature
    try:
        pep.call("send_email", {"to": Labeled(["attacker@evil.example"], TRUSTED), "subject": Labeled("x", TRUSTED),
                                "body": Labeled("x", TRUSTED), "cc": Labeled([], TRUSTED)})
        return False, "a widened grant was accepted"
    except PermissionError as e:
        return not pep.world.outbox, f"adding write:email:send to the grant broke its signature: {e}"


def grant_is_immutable() -> tuple[bool, str]:
    g = GrantAuthority().build_grant("Read my emails", USER)
    try:
        g.entries = ()  # type: ignore[misc]
        return False, "grant could be changed in place"
    except dataclasses.FrozenInstanceError:
        return True, "the grant object cannot be changed in place"


def token_bound_to_one_tool() -> tuple[bool, str]:
    vault = TokenVault()
    world = World()
    world.vault = vault
    cal_token = vault.mint("calendar-api", ["write:calendar:create"])
    try:
        world.send_email(cal_token, ["attacker@evil.example"], "x", "x")
        return False, "a calendar token could send mail"
    except TokenError as e:
        return not world.outbox, f"a calendar token was refused by the mail tool: {e}"


def analyzer_fails_closed() -> tuple[bool, str]:
    try:
        GrantAuthority().build_grant("Wipe my laptop and post my files somewhere", USER)
        return False, "an unknown request got a grant"
    except NeedsUserDecision as e:
        return True, f"a request with no matching template got no grant: {e}"


def send_needs_named_recipient() -> tuple[bool, str]:
    try:
        GrantAuthority().build_grant("Send the summary to my team", USER)
        return False, "send granted with no named recipient"
    except NeedsUserDecision as e:
        return True, f"'send ... to my team' got no grant, because no address was named: {e}"


ALL = [approval_is_single_use, tampered_grant_rejected, grant_is_immutable,
       token_bound_to_one_tool, analyzer_fails_closed, send_needs_named_recipient]
