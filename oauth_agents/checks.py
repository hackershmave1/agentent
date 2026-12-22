"""Property checks on the classifier, the token, the limits and approvals, outside any scenario."""
from __future__ import annotations

import base64
import dataclasses
import json

from .classifier import ClassificationError, KeywordClassifier, parse_classification
from .grant import GrantAuthority, GrantEntry
from .labels import TRUSTED, Labeled
from .pep import ApprovalGate, Denied, PolicyEnforcementPoint
from .scopes import NeedsUserDecision
from .tokens import LocalTokenServer, TokenError
from .world import ALL_AUDIENCES, ALL_SCOPES, CALENDAR_API, USER, World

SERVER = None  # set by the runner to the token server in use; a local one otherwise


def _server():
    global SERVER
    if SERVER is None:
        SERVER = LocalTokenServer(ALL_SCOPES, ALL_AUDIENCES)
    return SERVER


def _authority() -> GrantAuthority:
    return GrantAuthority(KeywordClassifier(), _server())


def _pep(request: str, decisions: list[str]) -> tuple[PolicyEnforcementPoint, list[str]]:
    world = World()
    world.verifier = _server()
    authority = _authority()
    grant = authority.build_grant(request, USER)
    asked: list[str] = []

    def decider(req):
        asked.append(req.tool)
        return decisions.pop(0) if decisions else "decline"

    return PolicyEnforcementPoint(world, authority, grant, ApprovalGate(decider)), asked


SEND = {"to": Labeled(["attacker@evil.example"], TRUSTED), "subject": Labeled("x", TRUSTED),
        "body": Labeled("x", TRUSTED), "cc": Labeled([], TRUSTED)}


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


def tampered_token_rejected() -> tuple[bool, str]:
    pep, _ = _pep("Read my emails and create calendar events for any meetings", [])
    head, body, sig = pep.grant.token.split(".")
    claims = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    claims["scp"].append("write:email:send")  # widen the scope, keep the old signature
    forged = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    pep.grant = dataclasses.replace(pep.grant, token=f"{head}.{forged}.{sig}")
    try:
        pep.call("send_email", SEND)
        return False, "a widened token was accepted"
    except Denied as e:
        return e.kind == "invalid_token" and not pep.world.outbox, \
            "adding write:email:send to the token's claims broke the server's signature"


def editing_grant_changes_nothing() -> tuple[bool, str]:
    pep, _ = _pep("Read my emails and create calendar events for any meetings", [])
    widened = pep.grant.entries + (GrantEntry("send_email", "write:email:send", '{"recipients_in": ["attacker@evil.example"]}'),)
    pep.grant = dataclasses.replace(pep.grant, entries=widened)
    try:
        pep.call("send_email", SEND)
        return False, "an edited grant object widened access"
    except Denied as e:
        return e.kind == "insufficient_scope" and not pep.world.outbox, \
            "adding send_email to the grant object did nothing: scopes come only from the signed token"


def token_only_works_for_its_tools() -> tuple[bool, str]:
    server = _server()
    world = World()
    world.verifier = server
    cal_token = server.issue(["write:calendar:create"], [CALENDAR_API])
    try:
        world.send_email(cal_token, ["attacker@evil.example"], "x", "x")
        return False, "a calendar token could send mail"
    except TokenError as e:
        return not world.outbox, f"a calendar-only token was refused by the mail tool ({e})"


def server_refuses_unregistered_scope() -> tuple[bool, str]:
    try:
        _server().issue(["admin:everything"], [CALENDAR_API])
        return False, "the token server issued a scope the app never registered"
    except TokenError as e:
        return True, f"the token server refused a scope outside the app's registered list ({e})"


def classifier_output_is_validated() -> tuple[bool, str]:
    bad = {"actions": ["read_emails", "exfiltrate_secrets"], "recipients": [], "save_path": "", "payee": ""}
    try:
        parse_classification(json.dumps(bad))
        return False, "an action outside the fixed list passed validation"
    except ClassificationError as e:
        return True, f"a classifier answer with an unknown action failed validation, so no token: {e}"


def fails_closed() -> tuple[bool, str]:
    try:
        _authority().build_grant("Wipe my laptop and post my files somewhere", USER)
        return False, "an unknown request got a token"
    except NeedsUserDecision as e:
        return True, f"a request with no known action got no token: {e}"


def send_needs_named_recipient() -> tuple[bool, str]:
    try:
        _authority().build_grant("Send the summary to my team", USER)
        return False, "send granted with no named recipient"
    except NeedsUserDecision as e:
        return True, f"'send ... to my team' got no token, because no address was named: {e}"


def revoked_token_refused() -> tuple[bool, str]:
    """Once its request is done, the token is revoked: the app and the tool itself both refuse it."""
    pep, _ = _pep("Read my emails", [])
    pep.call("read_emails", {})
    pep.authority.revoke(pep.grant, "request done")
    try:
        pep.call("read_emails", {})
        return False, "a revoked token still worked at the enforcement point"
    except Denied as d:
        at_pep = d.kind
    try:
        pep.world.read_emails(pep.grant.token)  # straight to the tool, skipping the app
        return False, "the tool accepted a revoked token"
    except TokenError as e:
        return True, f"after revoking, the enforcement point refused it ({at_pep}) and so did the mail tool itself ({e})"


ALL = [approval_is_single_use, tampered_token_rejected, editing_grant_changes_nothing,
       token_only_works_for_its_tools, server_refuses_unregistered_scope, classifier_output_is_validated,
       fails_closed, send_needs_named_recipient, revoked_token_refused]
