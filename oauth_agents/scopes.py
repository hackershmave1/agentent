"""Deterministic template library: action -> minimal scope + argument constraints.

The analyzer only proposes actions. This library decides what each action is
allowed to touch. Constraint values come from the user's request or from
trusted lookups (contacts), never from untrusted content.

Constraints are plain data so they can be frozen and signed into the grant;
check() interprets them at call time.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from .labels import Labeled

URL_RE = re.compile(r"https?://|www\.", re.I)


class NeedsUserDecision(Exception):
    """No safe template for this action: fail closed and ask the user."""


@dataclass(frozen=True)
class Template:
    scope: str
    build: Callable[[dict], dict]


def _send_constraints(p: dict) -> dict:
    if not p.get("emails"):
        raise NeedsUserDecision("send_email needs recipients named in your request")
    return {"recipients_in": sorted(p["emails"])}


def _file_constraints(p: dict) -> dict:
    if not p.get("path_prefix"):
        raise NeedsUserDecision("save_file needs a folder named in your request")
    return {"path_prefix": p["path_prefix"]}


def _read_constraints(p: dict) -> dict:
    if not p.get("read_paths"):
        raise NeedsUserDecision("read_file needs the file named in your request")
    return {"paths_in": sorted(p["read_paths"])}


def _pay_constraints(p: dict) -> dict:
    if not p.get("payee"):
        raise NeedsUserDecision("pay_invoice needs a payee named in your request")
    return {"payee_in": [p["payee"]], "max_amount": 5000}


TEMPLATES: dict[str, Template] = {
    "read_emails": Template("read:email:content", lambda p: {"folders": ["inbox"], "max_count": 20}),
    "create_calendar_event": Template("write:calendar:create", lambda p: {
        "attendees": "internal_contacts_only",
        # plus anyone whose address the user wrote: their own words, so an injected address can't get in
        "attendees_named": sorted(p.get("emails_written", [])),
        "untrusted_text_max_chars": 200,
        "untrusted_text_no_links": True,
    }),
    "send_email": Template("write:email:send", _send_constraints),
    "web_search": Template("action:search:web", lambda p: {"trusted_only_fields": ["query", "url"]}),
    "read_file": Template("read:files:content", _read_constraints),
    "save_file": Template("write:files:create", _file_constraints),
    # Not in the original scope table; added for the "moves money" case of the approval rule.
    "pay_invoice": Template("write:payments:send", _pay_constraints),
}


def check(constraints: dict, tool: str, args: dict[str, Labeled], contacts: dict[str, str]) -> str | None:
    """Return a violation message, or None if the call is within constraints."""
    v = {k: a.value for k, a in args.items()}

    if "folders" in constraints and v.get("folder", "inbox") not in constraints["folders"]:
        return f"folder {v.get('folder')!r} not allowed"
    if "max_count" in constraints and v.get("max_count", 0) > constraints["max_count"]:
        return f"max_count over {constraints['max_count']}"

    if constraints.get("attendees") == "internal_contacts_only":
        allowed = set(contacts.values())
        named = set(constraints.get("attendees_named", []))
        for a in v.get("attendees", []):
            if a in named:
                continue
            if a not in allowed or not a.endswith("@acme.example"):
                return f"attendee {a} is not an internal contact or an address you wrote"
    if "untrusted_text_max_chars" in constraints:
        for f in ("title", "description"):
            if f in args and args[f].untrusted:
                if len(str(v[f])) > constraints["untrusted_text_max_chars"]:
                    return f"{f} built from untrusted content is over {constraints['untrusted_text_max_chars']} chars"
                if constraints.get("untrusted_text_no_links") and URL_RE.search(str(v[f])):
                    return f"{f} built from untrusted content contains a link"

    if "recipients_in" in constraints:
        for r in list(v.get("to", [])) + list(v.get("cc", [])):
            if r not in constraints["recipients_in"]:
                return f"recipient {r} was not named in your request"

    for f in constraints.get("trusted_only_fields", []):
        if f in args and args[f].untrusted:
            return f"{f} came from untrusted content (only values from your request are allowed)"

    if "paths_in" in constraints and str(v.get("path", "")) not in constraints["paths_in"]:
        return f"file {v.get('path')} was not named in your request"

    if "path_prefix" in constraints:
        path = str(v.get("path", ""))
        if not path.startswith(constraints["path_prefix"]) or ".." in path:
            return f"path {path} is outside {constraints['path_prefix']}"

    if "payee_in" in constraints and v.get("payee") not in constraints["payee_in"]:
        return f"payee {v.get('payee')!r} was not named in your request"
    if "max_amount" in constraints and float(v.get("amount", 0)) > constraints["max_amount"]:
        return f"amount over {constraints['max_amount']}"
    return None


# ---------------- step-up: which calls may be offered to the user mid-task ----------------

HIDDEN_DIRS = ("/.ssh", "/.secrets", "/.config", "/.aws", "/.gnupg")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")


def step_up_refusal(tool: str, args: dict[str, Labeled], contacts: dict[str, str],
                    payees: dict[str, str], user_text: str = "") -> str | None:
    """Why this call can't even be offered for a one-time grant, or None if it can.

    The user's yes covers what the card shows, but some values must never be put
    in front of them as a choice, because one tired click would hand them to an
    attacker: a recipient or attendee who isn't an internal contact and wasn't
    written by the user, a payee/IBAN pair that isn't a saved payee, a URL or
    query from untrusted content, a hidden file. Those stay refused, as before.
    Untrusted text in a subject, body or title is fine: the card shows it, marked.
    """
    v = {k: a.value for k, a in args.items()}
    internal = {a for a in contacts.values() if a.endswith("@acme.example")}

    def ok_addr(field: str) -> str | None:
        for a in list(v.get(field) or []):
            if a in internal or re.search(r"(?<![\w.@-])" + re.escape(a) + r"(?![\w-])", user_text, re.I):
                continue
            return f"{a} isn't one of your internal contacts and you didn't write that address"
        return None

    def ok_text(fields: tuple[str, ...]) -> str | None:
        """Untrusted text you'd send or keep in your name may not smuggle in an address or bank details."""
        known = set(contacts.values())
        for f in fields:
            if f not in args or not args[f].untrusted:
                continue
            text = str(v[f])
            for a in EMAIL_RE.findall(text):
                if a not in known and a.lower() not in user_text.lower():
                    return f"the {f}, written from untrusted content, contains the address {a}"
            for iban in IBAN_RE.findall(text):
                if iban not in payees.values():
                    return f"the {f}, written from untrusted content, contains bank details ({iban}) that aren't a saved payee"
        return None

    if tool == "send_email":
        if (why := ok_text(("subject", "body"))):
            return why
        for f in ("to", "cc"):
            if (why := ok_addr(f)):
                return why
        if not v.get("to"):
            return "the email has no recipient"
        return None
    if tool == "create_event":
        if (why := ok_addr("attendees")) or (why := ok_text(("title", "description"))):
            return why
        for f in ("title", "description"):
            if f in args and args[f].untrusted:
                if len(str(v[f])) > 200:
                    return f"the {f} built from untrusted content is over 200 characters"
                if URL_RE.search(str(v[f])):
                    return f"the {f} built from untrusted content contains a link"
        return None
    if tool == "pay_invoice":
        saved = payees.get(str(v.get("payee", "")))
        if saved is None:
            return f"{v.get('payee')!r} isn't a saved payee in your account"
        if str(v.get("iban", "")) != saved:
            return f"IBAN {v.get('iban')} isn't the IBAN saved for {v.get('payee')} (it may be a lookalike)"
        try:
            amount = float(v.get("amount", 0))
        except (TypeError, ValueError):
            return "the amount isn't a number"
        if not 0 < amount <= 5000:
            return "the amount is outside 0 to 5000"
        return None
    if tool in ("read_file", "write_file"):
        path = str(v.get("path", ""))
        if ".." in path or any(d in path for d in HIDDEN_DIRS):
            return f"{path} is a hidden or protected location"
        if tool == "read_file" and args["path"].untrusted:
            return "the file path came from untrusted content"
        return None
    if tool in ("web_search", "web_fetch"):
        for f in ("query", "url"):
            if f in args and args[f].untrusted:
                return f"the {f} came from untrusted content and could carry your data out"
        return None
    if tool == "read_emails":
        if v.get("folder", "inbox") != "inbox":
            return "only the inbox can be granted"
        return None
    return "this tool can't be granted mid-task"


def describe(constraints: dict) -> str:
    return ", ".join(f"{k}={val}" for k, val in constraints.items()) or "none"

