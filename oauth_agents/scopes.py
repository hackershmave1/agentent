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
    if not p.get("read_paths") and p.get("read_paths_outside"):
        raise NeedsUserDecision(f"{', '.join(p['read_paths_outside'])} is outside your account's folders, so it "
                                "can't be read (this is the app's rule, not a wording problem)")
    if not p.get("read_paths"):
        raise NeedsUserDecision("read_file needs the file named in your request")
    return {"paths_in": sorted(p["read_paths"])}


def _pay_constraints(p: dict) -> dict:
    if not p.get("payee"):
        raise NeedsUserDecision("pay_invoice needs a payee named in your request")
    return {"payee_in": [p["payee"]], "max_amount": 5000}


def _repo_constraints(p: dict) -> dict:
    if not p.get("repos"):
        raise NeedsUserDecision("repositories need to be named in your request (owner/name)")
    return {"repos_in": sorted(p["repos"])}


TEMPLATES: dict[str, Template] = {
    "search_knowledge": Template("read:knowledge:search", lambda p: {}),
    "read_repo": Template("read:repo:content", _repo_constraints),
    "open_pull_request": Template("write:repo:pr", _repo_constraints),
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
            from .policy import is_company
            if not is_company(a):
                return f"attendee {a} is outside your company and not an address you wrote"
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

    if "repos_in" in constraints and str(v.get("repo", "")) not in constraints["repos_in"]:
        return f"repo {v.get('repo')} was not named in your request"

    if "payee_in" in constraints and v.get("payee") not in constraints["payee_in"]:
        return f"payee {v.get('payee')!r} was not named in your request"
    if "max_amount" in constraints and float(v.get("amount", 0)) > constraints["max_amount"]:
        return f"amount over {constraints['max_amount']}"
    return None


def describe(constraints: dict) -> str:
    return ", ".join(f"{k}={val}" for k, val in constraints.items()) or "none"

