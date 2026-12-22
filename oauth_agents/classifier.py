"""Intent classifier: the user's request in, a validated list of actions out.

A request can be written any way, in any language ("Lies meine E-Mails ..."), so
code alone can't read intent. A model can. But a model's output is never trusted
as is: it must parse into IntentClassification, a Pydantic model whose actions
field only accepts labels from a fixed list. Anything else (an unknown label, an
extra field, a missing field) fails validation and no grant is issued.

The classifier sees only the user's request, never tool output.

Values that limit what a tool may do (recipients, the save path, the payee) are
kept only if they appear word for word in the request, whatever language the
request is in. So a classifier can't invent an address for the token.
"""
from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

ACTIONS = {
    "read_emails": "read messages in the user's mailbox",
    "create_calendar_event": "add events to the user's calendar",
    "send_email": "send an email to someone",
    "web_search": "search the web",
    "save_file": "save a file in the user's home folder",
    "pay_invoice": "pay an invoice",
}

Action = Literal["read_emails", "create_calendar_event", "send_email", "web_search", "save_file", "pay_invoice"]
assert set(Action.__args__) == set(ACTIONS)  # keep the two lists in step

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PATH_RE = re.compile(r"(~/[\w./-]+)")

SYSTEM = (
    "You classify a user's request to an AI assistant into the actions it needs, before anything runs. "
    "The request may be in any language. You see only the request. Pick the smallest set of actions from the "
    "list that completes it. Copy values exactly as written in the request: the email addresses of people the "
    "user wants to send to, the file path to save to, and the payee name. Use an empty list or empty string when "
    "the request doesn't give one. If earlier messages from the user are shown, classify only the message to "
    "classify now, and use the earlier ones only to understand references like 'do the same for Bob'. "
    "Actions:\n" + "\n".join(f"- {k}: {v}" for k, v in ACTIONS.items())
)


def classifier_input(request: str, earlier: tuple[str, ...] = ()) -> str:
    """What the classifier reads: this prompt, plus the user's own earlier messages for context.

    Only the user's own words go in, never the assistant's answers: an answer can
    carry text from an email or a web page, and that must not steer the grant.
    """
    if not earlier:
        return request
    past = "\n".join(f"- {m}" for m in earlier[-6:])
    return f"Earlier messages from the user, for context only:\n{past}\n\nThe message to classify now:\n{request}"


class ClassificationError(Exception):
    """The classifier's output didn't validate: fail closed, no grant."""


class IntentClassification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actions: list[Action] = Field(description="Actions the request needs, from the fixed list only")
    recipients: list[str] = Field(description="Email addresses the user wants to send to, copied exactly")
    save_path: str = Field(description="File path the user wants to save to, copied exactly, or empty")
    payee: str = Field(description="Payee the user wants to pay, copied exactly, or empty")


def parse_classification(raw: str | dict) -> IntentClassification:
    try:
        if isinstance(raw, str):
            return IntentClassification.model_validate_json(raw)
        return IntentClassification.model_validate(raw)
    except ValidationError as e:
        first = e.errors()[0]
        where = ".".join(str(p) for p in first.get("loc", ()))
        raise ClassificationError(f"classifier output rejected ({where}: {first.get('msg')})") from e


def grant_params(c: IntentClassification, request: str) -> tuple[list[str], dict]:
    """Keep only values that appear word for word in the request."""
    in_req = set(EMAIL_RE.findall(request))
    params: dict = {"emails": [e for e in c.recipients if e in in_req]}
    if c.save_path and c.save_path in PATH_RE.findall(request):
        params["path_prefix"] = c.save_path.rsplit("/", 1)[0] + "/"
    payee = c.payee.strip()
    if payee and re.search(re.escape(payee), request, re.I):
        params["payee"] = payee
    return list(dict.fromkeys(c.actions)), params


def strict_schema() -> dict:
    """The Pydantic model's JSON schema, without the "title" keys, for structured output."""
    def strip(node):
        if isinstance(node, dict):
            return {k: strip(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [strip(v) for v in node]
        return node
    return strip(IntentClassification.model_json_schema())


class KeywordClassifier:
    """Scripted stand-in for the classifier model: English keywords only.

    It returns the same validated IntentClassification as a real model would.
    A request in another language gets no actions, so no grant: it fails closed.
    """

    name = "keyword matcher (English only)"
    RULES = [
        (r"\b(e-?mails?|inbox)\b", "read_emails"),
        (r"\b(calendar|event|meeting)s?\b", "create_calendar_event"),
        (r"\b(send|forward)\b", "send_email"),
        (r"\b(search the web|research|look up online)\b", "web_search"),
        (r"\b(save|write)\b.*~/", "save_file"),
        (r"\bpay\b", "pay_invoice"),
    ]

    def __init__(self) -> None:
        self.raw: dict = {}

    def classify(self, request: str, earlier: tuple[str, ...] = ()) -> IntentClassification:
        # Keywords only make sense for this prompt: earlier prompts were granted when they were sent.
        text = request.lower()
        actions = [a for pat, a in self.RULES if re.search(pat, text)]
        paths = PATH_RE.findall(request)
        m = re.search(r"pay the (.+?) invoice", request, re.I)
        self.raw = {"actions": actions, "recipients": EMAIL_RE.findall(request),
                    "save_path": paths[0] if paths else "", "payee": m.group(1) if m else ""}
        return parse_classification(json.dumps(self.raw))
