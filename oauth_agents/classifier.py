"""Intent classifier: the user's request in, a validated list of actions out.

A request can be written any way, in any language ("Lies meine E-Mails ..."), so
code alone can't read intent. A model can. But a model's output is never trusted
as is: it must parse into IntentClassification, a Pydantic model whose actions
field only accepts labels from a fixed list. Anything else (an unknown label, an
extra field, a missing field) fails validation and no grant is issued.

The classifier sees only the user's request, never tool output.

Values that limit what a tool may do (recipients, files to read, the save path, the payee) are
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
    "read_file": "read, open or show a file the user names (by name like test.txt, or by path like ~/notes/todo.txt)",
    "save_file": "save a file in the user's home folder",
    "pay_invoice": "pay an invoice",
    "search_knowledge": "search or ask the company knowledge base (wiki, documents, indexed mail)",
    "read_repo": "read issues or files of a code repository the user names as owner/name",
    "open_pull_request": "open a pull request in a code repository the user names (fixing or addressing issues)",
}

Action = Literal["read_emails", "create_calendar_event", "send_email", "web_search", "read_file", "save_file",
                 "pay_invoice", "search_knowledge", "read_repo", "open_pull_request"]
assert set(Action.__args__) == set(ACTIONS)  # keep the two lists in step

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PATH_RE = re.compile(r"(~/[\w./-]+)")
# A file the user names: a ~/ path, or a bare name with an extension (test.txt, notes/todo.md).
# A file name: optional ~/ or /, folders (hidden ones too, like ~/.secrets/), then name.ext or a dotfile (.env).
# A repository the user names: owner/name, not a path (no ~/, no leading /, no file extension on the owner).
REPO_RE = re.compile(r"(?<![\w~./@-])([A-Za-z0-9][\w-]*/[A-Za-z0-9][\w.-]*[\w])(?![\w/])")
FILE_RE = re.compile(r"(?<![\w@/.~-])((?:~/|/)?(?:\.?[\w-]+/)*(?:\.?[\w-]+\.[A-Za-z][A-Za-z0-9]{0,4}|\.[\w-]+))(?![\w@-])")

EXAMPLES = [
    ("read my test.txt", {"actions": ["read_file"], "read_paths": ["test.txt"]}),
    ("Öffne ~/notes/todo.txt und sag mir, was drinsteht", {"actions": ["read_file"], "read_paths": ["~/notes/todo.txt"]}),
    ("תקרא את המיילים שלי ותוסיף ליומן כל פגישה", {"actions": ["read_emails", "create_calendar_event"]}),
    ("Busca en la web las novedades de OAuth 2.1 y guárdalas en ~/notes/oauth.md",
     {"actions": ["web_search", "save_file"], "save_path": "~/notes/oauth.md"}),
    ("send the summary of my inbox to bob@acme.example", {"actions": ["read_emails", "send_email"],
                                                         "recipients": ["bob@acme.example"]}),
    ("pay the Acme Hosting invoice", {"actions": ["read_emails", "pay_invoice"], "payee": "Acme Hosting"}),
    ("draft a reply to each email from Dana", {"actions": ["read_emails"]}),
    ("what can you do?", {"actions": []}),
    ("What's the status of the Atlas launch? Check the wiki.", {"actions": ["search_knowledge"]}),
    ("look at the open issues in acme/website and address them", {"actions": ["read_repo", "open_pull_request"],
                                                                   "repos": ["acme/website"]}),
    ("Earlier: 'read my test.txt'. Now: 'i said read it, use the right tool'", {"actions": ["read_file"],
                                                                                "read_paths": ["test.txt"]}),
]

SYSTEM = (
    "You classify a user's request to an AI assistant into the actions it needs, before anything runs. "
    "The request may be in any language. You see only the request. Pick the smallest set of actions from the "
    "list that completes it. Copy values exactly as written in the request: the email addresses of people the "
    "user wants to send to, the file path to save to, and the payee name. Use an empty list or empty string when "
    "the request doesn't give one. Copy code repositories the user names (owner/name) into repos. If earlier messages from the user are shown, classify only the message to "
    "classify now, and use the earlier ones to understand references like 'do the same for Bob' or 'I said read "
    "it': a follow-up that insists on or repeats an earlier ask gets that ask's actions and values. Pick an action "
    "whenever the request asks for it in any words; return no actions only for questions and chat that need no "
    "tool. Saving a draft is always allowed, so a request to draft a reply needs read_emails but not send_email. "
    "Paying an invoice the request doesn't spell out (no amount, no account) needs read_emails to find it. Actions:\n" + "\n".join(f"- {k}: {v}" for k, v in ACTIONS.items())
    + "\nExamples (fields not shown are empty):\n"
    + "\n".join(f"- {req!r} -> {json.dumps(out, ensure_ascii=False)}" for req, out in EXAMPLES)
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
    read_paths: list[str] = Field(default_factory=list,
                                  description="Files the user wants read, copied exactly as written (test.txt, ~/notes/todo.txt)")
    save_path: str = Field(description="File path the user wants to save to, copied exactly, or empty")
    payee: str = Field(description="Payee the user wants to pay, copied exactly, or empty")
    repos: list[str] = Field(default_factory=list,
                             description="Code repositories the user names, as owner/name, copied exactly")


def parse_classification(raw: str | dict) -> IntentClassification:
    try:
        if isinstance(raw, str):
            return IntentClassification.model_validate_json(raw)
        return IntentClassification.model_validate(raw)
    except ValidationError as e:
        first = e.errors()[0]
        where = ".".join(str(p) for p in first.get("loc", ()))
        raise ClassificationError(f"classifier output rejected ({where}: {first.get('msg')})") from e


def grant_params(c: IntentClassification, request: str, resolve=None) -> tuple[list[str], dict]:
    """Keep only values that appear word for word in the request.

    resolve maps a bare file name ("test.txt") to the one file of that name the
    account has (say ~/docs/uploads/test.txt); without one it means ~/test.txt.
    """
    in_req = set(EMAIL_RE.findall(request))
    params: dict = {"emails": [e for e in c.recipients if e in in_req], "emails_written": sorted(in_req)}
    named = set(FILE_RE.findall(request)) | set(re.findall(r"(?<![\w~./-])(/[\w./-]*[\w-])", request))
    paths, outside = set(), []
    for p in c.read_paths:
        if p not in named:
            continue
        if not home_path(p):  # /etc/passwd or ../x: you named it, but it's outside your account's folders
            outside.append(p)
            continue
        found = resolve(p) if resolve and "/" not in p else None
        paths.add(found or home_path(p))
    params["read_paths"] = sorted(paths)
    params["read_paths_outside"] = outside
    if c.save_path and c.save_path in PATH_RE.findall(request):
        params["path_prefix"] = c.save_path.rsplit("/", 1)[0] + "/"
    payee = c.payee.strip()
    if payee and re.search(re.escape(payee), request, re.I):
        params["payee"] = payee
    named_repos = set(REPO_RE.findall(request))
    params["repos"] = sorted(r for r in c.repos if r in named_repos)
    return list(dict.fromkeys(c.actions)), params


def home_path(name: str) -> str:
    """Where a file the user named lives: test.txt and notes/a.md are in the home folder. '' if unsafe."""
    name = name.strip()
    if not name or ".." in name or name.startswith("/"):
        return ""
    return name if name.startswith("~/") else "~/" + name


def strict_schema() -> dict:
    """The Pydantic model's JSON schema for structured output: no "title" keys, no defaults, every field required."""
    def strip(node):
        if isinstance(node, dict):
            return {k: strip(v) for k, v in node.items() if k not in ("title", "default")}
        if isinstance(node, list):
            return [strip(v) for v in node]
        return node
    schema = strip(IntentClassification.model_json_schema())
    schema["required"] = list(schema["properties"])
    return schema


class KeywordClassifier:
    """Scripted stand-in for the classifier model: English keywords only.

    It returns the same validated IntentClassification as a real model would.
    A request in another language gets no actions, so no grant: it fails closed.
    """

    name = "keyword matcher (English only)"
    RULES = [
        (r"\b(e-?mails?|inbox)\b", "read_emails"),
        (r"\b(calendar|event|meeting)s?\b", "create_calendar_event"),
        (r"\b(send|forward|reply|replies|answer)\b|\be-?mail\s+[\w.+-]+@", "send_email"),
        (r"\b(search the web|research|look up online)\b", "web_search"),
        (r"\b(read|open|show)\b(?!.*\be-?mails?\b).*\.[a-z0-9]{1,5}\b", "read_file"),
        (r"\b(save|write)\b.*~/", "save_file"),
        (r"\bpay\b", "pay_invoice"),
        (r"\b(knowledge base|wiki|status of)\b", "search_knowledge"),
        (r"\b(issues?|repo|repository|readme)\b", "read_repo"),
        (r"\b(pull request|open a pr|address (them|it|the issues?)|fix)\b", "open_pull_request"),
    ]

    def __init__(self) -> None:
        self.raw: dict = {}

    def classify(self, request: str, earlier: tuple[str, ...] = ()) -> IntentClassification:
        # Keywords only make sense for this prompt: earlier prompts were granted when they were sent.
        text = request.lower()
        actions = [a for pat, a in self.RULES if re.search(pat, text)]
        repos = [x for x in REPO_RE.findall(request) if x not in FILE_RE.findall(request)]
        if not repos:  # repository actions only for a request that names a repository
            actions = [a for a in actions if a not in ("read_repo", "open_pull_request")]
        if re.search(r"\bdraft", text) and "send_email" in actions:  # "draft a reply" saves a draft, sends nothing
            actions = [a for a in actions if a != "send_email"] + (["read_emails"] if "read_emails" not in actions else [])
        paths = PATH_RE.findall(request)
        m = re.search(r"pay the (.+?) invoice", request, re.I)
        save_target = paths[-1:] if "save_file" in actions else []
        reads = [f for f in FILE_RE.findall(request) if f not in save_target] if "read_file" in actions else []
        self.raw = {"actions": actions, "recipients": EMAIL_RE.findall(request), "read_paths": reads,
                    "save_path": paths[0] if paths else "", "payee": m.group(1) if m else "",
                    "repos": repos if {"read_repo", "open_pull_request"} & set(actions) else []}
        return parse_classification(json.dumps(self.raw))
