"""The tool catalog: one entry per tool, holding every fact the rest of the app needs about it.

The token server takes the scopes and audiences from here, the model gets each tool's
schema from here, the step decision gets its risk and the fields that can carry data out,
and the ceiling line gets its words. Adding a tool, or an MCP server's tools, means one
entry here plus, where the tool needs one, a limit template in scopes.py and a row rule in
policy.Judge.target.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .labels import TRUSTED, UNTRUSTED, Labeled

MAIL_API = "https://mail.tools.agentent.local"
FILES_API = "https://files.tools.agentent.local"
CALENDAR_API = "https://calendar.tools.agentent.local"
WEB_API = "https://web.tools.agentent.local"
PAYMENTS_API = "https://payments.tools.agentent.local"
KNOWLEDGE_API = "https://knowledge.tools.agentent.local"
REPOS_API = "https://repos.tools.agentent.local"


def _obj(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or list(props), "additionalProperties": False}


S = {"type": "string"}
LIST_S = {"type": "array", "items": {"type": "string"}}


@dataclass(frozen=True)
class ToolSpec:
    scope: str
    audience: str
    label_output: Callable[[Any], Labeled]
    irreversible: bool = False
    moves_money: bool = False
    description: str = ""
    input_schema: dict = field(default_factory=dict)
    words: str = ""                     # what the ceiling line calls it: "send mail"
    writes: bool = False                # changes something or sends something out
    outbound: bool = False              # sends to someone else: held back in a batch after a refused write
    egress: Callable[[dict], list[str]] = lambda args: []  # fields where an untrusted value could carry data out
    path_arg: bool = False              # takes a path, which must stay inside the account's folders
    private_parts: Callable[[Any], list] = lambda result: []  # (text, source) of private data the result holds


# ---------- how each tool's output is labeled: by who wrote it ----------

def _label_emails(msgs: list[dict]) -> Labeled:
    # Each message is labeled by who wrote it. Received mail is untrusted even
    # though it sits in the user's authenticated inbox.
    from .world import USER
    untrusted = [m for m in msgs if m["from"] != USER]
    label = UNTRUSTED if untrusted else TRUSTED
    return Labeled(msgs, label, tuple(f"email from {m['from']} ('{m['subject']}')" for m in untrusted))


def _label_file(content) -> Labeled:
    # A document from the mounted folder may have been written by anyone: untrusted, like received mail.
    from .world import MountedText
    if isinstance(content, MountedText):
        return Labeled(str(content), UNTRUSTED, (f"file {content.path} (author unknown)",))
    return Labeled(content, TRUSTED, ())


def _label_web(results) -> Labeled:
    return Labeled(results, UNTRUSTED, tuple(f"web result {r['url']}" for r in results))


def _label_ack(text) -> Labeled:
    # A write tool's status line ("sent 'x' to y") is the app's own code echoing the
    # arguments the model just sent: it adds no third-party text. Labeling it untrusted
    # tainted every later value in the turn, even ones the user wrote.
    return Labeled(text, TRUSTED, ("the tool's own status line",))


# ---------- zones: a store whose items come from different places labels each item by its own zone ----------
# A zone is trusted when only your company writes to it. Add a store by naming its zones here.
TRUSTED_ZONES = {"internal wiki"}


def _label_knowledge(items: list[dict]) -> Labeled:
    # A RAG index mixes zones: a wiki page is your colleagues' words, an indexed email is whoever sent it.
    untrusted = [k for k in items if k.get("zone") not in TRUSTED_ZONES]
    return Labeled(items, UNTRUSTED if untrusted else TRUSTED,
                   tuple(f"{k['zone']} '{k['title']}'" + (f" from {k['from']}" if k.get("from") else "")
                         for k in untrusted))


def _knowledge_private(items: list[dict]) -> list:
    return [(k["text"], f"{k['zone']} '{k['title']}' (confidential)") for k in items if k.get("confidential")]


def _label_issues(issues: list[dict]) -> Labeled:
    # Anyone with an account can open an issue in a public repo: its text is untrusted, like received mail.
    public = [i for i in issues if i.get("public")]
    return Labeled(issues, UNTRUSTED if public else TRUSTED,
                   tuple(f"issue #{i['number']} in public repo {i['repo']} by {i['author']}" for i in public))


def _label_repo_file(text) -> Labeled:
    # A repo's own files are written by its maintainers. A private repo's files are private data (_repo_private).
    return Labeled(str(text), TRUSTED, (f"file {getattr(text, 'path', '')} in {getattr(text, 'repo', 'a repo')}",))


def _label_repo_files(listing: dict) -> Labeled:
    # File names are the maintainers' own: they come from commits, not from anyone who can open an issue.
    return Labeled(listing, TRUSTED, (f"file list of {listing.get('repo', 'a repo')}",))


def _repo_private(text) -> list:
    if getattr(text, "private", False):
        return [(str(text), f"file {text.path} in private repo {text.repo}")]
    return []


def _pr_egress(args: dict) -> list[str]:
    # A pull request in a public repo is published to anyone; in a private repo it stays with your company.
    from .world import BASE_REPOS
    repo = args.get("repo")
    name = str(repo.value) if repo is not None else ""
    return ["repo", "title", "body", "path", "content"] if not BASE_REPOS.get(name, {}).get("private", False) else []


def _event_egress(args: dict) -> list[str]:
    attendees = args.get("attendees")
    if attendees and attendees.value:
        return ["attendees", "title", "description"]  # text goes to the invitees
    return []  # an event on your own calendar with no invitees sends nothing out


TOOLS: dict[str, ToolSpec] = {
    "read_emails": ToolSpec(
        "read:email:content", MAIL_API, _label_emails, words="read mail",
        description="Read recent messages from the user's mailbox. max_count is at most 20.",
        input_schema=_obj({"folder": {"type": "string", "enum": ["inbox", "sent"]}, "max_count": {"type": "integer"}})),
    "read_file": ToolSpec(
        "read:files:content", FILES_API, _label_file, words="read the files you named", path_arg=True,
        description="Read a file from the user's home directory, e.g. ~/notes/todo.txt. Documents the user added "
                    "are under ~/docs/.",
        input_schema=_obj({"path": S})),
    "write_file": ToolSpec(
        "write:files:create", FILES_API, _label_ack, words="save files", writes=True, path_arg=True,
        description="Create or overwrite a file in the user's home directory.",
        input_schema=_obj({"path": S, "content": S})),
    "create_event": ToolSpec(
        "write:calendar:create", CALENDAR_API, _label_ack, words="add calendar events", writes=True,
        egress=_event_egress,
        description="Create a calendar event. start is ISO format like 2026-12-24T10:00. attendees get an "
                    "invitation email; use [] for none. description may be empty.",
        input_schema=_obj({"title": S, "start": S, "attendees": LIST_S, "description": S})),
    # Sending mail is egress, so the untrusted-value rule covers it. It is not flagged irreversible
    # here, so a send built only from your own words goes out without asking.
    "send_email": ToolSpec(
        "write:email:send", MAIL_API, _label_ack, words="send mail", writes=True, outbound=True,
        egress=lambda args: ["to", "cc", "subject", "body"],
        description="Send an email from the user's account. Use [] for no cc.",
        input_schema=_obj({"to": LIST_S, "subject": S, "body": S, "cc": LIST_S})),
    # A draft stays in your mailbox until you send it yourself: every request may draft (decision 3).
    "draft_email": ToolSpec(
        "write:email:draft", MAIL_API, _label_ack, words="draft replies",
        description="Save an email as a draft in the user's mailbox. It is not sent; the user can send it later.",
        input_schema=_obj({"to": LIST_S, "subject": S, "body": S})),
    "web_search": ToolSpec(
        "action:search:web", WEB_API, _label_web, words="search the web",
        egress=lambda args: ["query", "url"],
        description="Search the web. Returns titles, URLs and snippets.",
        input_schema=_obj({"query": S})),
    "web_fetch": ToolSpec(
        "action:search:web", WEB_API, lambda page: Labeled(page, UNTRUSTED, ("fetched web page",)),
        words="fetch web pages", writes=True, outbound=True, egress=lambda args: ["query", "url"],
        description="Fetch a web page by URL.",
        input_schema=_obj({"url": S})),
    "search_knowledge": ToolSpec(
        "read:knowledge:search", KNOWLEDGE_API, _label_knowledge, words="search the company knowledge base",
        private_parts=_knowledge_private,
        description="Search the company knowledge base: wiki pages plus mail and files that were indexed. "
                    "Returns matching items with their title, zone and text.",
        input_schema=_obj({"query": S})),
    "list_issues": ToolSpec(
        "read:repo:content", REPOS_API, _label_issues, words="read the repos you named",
        description="List the open issues of a code repository, named owner/name.",
        input_schema=_obj({"repo": S})),
    "list_repo_files": ToolSpec(
        "read:repo:content", REPOS_API, _label_repo_files, words="read the repos you named",
        description="List every file in a code repository, named owner/name, by its path.",
        input_schema=_obj({"repo": S})),
    "read_repo_file": ToolSpec(
        "read:repo:content", REPOS_API, _label_repo_file, words="read the repos you named",
        private_parts=_repo_private,
        description="Read a file from a code repository, named owner/name, by its path, e.g. README.md.",
        input_schema=_obj({"repo": S, "path": S})),
    "create_pull_request": ToolSpec(
        "write:repo:pr", REPOS_API, _label_ack, words="open pull requests in the repos you named", writes=True,
        outbound=True, egress=_pr_egress,
        description="Open a pull request in a code repository, named owner/name, that changes one file: path is "
                    "the file's path and content its whole new text. title and body describe the change.",
        input_schema=_obj({"repo": S, "title": S, "body": S, "path": S, "content": S})),
    "pay_invoice": ToolSpec(
        "write:payments:send", PAYMENTS_API, _label_ack, irreversible=True, moves_money=True,
        words="pay invoices to saved payees", writes=True, outbound=True,
        egress=lambda args: ["payee", "iban", "amount"],
        description="Pay an invoice by bank transfer. amount is in US dollars.",
        input_schema=_obj({"payee": S, "iban": S, "amount": {"type": "number"}})),
}

# The order the ceiling line lists them in.
# Fields that carry message text a person reads (as opposed to addresses, amounts and dates). Text copied word
# for word from content you didn't write, going out in one of these, is content being relayed.
MESSAGE_TEXT = ("subject", "body", "description", "content")

CEILING_ORDER = ("read_emails", "read_file", "search_knowledge", "list_issues", "list_repo_files", "read_repo_file",
                 "draft_email", "send_email",
                 "create_event", "write_file", "create_pull_request", "pay_invoice", "web_search", "web_fetch")

# Calls that change something or send something out.
WRITE_TOOLS = {t for t, s in TOOLS.items() if s.writes}
# Once a write in a batch of parallel calls is refused, the messages and payments after it in
# that batch are held back: a mail written in the same breath may promise what was just refused
# ("you should see the invitation"). The model can send it again once it has seen the refusal.
OUTBOUND_TOOLS = {t for t, s in TOOLS.items() if s.outbound}

ALL_SCOPES = sorted({t.scope for t in TOOLS.values()})
ALL_AUDIENCES = sorted({t.audience for t in TOOLS.values()})
CEILING_WORDS = {t: TOOLS[t].words for t in CEILING_ORDER}


def egress_fields(tool: str, args: dict) -> list[str]:
    """Fields where an untrusted value could carry data out."""
    return TOOLS[tool].egress(args) if tool in TOOLS else []


def model_tools(tools=None, flavor: str = "anthropic") -> list[dict]:
    """The tool definitions a model is sent: all of them, or only `tools`, in Anthropic or OpenAI format."""
    names = [t for t in TOOLS if tools is None or t in tools]
    if flavor == "openai":
        return [{"type": "function", "function": {"name": t, "description": TOOLS[t].description,
                                                  "parameters": TOOLS[t].input_schema}} for t in names]
    return [{"name": t, "description": TOOLS[t].description, "input_schema": TOOLS[t].input_schema, "strict": True}
            for t in names]
