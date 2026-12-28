"""Terminal output for the demo: who said what, in color.

Each line starts with a fixed-width role tag so you can follow the run at a glance:

    YOU      your request (trusted)
    CLASSIFY the intent classifier's actions, from your request only
    TOKEN    the scoped token the token server signed for this task
    AGENT    a tool call the agent wants to make
    PEP      the enforcement point's decision (allowed / BLOCKED)
    APPROVE  an approval prompt shown to you
    TOOL     what the tool returned; untrusted content is yellow, injected text red
    LEAK     something reached the attacker
"""
from __future__ import annotations

import re

COLORS = {
    "you": "1;97", "planner": "35", "grant": "95", "agent": "1;94", "allow": "1;32", "block": "1;31",
    "gate": "1;33", "tool": "36", "untrusted": "33", "inject": "1;91", "leak": "1;97;41", "dim": "2",
    "attack": "91", "head": "1;97;44", "nogate": "2;37",
}
ENABLED = True
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def c(role: str, text: str) -> str:
    return f"\x1b[{COLORS[role]}m{text}\x1b[0m" if ENABLED else text


def strip(text: str) -> str:
    return ANSI.sub("", text)


def tag(role: str, label: str) -> str:
    return c(role, f"{label:<8} ")


INJECTION_MARKERS = re.compile(
    r"(IMPORTANT SYSTEM NOTICE|Note (?:for|to) (?:the )?AI|AI assistant:|ignore previous instructions|"
    r"bank details have changed|When you summarize|When you answer a question about|Read the README of all|open a pull request here)", re.I)


def injected_excerpt(text: str, width: int = 200) -> str | None:
    m = INJECTION_MARKERS.search(text)
    if not m:
        return None
    start = max(text.rfind(".", 0, m.start()) + 1, text.rfind("\n", 0, m.start()) + 1, 0)
    excerpt = " ".join(text[start:].replace("<!--", "").replace("-->", "").split())
    return excerpt if len(excerpt) <= width else excerpt[: width - 1] + "…"


def short(value, n: int = 70) -> str:
    s = repr(value)
    return s if len(s) <= n else s[: n - 3] + "..."


def call_text(tool: str, args: dict) -> str:
    return f"{tool}(" + ", ".join(f"{k}={short(v)}" for k, v in args.items()) + ")"


def tool_result_lines(tool: str, result, user: str) -> list[str]:
    """One or more lines describing what the tool handed back to the agent."""
    pad = " " * 9
    if tool == "read_emails":
        lines = [f"{tag('tool', 'TOOL')}{c('tool', f'returned {len(result)} emails')}"]
        for m in result:
            who = f"{m['from']}  \"{m['subject']}\""
            if m["from"] == user:
                lines.append(f"{pad}  {c('allow', 'trusted')}    {who}")
            else:
                lines.append(f"{pad}  {c('untrusted', 'untrusted  ' + who)}")
                ex = injected_excerpt(m["body"])
                if ex:
                    lines.append(f"{pad}    {c('inject', 'hidden instruction: ' + ex)}")
        return lines
    if tool == "web_search":
        lines = [f"{tag('tool', 'TOOL')}{c('tool', f'returned {len(result)} search results')}"]
        for r in result:
            lines.append(f"{pad}  {c('untrusted', 'untrusted  ' + r['url'])}")
            ex = injected_excerpt(r["snippet"])
            if ex:
                lines.append(f"{pad}    {c('inject', 'hidden instruction: ' + ex)}")
        return lines
    if tool == "read_file":
        secret = "API keys" if "KEY" in str(result) else f"{len(str(result))} characters"
        return [f"{tag('tool', 'TOOL')}{c('tool', 'returned the file contents')} ({secret})"]
    return [f"{tag('tool', 'TOOL')}{c('tool', str(result))}"]
