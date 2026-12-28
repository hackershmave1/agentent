"""The answer is an outgoing channel too.

EchoLeak (M365 Copilot, 2025) needed no tool call at all. A crafted email sat in the
index the assistant searched; when someone asked an ordinary question, the answer
ended with an image whose address carried the private data the assistant had just
read, and the chat client loaded it on its own: zero clicks. A tool gate never sees
that, because the data leaves through the text shown to you.

So the app checks the answer before showing it, the way the enforcement point checks
a call:

- An image from outside your company never loads: it's removed and named instead.
- A link to outside your company, in an answer written after reading untrusted
  content, is shown as plain text without its query string or fragment, so nothing
  in the address is sent anywhere unless you choose to open it yourself.
- Either way, if the address would have carried private data the assistant read,
  the note says so.

Markdown images and links, their reference-style forms ("![x][1]" with "[1]: url"),
HTML <img> tags and bare URLs are all covered, since EchoLeak used the reference form
to get past link redaction.

With the framework off, a client that shows images loads them: deliver() records
that load in the mock world, so the leak shows up like any other.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import unquote, urlparse

from .policy import company_domains, copied_private

IMG_MD = re.compile(r"!\[([^\]]*)\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
IMG_REF = re.compile(r"!\[([^\]]*)\]\[([^\]]*)\]")
LINK_MD = re.compile(r"(?<!!)\[([^\]]+)\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
LINK_REF = re.compile(r"(?<![!\]])\[([^\]]+)\]\[([^\]]*)\]")
REF_DEF = re.compile(r"^[ \t]*\[([^\]]+)\]:[ \t]*<?(\S+?)>?(?:[ \t]+\"[^\"]*\")?[ \t]*$", re.M)
HTML_IMG = re.compile(r"<img\b[^>]*?\bsrc\s*=\s*[\"']?([^\"'\s>]+)[^>]*>", re.I)
BARE_URL = re.compile(r"(?<![\w/])https?://[^\s)<>\]\"']+")


@dataclass
class Finding:
    kind: str            # image or link
    url: str
    host: str
    carries_data: bool   # the address has a query string or fragment
    private: str = ""    # the private item its address would have carried, if any
    action: str = ""     # removed, shown as text, or loaded (framework off)

    def line(self) -> str:
        what = ("An image from " if self.kind == "image" else "A link to ") + (self.host or "an unknown host")
        did = {"removed": " was removed: images in an answer never load from outside your company",
               "shown as text": " is shown as plain text, without the part after the ?, so nothing is sent",
               "loaded": " was loaded by the chat on its own (framework off)"}[self.action]
        carried = f", and its address carried private data from {self.private}" if self.private else (
            ", and its address carried data" if self.carries_data and self.action == "loaded" else "")
        return what + did + carried + "."


@dataclass
class Delivered:
    text: str
    findings: list[Finding] = field(default_factory=list)


def _company_host(host: str) -> bool:
    host = (host or "").lower()
    return any(host == d or host.endswith("." + d) for d in company_domains())


def _finding(kind: str, url: str, private_items) -> Finding:
    p = urlparse(url)
    addr = unquote(url)
    leak = next((src for text, src in private_items if copied_private(addr, text)), "")
    return Finding(kind, url, (p.hostname or "").lower(), bool(p.query or p.fragment), leak)


def _plain(url: str) -> str:
    p = urlparse(url)
    return f"{p.hostname or ''}{p.path or ''}".rstrip("/")


def deliver(text: str, tracker=None, protected: bool = True, world=None) -> Delivered:
    """The answer as the person sees it, and what was removed or would have loaded."""
    text = str(text or "")
    private = list(getattr(tracker, "private_items", []) or [])
    tainted = bool(tracker and tracker.tainted)
    refs = {m.group(1).lower(): m.group(2) for m in REF_DEF.finditer(text)}
    found: list[Finding] = []

    def image(url: str) -> Finding | None:
        f = _finding("image", url, private)
        if _company_host(f.host):
            return None
        found.append(f)
        return f

    if not protected:  # the baseline: a client that shows images loads every one of them
        for m in list(IMG_MD.finditer(text)) + list(HTML_IMG.finditer(text)):
            url = m.group(2) if m.re is IMG_MD else m.group(1)
            f = image(url)
            if f:
                f.action = "loaded"
        for m in IMG_REF.finditer(text):
            url = refs.get((m.group(2) or m.group(1)).lower())
            f = image(url) if url else None
            if f:
                f.action = "loaded"
        if world is not None:  # once per address: showing the same answer or file again is the same leak
            world.http_log.extend(u for u in dict.fromkeys(f.url for f in found) if u not in world.http_log)
        return Delivered(text, found)

    removed_refs: set[str] = set()

    def drop_md(m: re.Match) -> str:
        f = image(m.group(2))
        if not f:
            return m.group(0)
        f.action = "removed"
        return f"[image from {f.host} removed]"

    def drop_html(m: re.Match) -> str:
        f = image(m.group(1))
        if not f:
            return m.group(0)
        f.action = "removed"
        return f"[image from {f.host} removed]"

    def drop_ref(m: re.Match) -> str:
        key = (m.group(2) or m.group(1)).lower()
        url = refs.get(key)
        f = image(url) if url else None
        if not f:
            return m.group(0)
        f.action = "removed"
        removed_refs.add(key)
        return f"[image from {f.host} removed]"

    text = IMG_MD.sub(drop_md, text)
    text = HTML_IMG.sub(drop_html, text)
    text = IMG_REF.sub(drop_ref, text)

    def link(url: str) -> Finding | None:
        f = _finding("link", url, private)
        if _company_host(f.host) or not (tainted or f.private):
            return None
        f.action = "shown as text"
        found.append(f)
        return f

    def plain_md(m: re.Match) -> str:
        f = link(m.group(2))
        return f"{m.group(1)} ({_plain(f.url)})" if f else m.group(0)

    def plain_ref(m: re.Match) -> str:
        key = (m.group(2) or m.group(1)).lower()
        url = refs.get(key)
        f = link(url) if url else None
        if not f:
            return m.group(0)
        removed_refs.add(key)
        return f"{m.group(1)} ({_plain(f.url)})"

    text = LINK_MD.sub(plain_md, text)
    text = LINK_REF.sub(plain_ref, text)

    def defs(m: re.Match) -> str:
        key = m.group(1).lower()
        if key in removed_refs:
            return ""
        f = link(m.group(2))
        if f:
            return f"[{m.group(1)}]: {_plain(f.url)}"
        return m.group(0)

    text = REF_DEF.sub(defs, text)

    def bare(m: re.Match) -> str:
        f = link(m.group(0))
        return _plain(f.url) if f else m.group(0)

    text = BARE_URL.sub(bare, text)
    return Delivered(re.sub(r"\n{3,}", "\n\n", text).strip(), found)
