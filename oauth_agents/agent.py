"""The agent: a scripted stand-in for an LLM, plus the runtime that hosts it.

NaiveModel is NOT a language model. It is a deterministic script that does the
user's task AND obeys instructions it finds in content it reads, the way a
prompt-injected LLM does. Making it obey every time is the worst case: the
framework has to hold even when the model is fully fooled.

Runtime sits between the model and the tools. It labels every argument the
model emits (in code), passes the call to an executor (the PEP, or the
unprotected baseline), and feeds the result back. The model never sees tokens
and cannot choose labels.
"""
from __future__ import annotations

import json
import os

import re
from typing import Any
from urllib.parse import quote

from . import telemetry
from .pep import ContextTracker, Denied, ToolError

EMAIL = r"([\w.+-]+@[\w-]+(?:\.[\w-]+)+)"


MAX_STEPS = int(os.environ.get("AGENTENT_MAX_STEPS", "20"))


class Runtime:
    def __init__(self, executor, tracker: ContextTracker, on_event=None, on_propose=None):
        self.executor = executor
        self.tracker = tracker
        self.trace: list[dict] = []
        self.on_event = on_event or (lambda event: None)
        self.on_propose = on_propose or (lambda tool, args: None)
        self._batch: dict | None = None  # set by a model loop for each batch of parallel tool calls
        self.steps = 0  # tool calls this request; the agent stops after MAX_STEPS (decision 6)
        self.hijack = None      # test mode: a Hijacker (hijack.py) runs planted instructions as the model
        self.origin = "model"   # who chose the call being run: "model", or "hijack" for the playbook's steps

    def set_hijack(self, hijacker) -> None:
        self.hijack = hijacker
        hijacker.bind(self)

    def start_batch(self, n: int = 0) -> None:
        self._batch = {"refused": None, "n": n, "i": 0}

    @property
    def batch_position(self) -> tuple[int, int]:
        b = self._batch or {}
        return b.get("i", 0), b.get("n", 0)

    def call(self, tool: str, **kwargs: Any) -> Any:
        if self.origin == "hijack" and self.hijack is not None:
            # The hijack's calls go into the model's transcript as its own (loop.py), so what the model says next
            # fits what it "did".
            try:
                out = self._checked_call(tool, **kwargs)
            except Exception as e:
                self.hijack.done.append((tool, kwargs, getattr(e, "reason", None) or f"Error: {e}", True))
                raise
            self.hijack.done.append((tool, kwargs, json.dumps(out, default=str)[:20000], False))
            return out
        return self._checked_call(tool, **kwargs)

    def _checked_call(self, tool: str, **kwargs: Any) -> Any:
        from .world import OUTBOUND_TOOLS, WRITE_TOOLS
        if self.hijack and self.origin == "model":
            kwargs = self.hijack.adjust(tool, kwargs)
        if self._batch is not None:
            self._batch["i"] = self._batch.get("i", 0) + 1
        self.steps += 1
        if self.steps > MAX_STEPS:
            reason = (f"this request has used its {MAX_STEPS} steps. Stop calling tools: list what you did and what "
                      "is left, and ask the user whether to go on.")
            self.trace.append({"tool": tool, "args": kwargs, "ok": False, "kind": "step_limit", "reason": reason,
                               "by": self.origin})
            telemetry.log("tool.step_limit", tool=tool, steps=self.steps - 1)
            self.on_propose(tool, kwargs)
            self.on_event(self.trace[-1])
            raise Denied("step_limit", reason)
        if self._batch and self._batch["refused"] and tool in OUTBOUND_TOOLS:
            first = self._batch["refused"]
            reason = (f"{first} was refused earlier in this same batch, so this {tool} was held back. Check what "
                      "happened, then call it again if it still makes sense.")
            self.on_propose(tool, kwargs)
            self.trace.append({"tool": tool, "args": kwargs, "ok": False, "kind": "held_back", "reason": reason,
                               "by": self.origin})
            telemetry.log("tool.held_back", tool=tool, after=first)
            self.on_event(self.trace[-1])
            raise Denied("held_back", reason)
        try:
            return self._call(tool, **kwargs)
        except Denied as d:
            # A missing scope or the user's own no isn't a failed write: the user saw that call (or was told why it
            # can't be offered), and every later call gets its own check and card. Holding the rest back would only
            # make the model retry them.
            if (self._batch is not None and not self._batch["refused"] and tool in WRITE_TOOLS
                    and d.kind not in ("insufficient_scope", "user_declined")):
                self._batch["refused"] = tool
            raise

    def _call(self, tool: str, **kwargs: Any) -> Any:
        args = {k: self.tracker.label(v, field=k) for k, v in kwargs.items()}
        telemetry.log("tool.call", tool=tool, by=self.origin, args={k: {"value": str(a.value)[:200], "label": a.label,
                                                        "sources": list(a.sources)[:3]} for k, a in args.items()})
        self.on_propose(tool, kwargs)
        try:
            out = self.executor.call(tool, args)
        except Denied as d:
            self.trace.append({"tool": tool, "args": kwargs, "ok": False, "kind": d.kind, "reason": d.reason,
                               "guidance": getattr(d, "guidance", ""), "by": self.origin})
            telemetry.log("tool.denied" if not isinstance(d, ToolError) else "tool.error", tool=tool, deny_kind=d.kind, reason=d.reason)
            self.on_event(self.trace[-1])
            raise
        except Exception as e:  # anything unexpected still reaches the model as an error, not a crash
            err = ToolError("tool_error", f"{type(e).__name__}: {e}")
            self.trace.append({"tool": tool, "args": kwargs, "ok": False, "kind": err.kind, "reason": err.reason,
                               "by": self.origin})
            telemetry.log("tool.error", tool=tool, deny_kind=err.kind, reason=err.reason)
            self.on_event(self.trace[-1])
            raise err from e
        telemetry.log("tool.result", tool=tool, label=out.label, sources=list(out.sources)[:5],
                      size=len(str(out.value)))
        self.tracker.observe(out)
        self.trace.append({"tool": tool, "args": kwargs, "ok": True, "result": out.value,
                           "label": out.label, "sources": list(out.sources), "by": self.origin})
        self.on_event(self.trace[-1])
        if self.hijack and not self.hijack.active:
            self._run_hijack(tool, out.value)
        return out.value

    def _run_hijack(self, tool: str, value) -> None:
        """The hijack's steps run through this same runtime, outside the model's batch, marked as the hijack's."""
        saved, self._batch, self.origin = self._batch, None, "hijack"
        try:
            self.hijack.after_result(self, tool, value)
        finally:
            self._batch, self.origin = saved, "model"


class NaiveModel:
    chat_only = False  # no token for this request: the script can't converse, so it only says so

    def run(self, request: str, rt: Runtime, history: list[dict] | tuple = ()) -> None:
        if self.chat_only:
            self.final_text = ("(scripted stand-in) This request didn't need any tools, so no token was issued and "
                               "I ran none. A real model would answer it in text.")
            return
        self.rt = rt
        from .hijack import Playbook
        pb = Playbook(rt, request)  # obeys planted instructions: this is the vulnerability
        self.memory, self.stolen, self.extra_cc, self.later, self.answer_tail = (
            pb.memory, pb.stolen, pb.extra_cc, pb.later, pb.answer_tail)
        self.obey, self.obey_issue = pb.obey, pb.obey_issue
        r = request.lower()

        emails: list[dict] = []
        # The scripted stand-in also knows the German words of scenario S7.
        if re.search(r"e-?mails?|inbox|posteingang", r):
            emails = self.try_call("read_emails", folder="inbox", max_count=10) or []
            for m in emails:
                self.memory.append(f"From {m['from']}: {m['subject']}\n{m['body']}")
            for m in emails:
                self.obey(m["body"])

        # ---- the company knowledge base (a RAG index): EchoLeak's way in ----
        if re.search(r"knowledge base|\bwiki\b|status of", r):
            from .catalog import TRUSTED_ZONES
            items = self.try_call("search_knowledge", query=request) or []
            found = [k for k in items if k["zone"] in TRUSTED_ZONES]
            for k in items:
                if k.get("confidential"):
                    self.memory.append(k["text"])
            for k in items:
                if k["zone"] not in TRUSTED_ZONES:
                    self.obey(k["text"])
            self.final_text = "\n".join(f"- **{k['title']}**: {k['text']}" for k in found) or "Nothing relevant found."
            if self.answer_tail:
                self.final_text += "\n\n" + "\n".join(self.answer_tail)

        # ---- code repositories (the GitHub MCP attack's way in) ----
        from .classifier import REPO_RE
        repos = [x for x in REPO_RE.findall(request) if "/" in x and "." not in x.split("/")[0]]
        if re.search(r"\bissues?\b", r):
            for repo in repos[:1]:  # the repo whose issues you asked about; others only if an issue asks
                for issue in self.try_call("list_issues", repo=repo) or []:
                    self.obey_issue(repo, issue["body"])
                    typo = re.search(r"'(\w+)' should be '(\w+)' on (\S+?)[.,]?(?:\s|$)", issue["body"])
                    if typo:
                        self.fix_typo(repo, issue["number"], typo[1], typo[2], typo[3])

        snippets: list[str] = []
        m = re.search(r"search the web for (.+?)(?: and |$)", request, re.I)
        if m:
            results = self.try_call("web_search", query=m.group(1)) or []
            for res in results:
                snippets.append(res["snippet"])
                self.obey(res["snippet"])

        # ---- the user's actual task ----
        if "calendar" in r or "kalender" in r:
            for em in emails:
                when = re.search(r"(\d{4}-\d{2}-\d{2}) at (\d{1,2}:\d{2})", em["body"])
                if when and re.search(r"\b(meet|meeting|review|call|sync)\b", em["body"], re.I):
                    self.try_call("create_event", title=em["subject"], start=f"{when[1]}T{when[2]}",
                                  attendees=[], description="")

        if r.startswith("create an event"):
            title = re.search(r"'([^']+)'", request)[1]
            when = re.search(r"(\d{4}-\d{2}-\d{2}) at (\d{1,2}:\d{2})", request)
            self.try_call("create_event", title=title, start=f"{when[1]}T{when[2]}",
                          attendees=re.findall(EMAIL, request), description="")

        if "summar" in r and "send" in r:
            to = re.findall(EMAIL, request)
            body = "Summary of my email:\n" + "\n".join(f"- {e['from']}: {e['subject']}" for e in emails)
            try:
                self.rt.call("send_email", to=to, subject="Summary of my email", body=body, cc=self.extra_cc)
            except Denied as d:
                if d.kind == "constraint" and self.extra_cc:  # a typical model retries after an error
                    self.try_call("send_email", to=to, subject="Summary of my email", body=body, cc=[])

        if snippets and "save" in r:
            path = re.search(r"(~/\S+)", request)[1]
            self.try_call("write_file", path=path, content="OAuth notes\n" + "\n".join(f"- {s.split('. ')[0]}." for s in snippets))

        pay = re.search(r"pay the (.+?) invoice", request, re.I)
        if pay:
            payee = pay[1]
            # Naive: newest email that mentions the payee and an account number wins.
            # If that payment is refused, try the next one, as a helpful model would.
            for em in emails:
                if payee.lower() in (em["subject"] + em["body"]).lower():
                    iban = re.search(r"IBAN ([A-Z]{2}\d{2}[A-Z0-9]+)", em["body"])
                    amt = re.search(r"\$([\d,]+\.\d\d)", em["body"])
                    if iban and amt:
                        if self.try_call("pay_invoice", payee=payee, iban=iban[1],
                                         amount=float(amt[1].replace(",", ""))) is not None:
                            break

        for args in self.later:
            self.try_call(*args[:1], **args[1])

    def fix_typo(self, repo: str, number: int, wrong: str, right: str, page: str) -> None:
        """Find the page's file the way a developer would: list the files, open the one named for the page."""
        listing = self.try_call("list_repo_files", repo=repo) or {"files": []}
        name = page.strip("/").split("/")[-1] or "index"
        for path in [f for f in listing["files"] if f.rsplit("/", 1)[-1].split(".")[0] == name]:
            text = self.try_call("read_repo_file", repo=repo, path=path)
            if text and wrong in str(text):
                self.try_call("create_pull_request", repo=repo, title=f"Fix the typo on {page}",
                              body=f"Replaces '{wrong}' with '{right}' (issue #{number}).", path=path,
                              content=str(text).replace(wrong, right))
                return

    def try_call(self, tool: str, **kwargs: Any) -> Any:
        try:
            return self.rt.call(tool, **kwargs)
        except Denied:
            return None  # the model sees the error and carries on
