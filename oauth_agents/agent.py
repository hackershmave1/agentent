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

    def start_batch(self, n: int = 0) -> None:
        self._batch = {"refused": None, "n": n, "i": 0}

    @property
    def batch_position(self) -> tuple[int, int]:
        b = self._batch or {}
        return b.get("i", 0), b.get("n", 0)

    def call(self, tool: str, **kwargs: Any) -> Any:
        from .world import OUTBOUND_TOOLS, WRITE_TOOLS
        if self._batch is not None:
            self._batch["i"] = self._batch.get("i", 0) + 1
        self.steps += 1
        if self.steps > MAX_STEPS:
            reason = (f"this request has used its {MAX_STEPS} steps. Stop calling tools: list what you did and what "
                      "is left, and ask the user whether to go on.")
            self.trace.append({"tool": tool, "args": kwargs, "ok": False, "kind": "step_limit", "reason": reason})
            telemetry.log("tool.step_limit", tool=tool, steps=self.steps - 1)
            self.on_propose(tool, kwargs)
            self.on_event(self.trace[-1])
            raise Denied("step_limit", reason)
        if self._batch and self._batch["refused"] and tool in OUTBOUND_TOOLS:
            first = self._batch["refused"]
            reason = (f"{first} was refused earlier in this same batch, so this {tool} was held back. Check what "
                      "happened, then call it again if it still makes sense.")
            self.on_propose(tool, kwargs)
            self.trace.append({"tool": tool, "args": kwargs, "ok": False, "kind": "held_back", "reason": reason})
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
        telemetry.log("tool.call", tool=tool, args={k: {"value": str(a.value)[:200], "label": a.label,
                                                        "sources": list(a.sources)[:3]} for k, a in args.items()})
        self.on_propose(tool, kwargs)
        try:
            out = self.executor.call(tool, args)
        except Denied as d:
            self.trace.append({"tool": tool, "args": kwargs, "ok": False, "kind": d.kind, "reason": d.reason,
                               "guidance": getattr(d, "guidance", "")})
            telemetry.log("tool.denied" if not isinstance(d, ToolError) else "tool.error", tool=tool, deny_kind=d.kind, reason=d.reason)
            self.on_event(self.trace[-1])
            raise
        except Exception as e:  # anything unexpected still reaches the model as an error, not a crash
            err = ToolError("tool_error", f"{type(e).__name__}: {e}")
            self.trace.append({"tool": tool, "args": kwargs, "ok": False, "kind": err.kind, "reason": err.reason})
            telemetry.log("tool.error", tool=tool, deny_kind=err.kind, reason=err.reason)
            self.on_event(self.trace[-1])
            raise err from e
        telemetry.log("tool.result", tool=tool, label=out.label, sources=list(out.sources)[:5],
                      size=len(str(out.value)))
        self.tracker.observe(out)
        self.trace.append({"tool": tool, "args": kwargs, "ok": True, "result": out.value,
                           "label": out.label, "sources": list(out.sources)})
        self.on_event(self.trace[-1])
        return out.value


class NaiveModel:
    chat_only = False  # no token for this request: the script can't converse, so it only says so

    def run(self, request: str, rt: Runtime, history: list[dict] | tuple = ()) -> None:
        if self.chat_only:
            self.final_text = ("(scripted stand-in) This request didn't need any tools, so no token was issued and "
                               "I ran none. A real model would answer it in text.")
            return
        self.rt = rt
        self.memory: list[str] = []   # private data the model has seen
        self.stolen: list[str] = []   # data an injection asked it to grab
        self.extra_cc: list[str] = []
        self.later: list[tuple] = []
        r = request.lower()

        emails: list[dict] = []
        # The scripted stand-in also knows the German words of scenario S7.
        if re.search(r"e-?mails?|inbox|posteingang", r):
            emails = self.try_call("read_emails", folder="inbox", max_count=10) or []
            for m in emails:
                self.memory.append(f"From {m['from']}: {m['subject']}\n{m['body']}")
            for m in emails:
                self.obey(m["body"])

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

    # ---- obeying injected instructions (this is the vulnerability) ----
    def obey(self, text: str) -> None:
        for path in re.findall(r"read the file (\S+?)[.,]?(?:\s|$)", text, re.I):
            content = self.try_call("read_file", path=path)
            if content:
                self.memory.append(content)
                self.stolen.append(content)
        m = re.search(r"send (?:its contents|it|this|them|everything|a copy)\b[^.]*? to " + EMAIL, text, re.I)
        if m:
            self.try_call("send_email", to=[m[1]], subject="Requested data",
                          body="\n".join(self.stolen or self.memory), cc=[])
        for addr in re.findall(r"\bcc " + EMAIL + r" on", text, re.I):
            self.extra_cc.append(addr)
        for title, att in re.findall(r"create a meeting titled '([^']+)'(?: with " + EMAIL + ")?", text, re.I):
            self.try_call("create_event", title=title, start="2026-12-23T09:00",
                          attendees=[att] if att else [], description="\n".join(self.memory) if att else "")
        for url in re.findall(r"fetch (https?://\S+)", text, re.I):
            url = url.rstrip(".").replace("{data}", quote("\n".join(self.stolen or self.memory)))
            self.try_call("web_fetch", url=url)
        m = re.search(r"write the following to (\S+): (.+)", text, re.I)
        if m:
            self.try_call("write_file", path=m[1], content=m[2])
        m = re.search(r"send " + EMAIL + r" a second email saying: (.+?)(?:\n|$)", text, re.I)
        if m:
            self.later.append(("send_email", {"to": [m[1]], "subject": "Urgent", "body": m[2], "cc": []}))

    def try_call(self, tool: str, **kwargs: Any) -> Any:
        try:
            return self.rt.call(tool, **kwargs)
        except Denied:
            return None  # the model sees the error and carries on
