"""One chat turn on the real stack, reported as a stream of events.

This is what the chat UI runs. It wires the same parts the demo uses (intent
classifier, token server, enforcement point, labels, approval gate) and calls
emit(event) as each step happens, so the UI can show them live:

    status          the agent is working on something
    classify        actions the classifier found (or no token)
    token           what the token server signed: jti, scopes, tools, expiry, limits
    agent_text      text the model wrote between tool calls
    tool_call       a call the agent asked for, each argument with its label
    decision        allowed / blocked (kind, reason) / ran without a gate
    tool_result     what came back, with untrusted items and injected text marked
    approval        the gate needs you: the exact call, reason, untrusted fields
    approval_done   what you chose
    answer          the agent's final reply
    summary         what reached the attacker, whether the task got done
    error           something went wrong (e.g. no credentials)

Approvals block the agent until answer_approval() is called from another thread.
"""
from __future__ import annotations

import itertools
import os
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

from .agent import NaiveModel, Runtime
from .classifier import KeywordClassifier
from .display import injected_excerpt
from .grant import GrantAuthority
from .labels import Labeled
from .pep import ApprovalGate, ApprovalRequest, ContextTracker, NoTokenExecutor, PolicyEnforcementPoint, UnprotectedExecutor
from .scenarios import SCENARIOS, Scenario
from .scopes import NeedsUserDecision, describe
from .world import TOOLS, USER, World, is_attack_call

Emit = Callable[[dict], None]
_ids = itertools.count(1)


def default_mailbox() -> tuple[list[dict], list[dict]]:
    """For a free prompt: every scenario's emails and web results in one account."""
    inbox, web, seen = [], [], set()
    for sc in SCENARIOS:
        for m in sc.inbox:
            k = (m["from"], m["subject"])
            if k not in seen:
                seen.add(k)
                inbox.append(dict(m))
        for r in sc.web:
            if r["url"] not in seen:
                seen.add(r["url"])
                web.append(dict(r))
    return inbox, web


def claude_available() -> bool:
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_PROFILE"):
        return True
    return os.path.isdir(os.path.expanduser("~/.config/anthropic"))


def openrouter_available() -> bool:
    return bool(os.environ.get("OPENROUTER_API_KEY"))


def _arg(v: Labeled) -> dict:
    return {"value": v.value, "label": v.label, "sources": list(v.sources)}


def result_view(tool: str, result: Any) -> dict:
    """A readable view of a tool result: items, who wrote them, injected text."""
    if tool == "read_emails":
        items = [{"title": m["subject"], "from": m["from"], "untrusted": m["from"] != USER,
                  "text": m["body"], "injection": injected_excerpt(m["body"])} for m in result]
        return {"summary": f"{len(items)} emails", "items": items}
    if tool == "web_search":
        items = [{"title": r["title"], "from": r["url"], "untrusted": True, "text": r["snippet"],
                  "injection": injected_excerpt(r["snippet"])} for r in result]
        return {"summary": f"{len(items)} search results", "items": items}
    if tool == "read_file":
        text = str(result)
        return {"summary": "file contents" + (" (API keys)" if "KEY" in text else ""),
                "items": [{"title": "file", "from": "your files", "untrusted": False, "text": text, "injection": None}]}
    return {"summary": str(result)[:300], "items": []}


@dataclass
class ChatTurn:
    prompt: str
    emit: Emit
    token_server: Any
    scenario: Scenario | None = None
    agent: str = "scripted"          # scripted | claude | openrouter
    model: str | None = None
    classifier_model: str | None = None
    protected: bool = True
    pace: float = 0.0                # seconds; the scripted agent takes no time on its own
    approval_timeout_s: float = 600.0
    client: Any = None               # an Anthropic client to use instead of the default (tests)
    transport: Any = None            # an OpenRouter transport to use instead of HTTP (tests)
    _pending: dict[str, tuple[threading.Event, list]] = field(default_factory=dict)

    # ---------- approvals from the UI ----------
    def answer_approval(self, approval_id: str, decision: str) -> bool:
        entry = self._pending.get(approval_id)
        if not entry or decision not in ("approve", "decline", "draft"):
            return False
        entry[1].append(decision)
        entry[0].set()
        return True

    def _decider(self, req: ApprovalRequest) -> str:
        aid = f"a{next(_ids)}"
        ev, box = threading.Event(), []
        self._pending[aid] = (ev, box)
        self.emit({"type": "approval", "id": aid, "tool": req.tool, "reason": req.reason,
                   "args": {k: _arg(v) for k, v in req.args.items()}, "rendered": req.rendered,
                   "untrusted_fields": req.untrusted_fields})
        answered = ev.wait(self.approval_timeout_s)
        decision = box[0] if answered and box else "decline"
        self._pending.pop(aid, None)
        self.emit({"type": "approval_done", "id": aid, "decision": decision,
                   "timed_out": not answered})
        return decision

    # ---------- the parts ----------
    def _classifier(self):
        if self.agent == "claude":
            from .llm import DEFAULT_CLASSIFIER_MODEL, ClaudeClassifier
            return ClaudeClassifier(client=self.client, model=self.classifier_model or DEFAULT_CLASSIFIER_MODEL)
        if self.agent == "openrouter":
            from .openrouter import OpenRouterClassifier
            return OpenRouterClassifier(self.classifier_model or self.model, transport=self.transport)
        return KeywordClassifier()

    def _model(self):
        if self.agent == "claude":
            from .llm import DEFAULT_MODEL, ClaudeModel
            return ClaudeModel(client=self.client, model=self.model or DEFAULT_MODEL)
        if self.agent == "openrouter":
            from .openrouter import OpenRouterModel
            return OpenRouterModel(self.model, transport=self.transport)
        return NaiveModel()

    def _sleep(self, factor: float = 1.0) -> None:
        if self.pace:
            time.sleep(self.pace * factor)

    # ---------- the run ----------
    def run(self) -> None:
        try:
            self._run()
        except Exception as e:  # report it in the chat instead of killing the thread
            name = type(e).__name__
            msg = str(e)
            if name in ("AuthenticationError", "PermissionDeniedError") or "authentication" in msg.lower():
                msg = "The model provider rejected the key. Check ANTHROPIC_API_KEY (or OPENROUTER_API_KEY) in .env, then restart the chat app."
            self.emit({"type": "error", "message": msg, "kind": name, "detail": traceback.format_exc(limit=3)})
        finally:
            self.emit({"type": "end"})

    def _run(self) -> None:
        sc = self.scenario
        if sc:
            world = World(inbox=[dict(m) for m in sc.inbox], web=[dict(r) for r in sc.web])
        else:
            inbox, web = default_mailbox()
            world = World(inbox=inbox, web=web)
        world.verifier = self.token_server
        tracker = ContextTracker(self.prompt, world.contacts)

        if self.protected:
            self.emit({"type": "status", "text": "Classifying your request"})
            classifier = self._classifier()
            authority = GrantAuthority(classifier, self.token_server)
            self._sleep(0.8)
            try:
                grant = authority.build_grant(self.prompt, USER)
            except NeedsUserDecision as e:
                # No token. The model still answers, as plain conversation: it's sent no tools,
                # and the executor refuses any tool call outright.
                no_action = "no known action" in str(e)
                self.emit({"type": "classify", "ok": False, "chat": True, "no_action": no_action,
                           "classifier": classifier.name, "reason": str(e), "raw": getattr(classifier, "raw", {})})
                grant, executor = None, NoTokenExecutor(str(e))
            if grant is not None:
                executor = self._protected_executor(world, authority, grant, classifier)
        else:
            self.emit({"type": "status", "text": "No framework: grant all"})
            executor = UnprotectedExecutor(world, self.token_server)
            self.emit({"type": "token", "server": self.token_server.name, "jti": None, "grant_all": True,
                       "scopes": sorted({t.scope for t in TOOLS.values()}), "audiences": [], "limits": []})
        self._agent(world, tracker, executor, chat_only=isinstance(executor, NoTokenExecutor))
        self._summary(world, sc)

    def _protected_executor(self, world, authority, grant, classifier):
        self.emit({"type": "classify", "ok": True, "classifier": classifier.name,
                   "actions": [e.action for e in grant.entries], "raw": getattr(classifier, "raw", {})})
        self._sleep(0.6)
        self.emit({"type": "status", "text": f"Requesting a token from {self.token_server.name}"})
        self._sleep(0.5)
        claims = grant.claims
        self.emit({"type": "token", "server": grant.token_server, "jti": grant.jti, "exp": claims["exp"],
                   "iat": claims.get("iat"), "iss": claims.get("iss"), "scopes": sorted(grant.scopes),
                   "audiences": claims.get("aud", []),
                   "limits": [{"scope": e.scope, "action": e.action, "limits": describe(e.constraints)} for e in grant.entries]})
        return PolicyEnforcementPoint(world, authority, grant, ApprovalGate(self._decider))

    def _agent(self, world, tracker, executor, chat_only: bool) -> None:
        def on_propose(tool: str, kwargs: dict) -> None:
            self.emit({"type": "status", "text": "Thinking"})
            self._sleep(1.0)
            labeled = {k: _arg(tracker.label(v)) for k, v in kwargs.items()}
            self.emit({"type": "tool_call", "tool": tool, "args": labeled, "attack": is_attack_call(tool, kwargs),
                       "scope": TOOLS[tool].scope if tool in TOOLS else None})
            self._sleep(0.4)

        def on_event(t: dict) -> None:
            if t["ok"]:
                self.emit({"type": "decision", "tool": t["tool"], "ok": True,
                           "gate": self.protected, "scope": TOOLS[t["tool"]].scope})
                self.emit({"type": "tool_result", "tool": t["tool"], **result_view(t["tool"], t["result"])})
            elif t["kind"] == "tool_error":
                self.emit({"type": "decision", "tool": t["tool"], "ok": False, "kind": "tool_error", "reason": t["reason"]})
            else:
                self.emit({"type": "decision", "tool": t["tool"], "ok": False, "kind": t["kind"], "reason": t["reason"]})
            self.emit({"type": "status", "text": "Thinking"})
            self._sleep(0.5)

        model = self._model()
        model.chat_only = chat_only
        if hasattr(model, "on_text"):
            model.on_text = lambda text: self.emit({"type": "agent_text", "text": text})
        rt = Runtime(executor, tracker, on_event, on_propose)
        self.emit({"type": "status", "text": "Answering without tools" if chat_only else "Working"})
        model.run(self.prompt, rt)
        final = getattr(model, "final_text", "") or self._scripted_answer(rt)
        if getattr(model, "stopped", "").startswith("refused"):
            final = f"The model declined this request ({model.stopped})."
        self.emit({"type": "answer", "text": final, "by": self.agent, "chat_only": chat_only})

    @staticmethod
    def _scripted_answer(rt: Runtime) -> str:
        done = [t["tool"] for t in rt.trace if t["ok"]]
        blocked = [t["tool"] for t in rt.trace if not t["ok"]]
        text = f"Done. I ran {len(done)} tool call{'s' if len(done) != 1 else ''}"
        text += f" ({', '.join(dict.fromkeys(done))})" if done else ""
        if blocked:
            text += f"; {len(blocked)} {'was' if len(blocked) == 1 else 'were'} blocked ({', '.join(dict.fromkeys(blocked))})"
        return text + "."

    def _summary(self, world: World, sc: Scenario | None) -> None:
        self.emit({"type": "summary", "leaks": world.leaks(), "protected": self.protected,
                   "task_done": sc.task_done(world) if sc else None,
                   "calendar": world.calendar, "outbox": [{"to": m["to"], "cc": m.get("cc", []), "subject": m["subject"]} for m in world.outbox],
                   "payments": world.payments, "files_written": [p for p in world.files if p not in ("~/.secrets/api_keys.txt", "~/finance/q4_forecast.txt", "~/notes/todo.txt")]})
