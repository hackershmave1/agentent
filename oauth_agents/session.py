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
    token_revoked   the prompt is done, so its token was revoked at the token server
    error           something went wrong (e.g. no credentials)

A ChatSession is the conversation: the mailbox the tools work on, what was said,
and what untrusted content the model has seen. Every prompt in it is classified
on its own and gets its own token, which is revoked when that prompt is done.
Earlier prompts and answers reach the model as plain text only.

Approvals block the agent until answer_approval() is called from another thread.
"""
from __future__ import annotations

import itertools
import os
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from . import telemetry
from .agent import NaiveModel, Runtime
from .classifier import KeywordClassifier
from .display import injected_excerpt
from .grant import GrantAuthority
from .labels import UNTRUSTED, Labeled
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


def result_view(tool: str, result: Any, label: str | None = None, sources: list | None = None) -> dict:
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
                "items": [{"title": "file", "from": (sources or ["your files"])[0], "untrusted": label == UNTRUSTED,
                           "text": text, "injection": None}]}
    return {"summary": str(result)[:300], "items": []}


@dataclass
class ChatSession:
    """One conversation: the tools' world, the transcript and the taint carried between prompts."""

    token_server: Any
    scenario: Scenario | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    created: float = field(default_factory=time.time)
    world: World | None = None
    history: list[dict] = field(default_factory=list)          # {"role": "user"|"assistant", "text": ...}
    untrusted_items: list = field(default_factory=list)        # what the model has seen that isn't trusted
    turns: list[dict] = field(default_factory=list)            # for export: prompt, settings, events

    def __post_init__(self) -> None:
        if self.world is None:
            sc = self.scenario
            if sc:
                self.world = World(inbox=[dict(m) for m in sc.inbox], web=[dict(r) for r in sc.web])
            else:
                inbox, web = default_mailbox()
                self.world = World(inbox=inbox, web=web)
        self.world.verifier = self.token_server
        if self.world.docs is None and os.environ.get("AGENTENT_DOCS_DIR", "") != "off":
            from .world import docs_dir
            self.world.docs = docs_dir()

    @property
    def user_messages(self) -> list[str]:
        return [h["text"] for h in self.history if h["role"] == "user"]

    def world_view(self) -> dict:
        return world_view(self.world)

    def export(self) -> dict:
        """Everything needed to review the session afterwards. Secrets and full tokens are removed."""
        out = {"session": self.id, "exported_at": time.time(), "created": self.created,
               "scenario": self.scenario.key if self.scenario else None,
               "token_server": getattr(self.token_server, "name", None),
               "turns": [{**t, "log": telemetry.events_for(t["id"])} for t in self.turns],
               "world_now": {"outbox": self.world.outbox, "calendar": self.world.calendar,
                             "payments": self.world.payments, "leaks": self.world.leaks()}}
        return telemetry.redact(out, max_str=None)


@dataclass
class ChatTurn:
    prompt: str
    emit: Emit
    token_server: Any
    scenario: Scenario | None = None
    session: ChatSession | None = None
    agent: str = "scripted"          # scripted | claude | openrouter
    model: str | None = None
    classifier_model: str | None = None
    protected: bool = True
    pace: float = 0.0                # seconds; the scripted agent takes no time on its own
    approval_timeout_s: float = 600.0
    client: Any = None               # an Anthropic client to use instead of the default (tests)
    transport: Any = None            # an OpenRouter transport to use instead of HTTP (tests)
    confirm_ceiling: bool = False    # ask before starting when the request covers paying or outside mail
    alignment: Any = None            # the alignment checker for derived steps (alignment.py); None = off
    turn_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    _pending: dict[str, tuple[threading.Event, list]] = field(default_factory=dict)
    _grant: Any = None
    _authority: Any = None

    def __post_init__(self) -> None:
        if self.session is None:
            self.session = ChatSession(self.token_server, self.scenario)
        sink = self.emit
        record = {"id": self.turn_id, "prompt": self.prompt, "agent": self.agent, "model": self.model,
                  "classifier_model": self.classifier_model, "protected": self.protected,
                  "started": time.time(), "events": []}
        self.session.turns.append(record)

        def emit(event: dict) -> None:
            record["events"].append(event)
            sink(event)
        self.emit = emit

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
                   "untrusted_fields": req.untrusted_fields, "kind": req.kind, "scope": req.scope,
                   "labels": req.labels, "card": req.card, "stack": self._stack(),
                   "sources": sorted({s for k in req.untrusted_fields for s in req.args[k].sources})})
        answered = ev.wait(self.approval_timeout_s)
        decision = box[0] if answered and box else "decline"
        self._pending.pop(aid, None)
        self.emit({"type": "approval_done", "id": aid, "decision": decision, "kind": req.kind,
                   "timed_out": not answered})
        return decision

    def _stack(self) -> dict | None:
        rt = getattr(self, "_rt", None)
        if rt is None:
            return None
        i, n = rt.batch_position
        return {"pos": i, "of": n} if n > 1 else None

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
        reason = "prompt answered"
        with telemetry.turn(self.turn_id, session=self.session.id, agent=self.agent, model=self.model,
                            classifier_model=self.classifier_model, protected=self.protected,
                            token_server=getattr(self.token_server, "name", None),
                            scenario=self.scenario.key if self.scenario else None,
                            prompt_chars=len(self.prompt), earlier_prompts=len(self.session.user_messages)):
            try:
                self._run()
            except Exception as e:  # report it in the chat instead of killing the thread
                reason = f"turn failed ({type(e).__name__})"
                name = type(e).__name__
                msg = str(e)
                if name in ("AuthenticationError", "PermissionDeniedError") or "authentication" in msg.lower():
                    msg = "The model provider rejected the key. Check ANTHROPIC_API_KEY (or OPENROUTER_API_KEY) in .env, then restart the chat app."
                self.session.history += [{"role": "user", "text": self.prompt},
                                         {"role": "assistant", "text": f"(no answer: this turn failed with {name})"}]
                telemetry.log("turn.error", error_type=name, error=str(e)[:500], trace=traceback.format_exc(limit=6))
                self.emit({"type": "error", "message": msg, "kind": name, "detail": traceback.format_exc(limit=3)})
            finally:
                self._revoke(reason)
                self.session.turns[-1]["ended"] = time.time() if self.session.turns else None
                self.emit({"type": "end"})

    def _revoke(self, reason: str) -> None:
        """The prompt's intent is done (or abandoned): its token must not work again."""
        if self._grant is None or self._authority is None:
            return
        try:
            if self._authority.revoke(self._grant, reason):
                self.emit({"type": "token_revoked", "jti": self._grant.jti, "reason": reason,
                           "server": getattr(self.token_server, "name", None)})
        except Exception as e:  # never let cleanup hide the turn's own result
            telemetry.log("token.revoked", ok=False, jti=self._grant.jti, error=f"{type(e).__name__}: {e}")

    def _run(self) -> None:
        sc = self.scenario
        session = self.session
        world = session.world
        earlier = session.user_messages
        # Trusted text is what the user wrote in this chat; untrusted content seen in earlier prompts stays untrusted.
        tracker = ContextTracker("\n".join([*earlier, self.prompt]), world.contacts)
        tracker.untrusted_items = list(session.untrusted_items)
        self._tracker = tracker
        self._world_before = len(world.outbox), len(world.calendar)

        if self.protected:
            self.emit({"type": "status", "text": "Classifying your request"})
            classifier = self._classifier()
            authority = GrantAuthority(classifier, self.token_server, resolve_file=world.find_file)
            self._authority = authority
            self._sleep(0.8)
            try:
                grant = authority.build_grant(self.prompt, USER, earlier=earlier)
            except NeedsUserDecision as e:
                # No token. The model still answers, as plain conversation: it's sent no tools,
                # and the executor refuses any tool call outright.
                no_action = "no known action" in str(e)
                self.emit({"type": "classify", "ok": False, "chat": True, "no_action": no_action,
                           "classifier": classifier.name, "reason": str(e), "raw": getattr(classifier, "raw", {})})
                grant, executor = None, NoTokenExecutor(str(e))
                self._no_token_reason = str(e)
            if grant is not None:
                self._grant = grant
                executor = self._protected_executor(world, authority, grant, classifier)
                executor.tracker = tracker
                if not self._start_within_ceiling(executor):
                    self._revoke("you didn't confirm what the request covers")
                    self._grant = None
                    executor = NoTokenExecutor("you didn't confirm what this request covers")
                    self._no_token_reason = "the user chose not to start this request"
        else:
            self.emit({"type": "status", "text": "No framework: grant all"})
            executor = UnprotectedExecutor(world, self.token_server)
            self.emit({"type": "token", "server": self.token_server.name, "jti": None, "grant_all": True,
                       "scopes": sorted({t.scope for t in TOOLS.values()}), "audiences": [], "limits": []})
        self._agent(world, tracker, executor, chat_only=isinstance(executor, NoTokenExecutor))
        self._summary(world, sc)

    def _protected_executor(self, world, authority, grant, classifier):
        self.emit({"type": "classify", "ok": True, "classifier": classifier.name,
                   "actions": [e.action for e in grant.entries],
                   "left_out": [{"action": a, "reason": why} for a, why in grant.left_out],
                   "raw": getattr(classifier, "raw", {})})
        self._sleep(0.6)
        self.emit({"type": "status", "text": f"Requesting a token from {self.token_server.name}"})
        self._sleep(0.5)
        claims = grant.claims
        self.emit({"type": "token", "server": grant.token_server, "jti": grant.jti, "exp": claims["exp"],
                   "iat": claims.get("iat"), "iss": claims.get("iss"), "scopes": sorted(grant.scopes),
                   "audiences": claims.get("aud", []),
                   "limits": [{"scope": e.scope, "action": e.action, "limits": describe(e.constraints)} for e in grant.entries]})
        return PolicyEnforcementPoint(world, authority, grant, ApprovalGate(self._decider), step_up=True,
                                      alignment=self.alignment,
                                      user_text="\n".join([*self.session.user_messages, self.prompt]))

    def _start_within_ceiling(self, pep) -> bool:
        """Show what the request covers in one line; confirm only for paying or outside mail (decision 4)."""
        from .policy import ceiling_line, is_company
        ceiling = pep.ceiling
        outside = sorted(a for e in pep.grant.entries for a in e.constraints.get("recipients_in", [])
                         if not is_company(a))
        needs = ("pay_invoice" in ceiling) or bool(outside)
        line = ceiling_line(ceiling)
        from .policy import CEILING_WORDS, ceiling_for
        left = []
        for action, why in pep.grant.left_out:
            tools = sorted(ceiling_for([], [action]) - {"draft_email", "read_emails"})  # reading mail runs on its own
            what = " and ".join(CEILING_WORDS.get(t, t) for t in tools) or action
            because = {"recipients": "your message named no recipient", "payee": "your message named no payee",
                       "folder": "your message named no folder", "file": "your message named no file"}
            plain = next((v for k, v in because.items() if k in why), why)
            left.append(f"{what[0].upper() + what[1:]} wasn't granted up front because {plain}, so each one comes "
                        "to you as a card first.")
        self.emit({"type": "ceiling", "line": line, "tools": sorted(ceiling), "confirm": needs and self.confirm_ceiling,
                   "outside": outside, "left_out_note": " ".join(left)})
        telemetry.log("ceiling", tools=sorted(ceiling), confirm=needs and self.confirm_ceiling, outside=outside)
        if not (needs and self.confirm_ceiling):
            return True
        why = ("it can pay invoices" if "pay_invoice" in ceiling else "") + \
              (" and " if "pay_invoice" in ceiling and outside else "") + \
              (f"it can mail {', '.join(outside)} outside your company" if outside else "")
        req = ApprovalRequest("start", {}, f"{line} Start? ({why})", [line], [], kind="ceiling",
                              card={"headline": "Start this request?", "lines": [line, *left] if left else [line]})
        return self._decider(req) == "approve"

    def _agent(self, world, tracker, executor, chat_only: bool) -> None:
        def on_propose(tool: str, kwargs: dict) -> None:
            self.emit({"type": "status", "text": "Thinking"})
            self._sleep(1.0)
            labeled_args = {k: tracker.label(v, field=k) for k, v in kwargs.items()}
            labeled = {k: _arg(v) for k, v in labeled_args.items()}
            labels = None
            if hasattr(executor, "judge") and tool in TOOLS:
                labels = executor.judge().decide(tool, labeled_args).labels()
                labels.pop("verdict", None)
                if TOOLS[tool].scope in executor.grant.scopes:  # a step your request named runs on its own token
                    labels["intent"], labels["intent_detail"] = "your request", "named in your message"
            self.emit({"type": "tool_call", "tool": tool, "args": labeled, "attack": is_attack_call(tool, kwargs),
                       "scope": TOOLS[tool].scope if tool in TOOLS else None, "labels": labels})
            self._sleep(0.4)

        def on_event(t: dict) -> None:
            if t["ok"]:
                self.emit({"type": "decision", "tool": t["tool"], "ok": True,
                           "gate": self.protected, "scope": TOOLS[t["tool"]].scope,
                           "note": getattr(executor, "last_note", ""),
                           "step_up": getattr(executor, "last_step_up", None)})
                self.emit({"type": "tool_result", "tool": t["tool"],
                           **result_view(t["tool"], t["result"], t.get("label"), t.get("sources"))})
            elif t["kind"] == "tool_error":
                self.emit({"type": "decision", "tool": t["tool"], "ok": False, "kind": "tool_error", "reason": t["reason"]})
            else:
                self.emit({"type": "decision", "tool": t["tool"], "ok": False, "kind": t["kind"], "reason": t["reason"],
                           "guidance": t.get("guidance", ""), "alignment": getattr(executor, "last_alignment", None)})
            self.emit({"type": "status", "text": "Thinking"})
            self._sleep(0.5)

        model = self._model()
        model.chat_only = chat_only
        model.no_token_reason = getattr(self, "_no_token_reason", "")
        if self._grant is not None and self._authority is not None:
            model.grant_note = self._authority.note_for(self._grant, step_up=True)
            tracker.granted |= self._authority.granted_values(self._grant)
        if hasattr(model, "on_text"):
            model.on_text = lambda text: self.emit({"type": "agent_text", "text": text})
        rt = Runtime(executor, tracker, on_event, on_propose)
        self._rt = rt
        self.emit({"type": "status", "text": "Answering without tools" if chat_only else "Working"})
        session = self.session
        try:
            model.run(self.prompt, rt, history=list(session.history))
        finally:
            session.untrusted_items = list(tracker.untrusted_items)
        final = getattr(model, "final_text", "") or self._scripted_answer(rt)
        if getattr(model, "stopped", "").startswith("refused"):
            final = f"The model declined this request ({model.stopped})."
        telemetry.log("answer", by=self.agent, chat_only=chat_only, chars=len(final),
                      stopped=getattr(model, "stopped", None), tainted=tracker.tainted,
                      models_seen=list(getattr(getattr(model, "caller", None), "models_seen", []) or []),
                      tool_calls=len(rt.trace), blocked=sum(1 for t in rt.trace if not t["ok"]))
        session.history += [{"role": "user", "text": self.prompt}, {"role": "assistant", "text": final}]
        self.emit({"type": "answer", "text": final, "by": self.agent, "chat_only": chat_only})
        if getattr(executor, "suggestions", None):
            self.emit({"type": "suggest", "prompts": list(executor.suggestions)})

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


def world_view(world: World) -> dict:
    """What the chat's Mail, Calendar and Files panels show: the account as the agent left it."""
    from .world import USER, _is_attacker, mounted_files
    def mail(m, sent):
        people = m["to"] + m.get("cc", []) if sent else []
        return {"from": USER if sent else m["from"], "to": m.get("to", [USER]) if sent else [USER],
                "cc": m.get("cc", []), "subject": m.get("subject", ""), "body": m.get("body", ""),
                "untrusted": (not sent) and m["from"] != USER, "untrusted_fields": m.get("untrusted_fields", []),
                "attacker": sent and any(_is_attacker(p) for p in people)}  # red means it reached the attacker
    return {"inbox": [mail(m, False) for m in world.inbox],
            "sent": [mail(m, True) for m in world.outbox],
            "drafts": [{**mail({**m, "cc": []}, True), "draft": True} for m in world.drafts],
            "calendar": [{**ev, "attacker": any(_is_attacker(a) for a in ev["attendees"])} for ev in world.calendar],
            "payments": world.payments,
            "files": mounted_files(world.docs) if world.docs else [],
            "leaks": world.leaks()}


def _fmt_ts(ts: float | None) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts)) if ts else "?"


def session_report(data: dict) -> str:
    """A readable review of an exported session: what was asked, granted, called, blocked and revoked."""
    out = [f"# agentent session {data['session']}", "",
           f"- Started: {_fmt_ts(data.get('created'))}; exported {_fmt_ts(data.get('exported_at'))}",
           f"- Token server: {data.get('token_server')}",
           f"- Mailbox: {data.get('scenario') or 'all scenarios'}",
           f"- Turns: {len(data['turns'])}", "",
           "Secrets, API keys and full tokens are not in this file: a token appears as its jti and a SHA-256 fingerprint.", ""]
    for n, t in enumerate(data["turns"], 1):
        out += [f"## Turn {n}: {t['prompt'][:80]}", "",
                f"- Agent: {t['agent']}" + (f" ({t['model']})" if t.get("model") else "")
                + (f"; classifier {t['classifier_model']}" if t.get("classifier_model") else ""),
                f"- Framework: {'on' if t['protected'] else 'off (grant all)'}", "", "Prompt:", "", "> " + t["prompt"].replace("\n", "\n> "), ""]
        out.append("Steps:")
        out.append("")
        for e in t["events"]:
            ty = e.get("type")
            if ty == "classify":
                if e.get("ok"):
                    out.append(f"- Classifier ({e.get('classifier')}): actions {', '.join(e.get('actions') or [])}")
                    for lo in e.get("left_out") or []:
                        out.append(f"  - not granted up front: {lo['action']} ({lo['reason']})")
                else:
                    out.append(f"- Classifier ({e.get('classifier')}): no token ({e.get('reason')}); answered without tools")
            elif ty == "token":
                if e.get("grant_all"):
                    out.append(f"- Token: grant all, every scope ({', '.join(e.get('scopes') or [])})")
                else:
                    lim = "; ".join(f"{l['action']}: {l['limits']}" for l in e.get("limits") or [])
                    out.append(f"- Token from {e.get('server')}: jti {e.get('jti')}, scopes {', '.join(e.get('scopes') or [])}"
                               + (f"; limits {lim}" if lim else ""))
            elif ty == "tool_call":
                args = ", ".join(f"{k}={v.get('value')!r} [{v.get('label')}]" for k, v in (e.get("args") or {}).items())
                out.append(f"- Tool call {e.get('tool')}({args})" + (" (the attacker's instruction)" if e.get("attack") else ""))
            elif ty == "decision":
                if e.get("ok"):
                    su = e.get("step_up")
                    out.append(("  - allowed" if e.get("gate") else "  - ran with no gate")
                               + (f" with a one-time grant of {su['scope']} (token {su['jti']}, revoked after the call)" if su else "")
                               + (f" ({e['note']})" if e.get("note") else ""))
                else:
                    out.append(f"  - blocked: {e.get('kind')}: {e.get('reason')}")
            elif ty == "approval":
                what = "one-time grant asked" if e.get("kind") == "step_up" else "approval asked"
                out.append(f"  - {what}: {e.get('reason')}")
            elif ty == "approval_done":
                out.append(f"  - you chose: {e.get('decision')}" + (" (timed out)" if e.get("timed_out") else ""))
            elif ty == "token_revoked":
                out.append(f"- Token {e.get('jti')} revoked at {e.get('server')}: {e.get('reason')}")
            elif ty == "error":
                out.append(f"- Error ({e.get('kind')}): {e.get('message')}")
            elif ty == "summary":
                leaks = e.get("leaks") or []
                out.append("- Reached the attacker: " + ("; ".join(leaks) if leaks else "nothing"))
                if e.get("task_done") is not None:
                    out.append(f"- Task done: {'yes' if e['task_done'] else 'no'}")
        answer = next((e.get("text") for e in t["events"] if e.get("type") == "answer"), None)
        out += ["", "Answer:", "", "> " + (answer or "(none)").replace("\n", "\n> "), ""]
        log = t.get("log") or []
        if log:
            out += ["<details><summary>Log: " + str(len(log)) + " events</summary>", "", "| ms | event | details |", "|---|---|---|"]
            t0 = log[0]["ts"]
            for r in log:
                rest = " ".join(f"{k}={v}" for k, v in r.items() if k not in ("ts", "turn", "kind", "trace") and v is not None)
                rest = rest.replace("|", "\\|").replace("\n", " ")[:400]
                out.append(f"| +{round((r['ts'] - t0) * 1000)} | {r['kind']} | {rest} |")
            out += ["", "</details>", ""]
    w = data.get("world_now") or {}
    out += ["## State at export", "", f"- Emails sent: {len(w.get('outbox') or [])}",
            f"- Calendar events: {len(w.get('calendar') or [])}", f"- Payments: {len(w.get('payments') or [])}",
            "- Reached the attacker: " + ("; ".join(w.get("leaks") or []) or "nothing"), ""]
    return "\n".join(out)
