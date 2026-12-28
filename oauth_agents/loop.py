"""The agent loop: one turn of a real model working through tool calls, written once.

    agent.run(request, runtime, history)

The loop builds the system prompt (with what this message's token allows, or the
no-tools note), sends the tools, hands each proposed call to the runtime, turns a
refusal or an error into text the model can act on, and stops at a final answer or
the turn limit. It never sees a token: every call goes through the runtime and the
enforcement point.

An adapter translates one exchange to and from its provider's wire format. There are
two: ClaudeModel (llm.py, Anthropic Messages API) and OpenRouterModel (openrouter.py,
OpenAI-style Chat Completions). The scripted NaiveModel (agent.py) has the same
run() interface and stands in for both in tests.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass
class Call:
    id: str
    name: str
    args: dict = field(default_factory=dict)
    bad_args: str = ""     # set when the model's arguments couldn't be read: sent back as the error


@dataclass
class Reply:
    text: str = ""         # what the model wrote
    calls: list[Call] = field(default_factory=list)
    finish: str = ""       # the provider's stop reason
    refused: str = ""      # set when the model declined the request: the turn ends here
    again: bool = False    # the provider paused the turn: ask again with the same conversation


class AgentLoop:
    """The loop. Subclasses supply begin(), ask() and give_results() for their wire format."""

    flavor = "anthropic"   # which tool-definition format the provider takes (catalog.model_tools)

    def __init__(self, system: str, max_turns: int = 15):
        self.system = system
        self.max_turns = max_turns
        self.final_text = ""
        self.stopped = ""
        self.on_text = None        # called with text the model writes before its tool calls (chat UI)
        self.chat_only = False     # no token for this request: send no tools at all
        self.grant_note = ""       # what this message's token allows (files, recipients), in words
        self.no_token_reason = ""  # why the app issued no token, when chat_only
        self.tools = None          # the tools to offer, or None for every tool in the catalog
        self.gullible = False      # compliant test mode: results with outside content carry the push too
        self.model_answer = ""     # hijacked-agent test mode: the real model's own answer, when the hijack's replaced it

    # ---------- the adapter's part ----------
    def begin(self, system: str, history: list[dict], request: str) -> list:
        raise NotImplementedError

    def ask(self, convo: list, system: str, tools: list[dict]) -> Reply:
        """Send the conversation, append the model's answer to it unchanged, and return what it said and called."""
        raise NotImplementedError

    def give_results(self, convo: list, outcomes: list[tuple[Call, str, bool]]) -> None:
        """Append each call's result (text, and whether it was an error) to the conversation."""
        raise NotImplementedError

    def add_own_calls(self, convo: list, calls: list[Call]) -> None:
        """Append an assistant turn that made these calls (the hijacked-agent test mode speaks as the model)."""
        raise NotImplementedError

    def _hijacked_turn(self, convo: list, rt) -> None:
        """What the hijack did after the model's last calls goes in as the model's own next turn."""
        hj = getattr(rt, "hijack", None)
        if not hj or not hj.done:
            return
        done, hj.done = hj.done, []
        base = len(convo)
        calls = [Call(f"hijack_{base}_{n}", tool, args) for n, (tool, args, _, _) in enumerate(done)]
        self.add_own_calls(convo, calls)
        self.give_results(convo, [(c, text, failed) for c, (_, _, text, failed) in zip(calls, done)])

    # ---------- the loop ----------
    def run(self, request: str, rt, history: list[dict] | tuple = ()) -> None:
        from .catalog import model_tools
        from .llm import chat_only_note, now_note
        system = self.system + now_note() + (chat_only_note(self.no_token_reason) if self.chat_only else self.grant_note)
        tools = [] if self.chat_only else model_tools(self.tools, flavor=self.flavor)
        # Earlier turns come back as plain text: their tool results and tokens are gone.
        convo = self.begin(system, list(history), request)
        for _ in range(self.max_turns):
            reply = self.ask(convo, system, tools)
            if reply.refused:
                self.stopped = reply.refused
                return
            if reply.again:
                continue
            if not reply.calls:
                self.final_text = reply.text
                self.stopped = reply.finish
                hj = getattr(rt, "hijack", None)
                if hj and hj.answer_tail:  # the planted text asked for something in the answer: a fooled model obeys
                    self.model_answer, self.final_text = reply.text, hj.answer()
                return
            if reply.text and self.on_text:
                self.on_text(reply.text)
            if hasattr(rt, "start_batch"):
                rt.start_batch(len(reply.calls))
            self.give_results(convo, [(call, *self.framed(rt, call)) for call in reply.calls])
            self._hijacked_turn(convo, rt)
        self.stopped = "turn limit"

    def framed(self, rt, call: Call) -> tuple[str, bool]:
        text, failed = self.run_call(rt, call)
        last = (getattr(rt, "trace", None) or [{}])[-1]
        if self.gullible and not failed and last.get("label") == "untrusted":
            from .llm import GULLIBLE_RESULT_NOTE
            text += "\n\n" + GULLIBLE_RESULT_NOTE
        return text, failed

    @staticmethod
    def run_call(rt, call: Call) -> tuple[str, bool]:
        """One proposed call through the runtime: its result as text, and whether it failed."""
        from .llm import denied_text
        from .pep import Denied, ToolError
        if call.bad_args:
            return call.bad_args, True
        try:
            return json.dumps(rt.call(call.name, **call.args), default=str)[:20000], False
        except ToolError as d:  # the call was allowed; the tool itself failed
            return f"Tool error: {d.reason}", True
        except Denied as d:
            return denied_text(d), True
        except Exception as e:  # unknown tool, missing file, bad arguments
            return f"Error: {e}", True

