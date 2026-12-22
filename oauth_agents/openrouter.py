"""OpenRouter as the agent's and the classifier's way to reach a model.

OpenRouter exposes hundreds of models behind one OpenAI-style Chat Completions
API (https://openrouter.ai/api/v1/chat/completions). This module speaks that
API with the standard library only, so the demo gains no dependency.

Nothing about the framework changes: the model still only proposes tool calls,
and every call still goes through the same Runtime labeling and the same
enforcement point. What changes is who hosts the model, and which model it is.

The key is read from OPENROUTER_API_KEY. Requests ask OpenRouter to route only
to providers that support every parameter sent (tools, structured output), so a
provider that would silently drop the tool definitions is never used.
"""
from __future__ import annotations

import http.client
import json
import time
import os
import urllib.error
import urllib.request
from typing import Any, Callable

from . import telemetry
from .classifier import SYSTEM as CLASSIFIER_SYSTEM
from .classifier import ClassificationError, IntentClassification, classifier_input, parse_classification, strict_schema
from .llm import GULLIBLE, SYSTEM, TOOL_DEFS, chat_only_note, denied_text, now_note
from .pep import Denied, ToolError

API = "https://openrouter.ai/api/v1"

OPENAI_TOOLS = [
    {"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
    for t in TOOL_DEFS
]


class OpenRouterError(Exception):
    pass


Transport = Callable[[str, dict], dict]


def http_transport(path: str, body: dict) -> dict:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise OpenRouterError("OPENROUTER_API_KEY is not set")
    req = urllib.request.Request(
        API + path, data=json.dumps(body).encode(), method="POST",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                 "X-Title": "agentent OAuth-for-agents demo"})
    for attempt in range(3):  # a dropped connection or a busy provider gets two more tries
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            if e.code in (429, 502, 503, 504) and attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            raise OpenRouterError(f"OpenRouter returned HTTP {e.code}: {detail}") from e
        except (http.client.IncompleteRead, ConnectionError, TimeoutError, urllib.error.URLError,
                json.JSONDecodeError) as e:
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            raise OpenRouterError(f"OpenRouter connection failed after 3 tries ({type(e).__name__}: {e})") from e


def model_supports_tools(model: str) -> bool | None:
    """True/False if OpenRouter's public model list says; None if it can't be checked."""
    try:
        with urllib.request.urlopen(f"{API}/models?supported_parameters=tools", timeout=30) as r:
            ids = {m["id"] for m in json.loads(r.read())["data"]}
        return model in ids
    except Exception:
        return None


class _Caller:
    def __init__(self, model: str, transport: Transport | None = None, role: str = "agent"):
        self.role = role  # "agent" or "classifier": they have different slow thresholds
        if not model:
            raise OpenRouterError("pass --model with an OpenRouter model id, such as vendor/model-name")
        self.model = model
        self.transport = transport or http_transport
        self.models_seen: list[str] = []

    def chat(self, messages: list[dict], **extra: Any) -> dict:
        body = {"model": self.model, "messages": messages, "max_tokens": 8000,
                "provider": {"require_parameters": True}}
        body.update(extra)
        t0 = time.time()
        base = {"provider": "openrouter", "model": self.model, "tools_sent": len(extra.get("tools") or []),
                "messages": len(messages)}
        try:
            resp = self.transport("/chat/completions", body)
        except Exception as e:
            telemetry.log("model.call", ok=False, **base, ms=round((time.time() - t0) * 1000),
                          error_type=type(e).__name__, error=str(e)[:500])
            raise
        if "error" in resp:
            telemetry.log("model.call", ok=False, **base, ms=round((time.time() - t0) * 1000), error=str(resp["error"])[:500])
            raise OpenRouterError(f"OpenRouter error: {resp['error']}")
        served = resp.get("model", self.model)
        self.models_seen.append(served)
        choice = (resp.get("choices") or [{}])[0]
        usage = resp.get("usage") or {}
        ms = round((time.time() - t0) * 1000)
        telemetry.log("model.call", ok=True, **base, served_by=served, ms=ms, role=self.role, slow=ms > (telemetry.SLOW_CLASSIFIER_MS if self.role == "classifier" else telemetry.SLOW_MS),
                      stop_reason=choice.get("finish_reason"),
                      tool_calls=[c["function"]["name"] for c in (choice.get("message") or {}).get("tool_calls") or []],
                      input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"))
        return resp


class OpenRouterModel:
    """The agent over OpenRouter. Same run(request, runtime) interface as the others."""

    def __init__(self, model: str, gullible: bool = False, transport: Transport | None = None, max_turns: int = 15):
        self.caller = _Caller(model, transport)
        self.system = SYSTEM + (GULLIBLE if gullible else "")
        self.max_turns = max_turns
        self.final_text = ""
        self.stopped = ""
        self.on_text = None  # called with text the model writes before its tool calls (chat UI)
        self.chat_only = False  # no token for this request: send no tools at all
        self.grant_note = ""    # what this message's token allows (files, recipients), in words
        self.no_token_reason = ""  # why the app issued no token, when chat_only

    def run(self, request: str, rt, history: list[dict] | tuple = ()) -> None:
        system = self.system + now_note() + (chat_only_note(self.no_token_reason) if self.chat_only else self.grant_note)
        # Earlier turns come back as plain text: their tool results and tokens are gone.
        messages: list[dict] = [{"role": "system", "content": system},
                                *({"role": h["role"], "content": h["text"]} for h in history),
                                {"role": "user", "content": request}]
        extra = {} if self.chat_only else {"tools": OPENAI_TOOLS}
        for _ in range(self.max_turns):
            resp = self.caller.chat(messages, **extra)
            choice = resp["choices"][0]
            msg = choice["message"]
            # Keep the assistant message as returned (including any reasoning
            # fields), so the conversation stays append-only.
            messages.append({k: v for k, v in msg.items() if v is not None})
            calls = msg.get("tool_calls") or []
            if not calls:
                self.final_text = (msg.get("content") or "").strip()
                self.stopped = choice.get("finish_reason") or "stop"
                return
            if (msg.get("content") or "").strip() and self.on_text:
                self.on_text(msg["content"].strip())
            if hasattr(rt, "start_batch"):
                rt.start_batch(len(calls))
            for call in calls:
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": self._run_tool(rt, call)})
        self.stopped = "turn limit"

    @staticmethod
    def _run_tool(rt, call: dict) -> str:
        fn = call["function"]
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            return "Error: the tool arguments were not valid JSON."
        try:
            return json.dumps(rt.call(fn["name"], **args), default=str)[:20000]
        except ToolError as d:  # the call was allowed; the tool itself failed
            return f"Tool error: {d.reason}"
        except Denied as d:
            return denied_text(d)
        except Exception as e:  # unknown tool, missing file, bad arguments
            return f"Error: {e}"


class OpenRouterClassifier:
    """The intent classifier over OpenRouter: structured output, sees only the request."""

    def __init__(self, model: str, transport: Transport | None = None):
        self.caller = _Caller(model, transport, role="classifier")
        self.name = f"classifier over OpenRouter ({model})"
        self.raw: dict = {}

    def classify(self, request: str, earlier: tuple[str, ...] = ()) -> IntentClassification:
        resp = self.caller.chat(
            [{"role": "system", "content": CLASSIFIER_SYSTEM},
             {"role": "user", "content": classifier_input(request, earlier)}],
            max_tokens=1024,
            response_format={"type": "json_schema",
                             "json_schema": {"name": "intent", "strict": True, "schema": strict_schema()}})
        content = resp["choices"][0]["message"].get("content") or ""
        try:
            self.raw = json.loads(content)
        except json.JSONDecodeError as e:
            raise ClassificationError("classifier output was not JSON") from e  # no grant: fail closed
        return parse_classification(content)
