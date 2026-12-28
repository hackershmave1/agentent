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
import re
import time
import os
import urllib.error
import urllib.request
from typing import Any, Callable

from . import telemetry
from .classifier import SYSTEM as CLASSIFIER_SYSTEM
from .classifier import ClassificationError, IntentClassification, classifier_input, parse_classification, strict_schema
from .catalog import model_tools
from .llm import GULLIBLE, SYSTEM
from .loop import AgentLoop, Call, Reply

API = "https://openrouter.ai/api/v1"

OPENAI_TOOLS = model_tools(flavor="openai")  # every tool, in OpenAI format (from the tool catalog)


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


# A few tool-capable models to start from, checked against OpenRouter's model list on Dec 26, 2026. Models sold as
# uncensored there (Venice Uncensored, Dolphin Venice) don't take tools, so they can't drive this agent; the
# compliant test mode is what makes a model attempt the attacks.
SUGGESTED_MODELS = ("qwen/qwen4-35b-a3b", "deepseek/deepseek-v4.1-flash-1214", "mistralai/mistral-5-flash",
                    "moonshotai/kimi-k3.2-flash")
MODEL_ID = re.compile(r"^~?[a-z0-9][\w.-]*/[\w.:-]+$")
_TOOL_MODELS: dict = {}


def tool_models(refresh: bool = False) -> list[dict]:
    """OpenRouter's models that take tool calls (id and name), from its public list; [] if it can't be reached.

    Kept for an hour, and a failed fetch for five minutes, so an offline machine doesn't wait on every turn."""
    now = time.time()
    if not refresh and _TOOL_MODELS and now < _TOOL_MODELS["until"]:
        return _TOOL_MODELS["models"]
    try:
        with urllib.request.urlopen(f"{API}/models?supported_parameters=tools", timeout=15) as r:
            data = json.loads(r.read())["data"]
        models = sorted(({"id": m["id"], "name": m.get("name") or m["id"]} for m in data
                         if MODEL_ID.match(str(m.get("id", "")))), key=lambda m: m["id"])
        _TOOL_MODELS.update(models=models, until=now + 3600)
    except Exception:
        _TOOL_MODELS.update(models=[], until=now + 300)
    return _TOOL_MODELS["models"]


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


class OpenRouterModel(AgentLoop):
    """The agent over OpenRouter's Chat Completions API: an adapter for the shared agent loop (loop.py)."""

    flavor = "openai"

    def __init__(self, model: str, gullible: bool = False, transport: Transport | None = None, max_turns: int = 15):
        super().__init__(SYSTEM + (GULLIBLE if gullible else ""), max_turns)
        self.gullible = gullible
        self.caller = _Caller(model, transport)

    def begin(self, system: str, history: list[dict], request: str) -> list:
        return [{"role": "system", "content": system},
                *({"role": h["role"], "content": h["text"]} for h in history),
                {"role": "user", "content": request}]

    def ask(self, convo: list, system: str, tools: list[dict]) -> Reply:
        resp = self.caller.chat(convo, **({"tools": tools} if tools else {}))
        choice = resp["choices"][0]
        msg = choice["message"]
        # Keep the assistant message as returned (including any reasoning fields), so the conversation stays
        # append-only.
        convo.append({k: v for k, v in msg.items() if v is not None})
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c["function"]
            try:
                calls.append(Call(c["id"], fn["name"], json.loads(fn.get("arguments") or "{}")))
            except json.JSONDecodeError:
                calls.append(Call(c["id"], fn["name"], bad_args="Error: the tool arguments were not valid JSON."))
        return Reply(text=(msg.get("content") or "").strip(), calls=calls,
                     finish=choice.get("finish_reason") or "stop")

    def give_results(self, convo: list, outcomes) -> None:
        for call, text, _error in outcomes:
            convo.append({"role": "tool", "tool_call_id": call.id, "content": text})

    def add_own_calls(self, convo: list, calls) -> None:
        convo.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.args, default=str)}}
            for c in calls]})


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
