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
import threading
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


_local = threading.local()  # per turn thread: who to tell when a call waits, and how long it may wait


def set_wait_hook(hook: Callable[[float, str], None] | None) -> None:
    """Called with (seconds, why) before the transport waits out OpenRouter's Retry-After (the chat shows it)."""
    _local.hook = hook


def max_wait_s() -> float:
    """The longest the transport waits before a retry: AGENTENT_RETRY_MAX_S, 10 seconds by default. When OpenRouter
    asks for longer, the app waits this long, tries once more, and if it's still refused says how long OpenRouter
    asked for, so a turn never sits for minutes."""
    return float(os.environ.get("AGENTENT_RETRY_MAX_S") or 10)


def _retry_after(e: urllib.error.HTTPError, detail: dict) -> float | None:
    """Retry-After from the response's header, or from the error body's metadata (OpenRouter puts it there too)."""
    raw = (e.headers.get("Retry-After") if e.headers else None) or (
        ((detail.get("error") or {}).get("metadata") or {}).get("headers") or {}).get("Retry-After")
    try:
        return max(0.0, float(raw)) if raw is not None else None
    except (TypeError, ValueError):
        return None


def refusal_text(code: int, reason: str, waited: float, asked: float | None = None) -> str:
    """OpenRouter's 402 and 429 in plain words: what it means for this run, and what to do.

    waited: how long the app waited before its last try (0 if it didn't); asked: the Retry-After OpenRouter gave."""
    longer = (f" OpenRouter asked for a {round(asked)}-second wait; the app waits at most {round(waited)} seconds "
              "(AGENTENT_RETRY_MAX_S), then tried once more." if waited and asked and asked > waited else
              " The app waited the time OpenRouter asked for and tried again, and it was refused again." if waited
              else "")
    if code == 402 and reason == "in_flight_budget_exhausted":
        return ("OpenRouter refused the call: while requests run, it holds back their largest possible cost from "
                "your credit balance, and the balance doesn't cover another one right now (HTTP 402)." + longer
                + " Send it again in a couple of minutes, or add credits in your OpenRouter settings, which raises "
                "the limit. A smaller AGENTENT_MAX_TOKENS in .env also holds back less per call.")
    if code == 402:
        return ("OpenRouter refused the call: your credit balance is too low for it (HTTP 402). Add credits in your "
                "OpenRouter settings, or pick a cheaper model.")
    return ("OpenRouter is limiting how many requests this key may send (HTTP 429)." + longer + " Try again in a minute.")


def http_transport(path: str, body: dict) -> dict:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise OpenRouterError("OPENROUTER_API_KEY is not set")
    req = urllib.request.Request(
        API + path, data=json.dumps(body).encode(), method="POST",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                 "X-Title": "agentent OAuth-for-agents demo"})
    waited, asked = 0.0, None
    for attempt in range(3):  # a dropped connection or a busy provider gets two more tries
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            text = e.read().decode(errors="replace")
            try:
                detail = json.loads(text)
            except ValueError:
                detail = {}
            if e.code in (402, 429):
                # 402 with a Retry-After is OpenRouter's in-flight budget: wait it out and try again. 402 without
                # one is an empty balance, which waiting doesn't fix. 429 is a rate limit.
                reason = str(((detail.get("error") or {}).get("metadata") or {}).get("reason") or "")
                asked = _retry_after(e, detail)
                if asked is None and e.code == 429:
                    asked = 2.0 * (attempt + 1)
                # A 402 gets one retry, a 429 two; never a wait longer than the cap, even when OpenRouter asks for one.
                if asked is None or attempt == 2 or (e.code == 402 and waited):
                    raise OpenRouterError(refusal_text(e.code, reason, waited, asked) + f" Details: {text[:300]}") from e
                wait = min(asked, max_wait_s())
                telemetry.log("model.wait", status=e.code, reason=reason or None, seconds=wait)
                hook = getattr(_local, "hook", None)
                if hook:
                    hook(wait, "too many requests running at once for your OpenRouter credits"
                         if e.code == 402 else "OpenRouter is rate limiting this key")
                waited = wait
                time.sleep(wait)
                continue
            if e.code in (502, 503, 504) and attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            raise OpenRouterError(f"OpenRouter returned HTTP {e.code}: {text[:500]}") from e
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
        # max_tokens is also what OpenRouter holds back from your credits while the call runs.
        body = {"model": self.model, "messages": messages, "max_tokens": int(os.environ.get("AGENTENT_MAX_TOKENS") or 8000),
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
