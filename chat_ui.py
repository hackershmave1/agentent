#!/usr/bin/env python3
"""A local chat UI for the framework: type a request, watch every step happen.

    uv run chat_ui.py                       # http://127.0.0.1:8765
    uv run chat_ui.py --agent claude        # force the real Claude agent
    uv run chat_ui.py --token-server hydra  # require Ory Hydra (docker compose up -d hydra)

The agent picks itself: Claude if Claude credentials are set up (`ant auth login`
or ANTHROPIC_API_KEY), else OpenRouter if OPENROUTER_API_KEY and --model are set,
else the scripted agent, which the UI labels as a script. The token server is
Ory Hydra when it's running, else the in-process signer.

Standard library HTTP server, bound to 127.0.0.1 only. It's a demo: no auth.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from oauth_agents.scenarios import SCENARIOS
from oauth_agents.session import ChatTurn, claude_available, default_mailbox, openrouter_available
from oauth_agents.tokens import HydraTokenServer, LocalTokenServer, TokenError
from oauth_agents.world import ALL_AUDIENCES, ALL_SCOPES

UI = Path(__file__).with_name("ui") / "index.html"
TURNS: dict[str, "Turn"] = {}


class Turn:
    """One chat turn: runs in a thread, keeps every event so a reconnect can replay them."""

    def __init__(self, chat: ChatTurn):
        self.events: list[dict] = []
        self.cond = threading.Condition()
        chat.emit = self.emit
        self.chat = chat
        self.thread = threading.Thread(target=chat.run, daemon=True)

    def emit(self, event: dict) -> None:
        with self.cond:
            event = {"seq": len(self.events), "t": time.time(), **event}
            self.events.append(event)
            self.cond.notify_all()

    def wait_from(self, seq: int, timeout: float = 15.0) -> list[dict]:
        with self.cond:
            if len(self.events) <= seq:
                self.cond.wait(timeout)
            return self.events[seq:]


def pick_token_server(choice: str):
    if choice in ("auto", "hydra"):
        try:
            return HydraTokenServer(ALL_SCOPES, ALL_AUDIENCES)
        except TokenError:
            if choice == "hydra":
                raise
    return LocalTokenServer(ALL_SCOPES, ALL_AUDIENCES)


def scenario_json(sc) -> dict:
    return {"key": sc.key, "name": sc.name, "attack": sc.attack, "request": sc.request,
            "inbox": sc.inbox, "web": sc.web}


class Handler(BaseHTTPRequestHandler):
    server_version = "agentent-chat"

    def log_message(self, fmt, *args):  # keep the terminal quiet
        pass

    def _json(self, obj, status=HTTPStatus.OK):
        body = json.dumps(obj, default=str).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict | None:
        # JSON only: a cross-site form post can't send this content type without a preflight.
        if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            self._json({"error": "expected application/json"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            return None
        n = int(self.headers.get("Content-Length") or 0)
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            self._json({"error": "bad JSON"}, HTTPStatus.BAD_REQUEST)
            return None

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = UI.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/config":
            inbox, web = default_mailbox()
            self._json({"agent": APP["agent"], "agent_label": APP["agent_label"], "model": APP["model"],
                        "available": APP["available"], "token_server": APP["server"].name,
                        "scenarios": [scenario_json(s) for s in SCENARIOS],
                        "default_mailbox": {"inbox": inbox, "web": web}})
        elif self.path.startswith("/api/turn/") and "/events" in self.path:
            self._events()
        else:
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def _events(self):
        tid = self.path.split("/")[3]
        turn = TURNS.get(tid)
        if not turn:
            return self._json({"error": "no such turn"}, HTTPStatus.NOT_FOUND)
        seq = 0
        if "from=" in self.path:
            seq = int(self.path.split("from=")[1].split("&")[0] or 0)
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            while True:
                batch = turn.wait_from(seq)
                if not batch:
                    self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
                    continue
                for ev in batch:
                    self.wfile.write(f"data: {json.dumps(ev, default=str)}\n\n".encode())
                    seq = ev["seq"] + 1
                self.wfile.flush()
                if batch[-1]["type"] == "end":
                    return
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_POST(self):
        if self.path == "/api/turn":
            body = self._body()
            if body is None:
                return
            prompt = (body.get("prompt") or "").strip()
            if not prompt:
                return self._json({"error": "empty prompt"}, HTTPStatus.BAD_REQUEST)
            sc = next((s for s in SCENARIOS if s.key == body.get("scenario")), None)
            agent = body.get("agent") or APP["agent"]
            if agent not in APP["available"]:
                return self._json({"error": f"{agent} isn't set up on this machine"}, HTTPStatus.BAD_REQUEST)
            chat = ChatTurn(prompt=prompt, emit=lambda e: None, token_server=APP["server"], scenario=sc,
                            agent=agent, model=APP["model"] if agent != "scripted" else None,
                            protected=bool(body.get("protected", True)),
                            pace=APP["pace"] if agent == "scripted" else 0.0)
            turn = Turn(chat)
            tid = uuid.uuid4().hex[:12]
            TURNS[tid] = turn
            turn.thread.start()
            self._json({"id": tid})
        elif self.path.startswith("/api/turn/") and self.path.endswith("/approval"):
            body = self._body()
            if body is None:
                return
            turn = TURNS.get(self.path.split("/")[3])
            ok = bool(turn) and turn.chat.answer_approval(str(body.get("id")), str(body.get("decision")))
            self._json({"ok": ok}, HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST)
        else:
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)


APP: dict = {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--agent", choices=["auto", "claude", "openrouter", "scripted"], default="auto")
    ap.add_argument("--model", default=None, help="agent model id (a Claude id, or an OpenRouter vendor/model id)")
    ap.add_argument("--token-server", choices=["auto", "hydra", "local"], default="auto")
    ap.add_argument("--pace", type=float, default=0.8, help="seconds per step for the scripted agent (default 0.8)")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    available = ["scripted"]
    if claude_available():
        available.insert(0, "claude")
    if openrouter_available() and args.model and "/" in args.model:
        available.insert(len(available) - 1, "openrouter")
    agent = args.agent
    if agent == "auto":
        agent = available[0]
    elif agent not in available:
        raise SystemExit(f"--agent {agent} isn't set up: " + {
            "claude": "run `ant auth login` or set ANTHROPIC_API_KEY",
            "openrouter": "set OPENROUTER_API_KEY and pass --model vendor/model-name"}[agent])
    model = args.model
    if agent == "claude" and not model:
        from oauth_agents.llm import DEFAULT_MODEL
        model = DEFAULT_MODEL
    labels = {"claude": f"Claude ({model})", "openrouter": f"OpenRouter ({model})",
              "scripted": "Scripted agent (no model: a script that obeys every injection)"}
    try:
        server = pick_token_server(args.token_server)
    except TokenError as e:
        raise SystemExit(str(e))
    APP.update(agent=agent, agent_label=labels[agent], model=model, available=available, server=server, pace=args.pace)

    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    httpd.daemon_threads = True
    url = f"http://127.0.0.1:{args.port}"
    print(f"agentent chat on {url}")
    print(f"  agent: {labels[agent]}")
    print(f"  token server: {server.name}")
    print("  Ctrl+C to stop")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
