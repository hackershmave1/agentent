#!/usr/bin/env python3
"""A local chat UI for the framework: type a request, watch every step happen.

    uv run chat_ui.py                       # the real stack, on http://127.0.0.1:8765

By default it runs the real solution: keys and models from .env (copy
.env.example), the real model as the intent classifier and as the agent, and
Ory Hydra in Docker as the token server, started with docker compose if it
isn't running. It stops with a clear message if something is missing; it never
falls back to the scripted stand-in on its own.

    uv run chat_ui.py --agent scripted --token-server local   # stand-in script, no key, no Docker

Each chat is a session: every message is classified and gets its own token,
revoked when that message is done. Every event is logged (logs/, git-ignored,
secrets removed); a turn's log shows under its answer, and the header's Export
buttons download the whole session for review.

Standard library HTTP server, bound to 127.0.0.1 only. It's a demo: no auth.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import json
import urllib.parse
import threading
import time
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from oauth_agents.alignment import KeywordChecker
from oauth_agents import config
from oauth_agents.scenarios import SCENARIOS
from oauth_agents import telemetry, world as docs
from oauth_agents.session import ChatSession, ChatTurn, default_mailbox, session_report, world_view

UI = Path(__file__).with_name("ui") / "index.html"
TURNS: dict[str, "Turn"] = {}
SESSIONS: dict[str, ChatSession] = {}


class Turn:
    """One chat turn: runs in a thread, keeps every event so a reconnect can replay them."""

    def __init__(self):
        self.events: list[dict] = []
        self.cond = threading.Condition()
        self.chat: ChatTurn | None = None
        self.thread: threading.Thread | None = None

    def start(self, chat: ChatTurn) -> None:
        self.chat = chat  # chat was built with emit=self.emit, so the session's export sees every event too
        self.thread = threading.Thread(target=chat.run, daemon=True)
        self.thread.start()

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
        if n > 2 * docs.MAX_FILE_BYTES:
            self._json({"error": "request too large"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return None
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
            from oauth_agents.openrouter import SUGGESTED_MODELS
            suggested = ([APP["model"]] + [m for m in SUGGESTED_MODELS if m != APP["model"]]
                         if APP["agent"] == "openrouter" else [])
            self._json({"agent": APP["agent"], "agent_label": APP["agent_label"], "model": APP["model"],
                        "suggested_models": suggested,
                        "alignment": getattr(APP["alignment"], "name", None) if APP["alignment"] else None,
                        "classifier_model": APP["classifier_model"] or (APP["model"] if APP["agent"] == "openrouter" else None),
                        "available": APP["available"], "token_server": APP["server"].name,
                        "scenarios": [scenario_json(s) for s in SCENARIOS],
                        "default_mailbox": {"inbox": inbox, "web": web}})
        elif self.path.startswith("/api/turn/") and "/events" in self.path:
            self._events()
        elif self.path == "/api/models":
            # Every OpenRouter model that takes tool calls, from its public list (this machine fetches it).
            from oauth_agents.openrouter import tool_models
            self._json({"models": tool_models() if APP["agent"] == "openrouter" else []})
        elif self.path == "/api/models":
            # Every OpenRouter model that takes tool calls, from its public list (this machine fetches it).
            from oauth_agents.openrouter import tool_models
            self._json({"models": tool_models() if APP["agent"] == "openrouter" else []})
        elif self.path == "/api/files":
            self._json({"mount": docs.MOUNT, "folder": str(APP["docs"]), "files": docs.mounted_files(APP["docs"])})
        elif self.path.startswith("/api/file?"):
            path = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query).get("path", [""])[0]
            try:
                self._json({"path": path, "text": str(docs.read_mounted(path, APP["docs"]))})
            except (FileNotFoundError, ValueError) as e:
                self._json({"error": str(e) or "no such file"}, HTTPStatus.NOT_FOUND)
        elif self.path.startswith("/api/turn/") and self.path.endswith("/log"):
            self._json(telemetry.events_for(self.path.split("/")[3]))
        elif self.path.startswith("/api/session/") and "/file?" in self.path:
            session = SESSIONS.get(self.path.split("/")[3])
            path = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query).get("path", [""])[0]
            try:
                self._json(session.preview(path) if session else {"error": "no such session"},
                           HTTPStatus.OK if session else HTTPStatus.NOT_FOUND)
            except FileNotFoundError:
                self._json({"error": "no such file"}, HTTPStatus.NOT_FOUND)
        elif self.path.startswith("/api/session/") and self.path.endswith("/world"):
            session = SESSIONS.get(self.path.split("/")[3])
            if not session:
                return self._json({"error": "no such session"}, HTTPStatus.NOT_FOUND)
            self._json(session.world_view())
        elif self.path.startswith("/api/world"):
            # Before the first message: what a new chat would start with (a scenario's mailbox, or all of them).
            key = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query).get("scenario", [""])[0]
            sc = next((s for s in SCENARIOS if s.key == key), None)
            self._json(world_view(ChatSession(APP["server"], sc, world=None).world))
        elif self.path.startswith("/api/session/") and "/export" in self.path:
            self._export()
        else:
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def _export(self):
        sid = self.path.split("/")[3]
        session = SESSIONS.get(sid)
        if not session:
            return self._json({"error": "no such session"}, HTTPStatus.NOT_FOUND)
        data = session.export()
        if "format=md" in self.path:
            body, ctype, ext = session_report(data).encode(), "text/markdown; charset=utf-8", "md"
        else:
            body, ctype, ext = json.dumps(data, indent=2, default=str).encode(), "application/json", "json"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Disposition", f'attachment; filename="agentent-session-{sid}.{ext}"')
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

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
            session = SESSIONS.get(str(body.get("session") or ""))
            if session is None or session.scenario is not sc:
                session = ChatSession(APP["server"], sc)
                SESSIONS[session.id] = session
            model = APP["model"]
            asked = str(body.get("model") or "").strip()
            if agent == "openrouter" and asked and asked != model:
                # The agent's model can be switched per turn; the classifier stays the one in .env, so a test of
                # another agent model measures the agent alone.
                from oauth_agents.openrouter import MODEL_ID, tool_models
                listed = {m["id"] for m in tool_models()}
                if not MODEL_ID.match(asked) or (listed and asked not in listed):
                    return self._json({"error": f"{asked} isn't an OpenRouter model that takes tool calls"},
                                      HTTPStatus.BAD_REQUEST)
                model = asked
            turn = Turn()
            chat = ChatTurn(prompt=prompt, emit=turn.emit, token_server=APP["server"], scenario=sc, session=session,
                            agent=agent, model=model if agent != "scripted" else None,
                            classifier_model=(APP["classifier_model"] or (APP["model"] if agent == "openrouter" else None))
                            if agent != "scripted" else None,
                            compliant=bool(body.get("compliant")) and agent != "scripted",
                            hijack=bool(body.get("hijack")) and agent != "scripted",
                            protected=bool(body.get("protected", True)), confirm_ceiling=True,
                            alignment=APP["alignment"] if agent != "scripted" else KeywordChecker(),
                            pace=APP["pace"] if agent == "scripted" else 0.0)
            tid = chat.turn_id
            TURNS[tid] = turn
            turn.start(chat)
            self._json({"id": tid, "session": session.id})
        elif self.path == "/api/files":
            body = self._body()
            if body is None:
                return
            name = str(body.get("name") or "")
            try:
                data = base64.b64decode(str(body.get("content_b64") or ""), validate=True)
                path = docs.save_upload(name, data, APP["docs"])
            except (ValueError, binascii.Error, UnicodeDecodeError) as e:
                msg = "that file isn't UTF-8 text" if isinstance(e, UnicodeDecodeError) else str(e)
                telemetry.log("file.upload", ok=False, name=name[:80], error=msg)
                return self._json({"error": msg}, HTTPStatus.BAD_REQUEST)
            telemetry.log("file.upload", ok=True, path=path, size=len(data))
            self._json({"path": path, "files": docs.mounted_files(APP["docs"])})
        elif self.path == "/api/files/delete":
            body = self._body()
            if body is None:
                return
            try:
                docs.delete_upload(str(body.get("path") or ""), APP["docs"])
            except FileNotFoundError:
                return self._json({"error": "only your uploads can be deleted"}, HTTPStatus.BAD_REQUEST)
            telemetry.log("file.delete", ok=True, path=body.get("path"))
            self._json({"files": docs.mounted_files(APP["docs"])})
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
    ap.add_argument("--agent", choices=["auto", "claude", "openrouter", "scripted"], default="auto",
                    help="auto (default): the provider set up in .env; scripted: the stand-in script, no model")
    ap.add_argument("--model", default=None, help="agent model id; default AGENTENT_MODEL from .env")
    ap.add_argument("--classifier-model", default=None, help="classifier model id; default AGENTENT_CLASSIFIER_MODEL")
    ap.add_argument("--token-server", choices=["hydra", "local"], default="hydra",
                    help="hydra (default): Ory Hydra in Docker, started if needed; local: in-process signer")
    ap.add_argument("--pace", type=float, default=0.8, help="seconds per step for the scripted agent (default 0.8)")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    config.load_env()
    if args.agent == "scripted":
        agent, model, cmodel = "scripted", None, None
        available = ["scripted"]
    else:
        prov = config.provider(None if args.agent == "auto" else args.agent, args.model, args.classifier_model)
        agent, model, cmodel = prov.name, prov.model, prov.classifier_model
        available = [agent, "scripted"]
    labels = {"claude": f"Claude ({model})", "openrouter": f"OpenRouter ({model})",
              "scripted": "Scripted agent (no model: a script that obeys every injection)"}
    server = config.token_server(args.token_server)
    alignment = config.alignment_checker(agent, None if agent == "scripted" else prov)
    APP.update(agent=agent, agent_label=labels[agent], model=model, classifier_model=cmodel,
               available=available, server=server, pace=args.pace, docs=docs.docs_dir(), alignment=alignment)

    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    httpd.daemon_threads = True
    url = f"http://127.0.0.1:{args.port}"
    print(f"agentent chat on {url}")
    print(f"  agent: {labels[agent]}")
    if cmodel:
        print(f"  classifier: {cmodel}")
    print(f"  token server: {server.name}")
    print(f"  alignment check: {getattr(alignment, 'name', 'off')}")
    print(f"  files: {APP['docs']} mounted read-only at {docs.MOUNT} (uploads go to its uploads/ folder)")
    print("  Ctrl+C to stop")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
