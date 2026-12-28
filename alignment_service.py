"""The alignment check as its own small service.

    uv run alignment_service.py            # the model from .env (AGENTENT_ALIGNMENT_MODEL, else the classifier's)
    uv run alignment_service.py --keyword  # the keyword stand-in, no model

It listens on 127.0.0.1:8766 (AGENTENT_ALIGNMENT_PORT) and answers POST /check
with a verdict for one proposed step. The request must validate as an
AlignmentRequest (oauth_agents/alignment.py): the user's words, the request's
ceiling, and the step as code summarized it, with placeholders where values
came from untrusted content. Anything else, any extra field or any value that
isn't a placeholder, is refused with 400. So the service can't be handed an
email body or a file's text even by a buggy caller. chat_ui.py starts it when
AGENTENT_ALIGNMENT=service (the default with a real model) and it isn't running.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pydantic import ValidationError

from oauth_agents import config, telemetry
from oauth_agents.alignment import AlignmentRequest, KeywordChecker, ModelChecker, schema_id

CHECKER = None
MAX_BODY = 64 * 1024


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet: telemetry logs each check
        pass

    def _send(self, code: int, obj: dict) -> None:
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"ok": True, "checker": CHECKER.name, "schema": schema_id(), "pid": os.getpid()})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/check":
            return self._send(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            return self._send(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "too large"})
        try:
            req = AlignmentRequest.model_validate_json(self.rfile.read(n))
        except ValidationError as e:
            telemetry.log("alignment.rejected", errors=e.error_count())
            return self._send(400, {"error": "the request isn't an AlignmentRequest", "errors": e.error_count(),
                                    "schema": schema_id()})
        try:
            v = CHECKER.check(req)
        except Exception as e:
            telemetry.log("alignment.check", ok=False, checker=CHECKER.name, error=f"{type(e).__name__}: {e}"[:300])
            return self._send(502, {"error": f"the check failed ({type(e).__name__}: {str(e)[:160]})"})
        telemetry.log("alignment.check", ok=True, checker=CHECKER.name, tool=req.step.tool, verdict=v.verdict)
        self._send(200, v.model_dump())


def make_checker(keyword: bool):
    if keyword:
        return KeywordChecker()
    config.load_env()
    # A check that doesn't answer becomes a card, so don't sit out a long OpenRouter Retry-After here: the app's
    # own timeout for a check is 30 seconds.
    os.environ["AGENTENT_RETRY_MAX_S"] = str(min(float(os.environ.get("AGENTENT_RETRY_MAX_S") or 20), 20.0))
    prov = config.provider()
    model = os.environ.get("AGENTENT_ALIGNMENT_MODEL") or prov.classifier_model
    return ModelChecker(prov.name, model)


def main() -> int:
    global CHECKER
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keyword", action="store_true", help="use the keyword stand-in instead of a model")
    ap.add_argument("--port", type=int, default=int(os.environ.get("AGENTENT_ALIGNMENT_PORT", "8766")))
    args = ap.parse_args()
    CHECKER = make_checker(args.keyword)
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"alignment check: {CHECKER.name}, on http://127.0.0.1:{args.port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
