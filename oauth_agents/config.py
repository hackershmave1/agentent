"""Settings from .env, and starting the real stack.

The repo's .env (git-ignored; copy .env.example) holds the keys and choices for
a real run. Values already set in your shell win over .env. Nothing here prints
or logs a key.

    AGENTENT_PROVIDER        claude or openrouter (default: whichever key is set, Claude first)
    ANTHROPIC_API_KEY        for claude
    OPENROUTER_API_KEY       for openrouter
    AGENTENT_MODEL           the agent's model (default claude-opus-5-5; required for openrouter)
    AGENTENT_CLASSIFIER_MODEL  the classifier's model (default claude-haiku-5-5; for openrouter, AGENTENT_MODEL)
    AGENTENT_CLIENT_SECRET   the app's OAuth client secret in Hydra
    HYDRA_SECRETS_SYSTEM     Hydra's own signing-key encryption secret (read by docker compose)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"

DEFAULTS = {"claude": ("claude-opus-5-5", "claude-haiku-5-5")}


class SetupError(SystemExit):
    """A message for the person running it, not a traceback."""


def load_env() -> bool:
    """Load .env into the environment without overriding anything already set."""
    from dotenv import load_dotenv
    return load_dotenv(ENV_FILE, override=False)


@dataclass
class Provider:
    name: str              # claude | openrouter
    model: str
    classifier_model: str


def provider(choice: str | None = None, model: str | None = None, classifier_model: str | None = None) -> Provider:
    """The real model to use, from arguments first, then .env. Raises SetupError if none is set up."""
    env = os.environ
    name = (choice or env.get("AGENTENT_PROVIDER") or "").strip().lower()
    if not name:
        if env.get("ANTHROPIC_API_KEY") or env.get("ANTHROPIC_AUTH_TOKEN"):
            name = "claude"
        elif env.get("OPENROUTER_API_KEY"):
            name = "openrouter"
        else:
            raise SetupError(
                "No model credentials found. Copy .env.example to .env and set ANTHROPIC_API_KEY "
                "(or OPENROUTER_API_KEY and AGENTENT_MODEL), then run again.\n"
                "To run the scripted stand-in instead, pass --agent scripted.")
    env_model = env.get("AGENTENT_MODEL") or env.get("OAUTH_POC_MODEL") or ""
    model = model or env_model
    classifier_model = classifier_model or env.get("AGENTENT_CLASSIFIER_MODEL") or env.get("OAUTH_POC_CLASSIFIER_MODEL") or ""
    if name == "claude":
        if not (env.get("ANTHROPIC_API_KEY") or env.get("ANTHROPIC_AUTH_TOKEN") or env.get("ANTHROPIC_PROFILE")):
            raise SetupError("AGENTENT_PROVIDER is claude but ANTHROPIC_API_KEY isn't set in .env.")
        return Provider("claude", model or DEFAULTS["claude"][0], classifier_model or DEFAULTS["claude"][1])
    if name == "openrouter":
        if not env.get("OPENROUTER_API_KEY"):
            raise SetupError("AGENTENT_PROVIDER is openrouter but OPENROUTER_API_KEY isn't set in .env.")
        if "/" not in model:
            raise SetupError("For OpenRouter, set AGENTENT_MODEL in .env to a model id like vendor/model-name.")
        # A --model override changes the agent only: the classifier stays the one in .env, so comparing agent
        # models measures the agent and not a different classifier too.
        return Provider("openrouter", model, classifier_model or (env_model if "/" in env_model else model))
    raise SetupError(f"AGENTENT_PROVIDER must be claude or openrouter, not {name!r}.")


def _hydra_ready(url: str) -> bool:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url + "/health/ready", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def start_hydra(wait_s: float = 60.0, say=print) -> None:
    """Start Ory Hydra with docker compose if it isn't already answering."""
    url = os.environ.get("HYDRA_PUBLIC_URL", "http://127.0.0.1:4444").rstrip("/")
    if _hydra_ready(url):
        return
    if not shutil.which("docker"):
        raise SetupError("The token server runs in Docker, and docker isn't installed or isn't on PATH. "
                         "Install Docker Desktop, or pass --token-server local to sign tokens in-process.")
    say("Starting the token server (Ory Hydra) with docker compose...")
    r = subprocess.run(["docker", "compose", "up", "-d", "hydra"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        detail = (r.stderr or r.stdout).strip().splitlines()[-1:] or [""]
        raise SetupError(f"docker compose couldn't start Hydra: {detail[0]}\nIs Docker running?")
    deadline = time.time() + wait_s
    while time.time() < deadline:
        if _hydra_ready(url):
            return
        time.sleep(1)
    raise SetupError("Hydra started but isn't answering on " + url + ". Check `docker compose logs hydra`.")


def token_server(kind: str = "hydra", say=print):
    from .tokens import HydraTokenServer, LocalTokenServer
    from .world import ALL_AUDIENCES, ALL_SCOPES
    if kind == "local":
        return LocalTokenServer(ALL_SCOPES, ALL_AUDIENCES)
    start_hydra(say=say)
    return HydraTokenServer(ALL_SCOPES, ALL_AUDIENCES)


def alignment_checker(agent: str, prov: "Provider | None" = None):
    """The alignment check for derived steps, from AGENTENT_ALIGNMENT (off | keyword | service | model).

    service (the default with a real model) talks to alignment_service.py on its
    own port, and starts it if it isn't running, the way the token server is
    started. The service gets the model from .env too.
    """
    import sys
    from .alignment import HttpChecker, checker_from_env
    checker = checker_from_env(agent, prov)
    if not isinstance(checker, HttpChecker):
        return checker
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def up() -> bool:
        try:
            with opener.open(checker.url + "/health", timeout=1) as r:
                return r.status == 200
        except Exception:
            return False

    if not up():
        args = [sys.executable, str(ROOT / "alignment_service.py")] + (["--keyword"] if agent == "scripted" else [])
        subprocess.Popen(args, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        for _ in range(40):
            if up():
                break
            time.sleep(0.25)
        else:
            raise SetupError("The alignment service didn't start on " + checker.url + ". Run `uv run alignment_service.py` "
                             "to see why, or set AGENTENT_ALIGNMENT=off in .env to run without it.")
    return checker
