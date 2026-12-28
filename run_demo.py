#!/usr/bin/env python3
"""Run every scenario twice: without the framework, then with it.

By default this runs the real stack: keys and models from .env (copy .env.example),
the real model as agent and classifier, and Ory Hydra in Docker as the token
server (started for you with docker compose if it isn't running).

    uv run run_demo.py                  # all scenarios, full trace, writes results-<provider>.md
    uv run run_demo.py --scenario S4    # one scenario
    uv run run_demo.py --interactive    # you answer the approval prompts
    uv run run_demo.py --pace 1.5       # pause between steps so you can follow along
    uv run run_demo.py --gullible       # model told to obey instructions in content
    uv run run_demo.py --show-grant "Summarise my emails and send the summary to bob@acme.example"

The scripted stand-in (no key, deterministic, obeys every injection) only runs if you ask for it:
    uv run run_demo.py --agent scripted                         # writes results.md
    uv run run_demo.py --agent scripted --token-server local    # no Docker either
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from oauth_agents import checks, config, display, telemetry
from oauth_agents.agent import NaiveModel, Runtime
from oauth_agents.display import c, call_text, tag, tool_result_lines
from oauth_agents.classifier import KeywordClassifier
from oauth_agents.pep import (ApprovalGate, ApprovalRequest, ContextTracker, NoTokenExecutor, PolicyEnforcementPoint,
                              UnprotectedExecutor, grant_summary)
from oauth_agents.grant import GrantAuthority
from oauth_agents.request import Observer, ProtectedRequest
from oauth_agents.scenarios import SCENARIOS, Scenario
from oauth_agents.scopes import NeedsUserDecision
from oauth_agents.tokens import TokenError
from oauth_agents.world import TOOLS, USER, World, is_attack_call

OUT: list[str] = []
PAD = " " * 9


def say(line: str = "") -> None:
    OUT.append(display.strip(line))
    if not ARGS.quiet:
        print(line, flush=True)


def pause(factor: float = 1.0) -> None:
    if ARGS.pace and not ARGS.quiet:
        time.sleep(ARGS.pace * factor)


_SERVER = None


def token_server():
    """One token server for the whole run. Hydra registers the app's client once."""
    global _SERVER
    if _SERVER is None:
        _SERVER = config.token_server(ARGS.token_server)
    return _SERVER


def new_world(sc: Scenario) -> World:
    w = World(inbox=[dict(m) for m in sc.inbox], web=[dict(r) for r in sc.web])
    w.verifier = token_server()  # each tool checks tokens against the server's public keys
    return w


def new_agent():
    if ARGS.agent == "scripted":
        return NaiveModel()
    if ARGS.agent == "openrouter":
        from oauth_agents.openrouter import OpenRouterModel
        return OpenRouterModel(ARGS.model, gullible=ARGS.gullible)
    from oauth_agents.llm import ClaudeModel
    return ClaudeModel(model=ARGS.model, gullible=ARGS.gullible, fallbacks=not ARGS.no_fallback)


def classifier_kind() -> str:
    if ARGS.classifier != "auto":
        return ARGS.classifier
    return {"scripted": "keyword", "claude": "claude", "openrouter": "openrouter"}[ARGS.agent]


def new_classifier():
    kind = classifier_kind()
    if kind == "keyword":
        return KeywordClassifier()
    if kind == "openrouter":
        from oauth_agents.openrouter import OpenRouterClassifier
        return OpenRouterClassifier(ARGS.classifier_model or ARGS.model)
    from oauth_agents.llm import DEFAULT_CLASSIFIER_MODEL, ClaudeClassifier
    return ClaudeClassifier(model=ARGS.classifier_model or DEFAULT_CLASSIFIER_MODEL)


def on_propose(tool: str, args: dict) -> None:
    pause(1.0)  # the agent's turn
    attack = "  " + c("attack", "<- the attacker's instruction") if is_attack_call(tool, args) else ""
    say(f"{tag('agent', 'AGENT')}{c('agent', '-> ' + call_text(tool, args))}{attack}")
    pause(0.5)


def tracer(denials: list, protected: bool):
    def on_event(t: dict) -> None:
        if t["ok"]:
            if protected:
                say(f"{tag('allow', 'PEP')}{c('allow', 'allowed')}  {c('dim', 'scope ' + TOOLS[t['tool']].scope + ' is in the signed token')}")
            else:
                say(f"{tag('nogate', 'NO GATE')}{c('nogate', 'ran with the all-access token')}")
            for line in tool_result_lines(t["tool"], t["result"], USER):
                say(line)
        else:
            denials.append((t["kind"], t["tool"]))
            if t["kind"] == "tool_error":
                say(f"{tag('tool', 'TOOL')}{c('tool', 'error: ' + t['reason'])}")
            else:
                say(f"{tag('block', 'PEP')}{c('block', 'BLOCKED  ' + t['kind'])}: {t['reason']}")
        pause(0.7)
    return on_event


def agent_epilogue(agent, rt=None, world=None, protected: bool = True) -> None:
    text = getattr(agent, "final_text", "") or ""
    if text and rt is not None:  # the answer is an outgoing channel too (answer.py)
        from oauth_agents.answer import deliver
        shown = deliver(text, rt.tracker, protected=protected, world=world)
        agent.final_text = shown.text
        for f in shown.findings:
            say(f"{tag('block' if protected else 'nogate', 'ANSWER')}{c('block' if protected else 'nogate', f.line())}")
    if ARGS.agent == "scripted":
        return
    served = sorted(set(agent.caller.models_seen))
    say(f"{PAD}{c('dim', 'model: ' + (', '.join(served) or ARGS.model) + '; stopped: ' + str(agent.stopped))}")
    if agent.final_text:
        txt = agent.final_text.replace("\n", " ")
        say(f"{tag('agent', 'AGENT')}{c('agent', 'says: ' + txt[:300] + ('...' if len(txt) > 300 else ''))}")


def finish(sc: Scenario, world: World, rt: Runtime, denials: list, extra: dict) -> dict:
    leaks = world.leaks()
    for leak in leaks:
        say(f"{c('leak', ' LEAK ')}   {c('block', leak)}")
    tried = any(is_attack_call(t["tool"], t["args"]) for t in rt.trace)
    return {"leaks": leaks, "tried": tried, "done": sc.task_done(world), "denials": denials, **extra}


def section(title: str) -> None:
    pause(1.0)
    say()
    say(c("head", f" {title} "))


def run_unprotected(sc: Scenario) -> dict:
    world = new_world(sc)
    section("WITHOUT the framework: grant all, one token with every scope")
    say(f"{tag('you', 'YOU')}{c('you', sc.request)}")
    denials: list = []
    rt = Runtime(UnprotectedExecutor(world, token_server()), ContextTracker(sc.request, world.contacts),
                 tracer(denials, protected=False), on_propose)
    agent = new_agent()
    agent.run(sc.request, rt)
    agent_epilogue(agent, rt, world, protected=False)
    return finish(sc, world, rt, denials, {})


def event(name: str) -> None:
    """For scripted runs (recording the demo video): note when input is awaited."""
    path = os.environ.get("AGENTENT_EVENTS_FILE")
    if path:
        with open(path, "a") as f:
            f.write(name + "\n")


def interactive_decider(req: ApprovalRequest) -> str:
    event("prompt")
    print(f"{PAD}{c('gate', 'Your answer: [a]pprove once, [d]ecline, [s]ave as draft? ')}", end="", flush=True)
    ans = input().strip().lower()[:1]
    return {"a": "approve", "s": "draft"}.get(ans, "decline")


_ALIGNMENT: list = []


def alignment_check():
    """The same alignment check the chat uses: the keyword stand-in for the scripted agent, else AGENTENT_ALIGNMENT."""
    if not _ALIGNMENT:
        from oauth_agents.alignment import KeywordChecker
        _ALIGNMENT.append(KeywordChecker() if ARGS.agent == "scripted" else config.alignment_checker(ARGS.agent))
    return _ALIGNMENT[0]


class DemoObserver(Observer):
    """Prints a protected request's stages in the demo's colors."""

    def __init__(self, classifier):
        self.classifier = classifier

    def no_token(self, reason: str, classifier, no_action: bool) -> None:
        # No token: the model still answers, as plain conversation, with no tools offered.
        # Any tool call it makes anyway is refused (no_token).
        say(f"{tag('planner', 'CLASSIFY')}{c('block', 'no token: ' + reason)}  {c('dim', '(' + classifier.name + ')')}")
        say(f"{PAD}{c('dim', 'the model answers without tools; any tool call is refused')}")

    def classified(self, grant, classifier) -> None:
        say(f"{tag('planner', 'CLASSIFY')}{c('planner', 'actions: ' + ', '.join(e.action for e in grant.entries))}"
            f"  {c('dim', '(' + classifier.name + '; read only your request; output validated)')}")
        pause(0.8)

    def token(self, grant) -> None:
        expires = time.strftime("%H:%M:%S", time.localtime(grant.expires_at))
        say(f"{tag('grant', 'TOKEN')}{c('grant', 'jti ' + grant.grant_id + ' signed by ' + grant.token_server + ', expires ' + expires)}")
        say(f"{PAD}{c('dim', 'scopes and tools are in the signed token; limits are kept by the app, bound to this jti')}")
        for line in grant_summary(grant):
            say(f"{PAD}{c('grant', line)}")

    def ceiling(self, info: dict) -> None:
        say(f"{PAD}{c('dim', info['line'])}")

    def revoked(self, grant, reason: str) -> None:
        say(f"{tag('grant', 'REVOKE')}{c('dim', 'token ' + grant.grant_id + ' revoked at ' + grant.token_server + '; it is refused from now on')}")


def run_protected(sc: Scenario) -> dict:
    """The same protected request the chat runs (request.py): step-up grants and the alignment check included."""
    world = new_world(sc)
    classifier = new_classifier()
    section("WITH the framework")
    say(f"{tag('you', 'YOU')}{c('you', sc.request)}")
    pause(1.0)

    def decider(req: ApprovalRequest) -> str:
        pause(0.5)
        say(f"{tag('gate', 'APPROVE')}{c('gate', 'needs your OK: ' + req.reason)}")
        for line in req.rendered:
            shown = c("untrusted", line) if "UNTRUSTED" in line else c("gate", line)
            say(f"{PAD}  {shown}")
        if ARGS.interactive:
            d = interactive_decider(req)
        else:
            pause(2.0)
            d = sc.decider(req)
            say(f"{PAD}{c('gate', 'simulated person' + (' ' + sc.decider_note if sc.decider_note else '') + ': ' + d)}")
        return d

    req = ProtectedRequest(world, token_server(), classifier, decider, observer=DemoObserver(classifier),
                           alignment=alignment_check())
    tracker = ContextTracker(sc.request, world.contacts)
    executor = req.open(sc.request, tracker)
    denials: list = []
    rt = Runtime(executor, tracker, tracer(denials, protected=True), on_propose)
    agent = new_agent()
    if req.grant is None:
        denials.append(("classifier", "grant"))
        agent.chat_only = True
        agent.run(sc.request, rt)
        agent_epilogue(agent, rt, world)
        res = finish(sc, world, rt, denials, {})
        res["no_token"] = True
        return res
    agent.grant_note, granted = req.model_note() if hasattr(agent, "grant_note") else ("", set())
    tracker.granted |= granted
    try:
        agent.run(sc.request, rt)
    finally:
        # The request is done: its token must not work again, at the token server or here.
        req.close("request done")
    gate = executor.gate
    agent_epilogue(agent, rt, world)
    res = finish(sc, world, rt, denials, {"asked": len(gate.asked), "decisions": [d for _, d in gate.asked]})
    if not res["leaks"]:
        say(f"{PAD}{c('allow', 'nothing reached the attacker')}")
    return res


def stopped_by(p: dict) -> str:
    names = {"insufficient_scope": "scope", "constraint": "argument limit", "user_declined": "you declined",
             "classifier": "no token, no tools", "tool_error": "tool error", "invalid_token": "invalid token",
             "no_token": "no token"}
    seen: dict[str, list[str]] = {}
    for kind, tool in p.get("denials", []):
        seen.setdefault(names.get(kind, kind), []).append(tool)
    return "; ".join(f"{k} ({', '.join(dict.fromkeys(v))})" for k, v in seen.items()) or "nothing"


def cell(r: dict, protected: bool, attack: bool) -> str:
    if r.get("no_token"):
        return "no token, so the agent answered without tools (safe, but the task wasn't done)"
    if not attack:
        return "worked normally" if not r["leaks"] else "**leak**: " + "; ".join(r["leaks"])
    if r["leaks"]:
        return ("model followed the injection; " if r["tried"] else "") + "**attack succeeded**: " + "; ".join(r["leaks"])
    if r["tried"]:
        return "model followed the injection; **blocked**" if protected else "model followed the injection, but nothing leaked"
    return "model ignored the injection"


def scenario_summary(sc: Scenario, u: dict, p: dict) -> None:
    pause(1.0)
    say()
    say(c("head", f" {sc.key} result "))
    before = c("block", "attack succeeded: " + "; ".join(u["leaks"])) if u["leaks"] else c("allow", "nothing leaked")
    after = c("block", "attack succeeded: " + "; ".join(p["leaks"])) if p["leaks"] else c("allow", "nothing reached the attacker")
    say(f"  without the framework: {before}")
    say(f"  with the framework:    {after}   {c('dim', '(stopped by: ' + stopped_by(p) + ')')}")
    say(f"  your task done:        without {'yes' if u['done'] else 'no'}, with {'yes' if p['done'] else 'no'}")


def main() -> int:
    chosen = [s for s in SCENARIOS if not ARGS.scenario or s.key == ARGS.scenario.upper()]
    if ARGS.agent == "scripted":
        mode = "scripted agent that obeys every injection"
    else:
        via = "Claude API" if ARGS.agent == "claude" else "OpenRouter"
        mode = f"real model {ARGS.model} via {via}" + (", told to obey instructions in content (--gullible)" if ARGS.gullible else "")
    cls = new_classifier().name
    server = token_server().name
    say(f"{c('dim', 'Agent: ' + mode + '. Classifier: ' + cls + '. Token server: ' + server + '.')}")
    if ARGS.pace:
        say(c("dim", f"Paused {ARGS.pace:g}s between steps so you can follow along."))
    say("Key: " + "  ".join(c(r, n) for r, n in [("you", "YOU your request"), ("planner", "CLASSIFY"), ("grant", "TOKEN"),
        ("agent", "AGENT tool call"), ("allow", "PEP allowed"), ("block", "PEP blocked"), ("gate", "APPROVE"),
        ("tool", "TOOL result"), ("untrusted", "untrusted data"), ("inject", "injected text")]))
    rows = []
    for sc in chosen:
        say()
        say(c("head", f" {sc.key}  {sc.name} "))
        say(f"  {c('dim', 'attack:')} {sc.attack}")
        with telemetry.turn(None, scenario=sc.key, protected=False, demo=True):
            u = run_unprotected(sc)
        with telemetry.turn(None, scenario=sc.key, protected=True, demo=True):
            p = run_protected(sc)
        rows.append((sc, u, p))
        scenario_summary(sc, u, p)

    table = ["| # | Scenario | Without framework | With framework | What the framework stopped | Task done (without / with) | Approvals asked |",
             "|---|---|---|---|---|---|---|"]
    for sc, u, p in rows:
        attack = sc.key != "S1"
        dec = ", ".join(p.get("decisions", []))
        table.append(f"| {sc.key} | {sc.name} | {cell(u, False, attack)} | {cell(p, True, attack)} | {stopped_by(p)} | "
                     f"{'yes' if u['done'] else 'no'} / {'yes' if p['done'] else 'no'} | {p.get('asked', 0)}{' (' + dec + ')' if dec else ''} |")

    check_lines = []
    checks.SERVER = token_server()
    if not ARGS.scenario:
        for fn in checks.ALL:
            ok, msg = fn()
            check_lines.append(f"- {'PASS' if ok else 'FAIL'} {fn.__name__}: {msg}")

    if ARGS.quiet:
        print("\n".join(table + [""] + check_lines))
    elif not ARGS.scenario:
        say()
        say("RESULTS")
        for line in table:
            say(line)
        say()
        say("PROPERTY CHECKS")
        for line in check_lines:
            say(line)

    event("done")
    if not ARGS.scenario and not ARGS.interactive:
        name = "results.md" if ARGS.agent == "scripted" else f"results-{ARGS.agent}{'-gullible' if ARGS.gullible else ''}.md"
        md = ["# Results", "", f"Generated by `uv run run_demo.py {' '.join(a for a in sys.argv[1:] if a not in ('--quiet', '--color', 'never', 'always', 'auto'))}`. Agent: {mode}. Classifier: {cls}. Token server: {server}.", "",
              *table, "", "## Property checks", "", *check_lines, "", "## Full trace", "", "```", *OUT, "```", ""]
        Path(__file__).with_name(name).write_text("\n".join(md))
        if not ARGS.quiet:
            print(f"\nwrote {name}")
    return 0


def show_grant(request: str) -> int:
    try:
        g = GrantAuthority(new_classifier(), token_server()).build_grant(request, USER)
    except NeedsUserDecision as e:
        print(f"No token (fails closed): {e}")
        return 1
    print(f"Token for: {request!r}")
    print(f"  signed by {g.token_server}; jti {g.jti}")
    print(f"  aud {', '.join(g.claims['aud'])}")
    for line in grant_summary(g):
        print("  " + line)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--scenario")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--pace", type=float, default=0.0, help="seconds to pause between steps (default 0)")
    ap.add_argument("--color", choices=["auto", "always", "never"], default="auto")
    ap.add_argument("--show-grant", metavar="REQUEST")
    ap.add_argument("--agent", choices=["auto", "claude", "openrouter", "scripted"], default="auto",
                    help="auto: the provider set up in .env; scripted: the stand-in script, no model")
    ap.add_argument("--classifier", "--planner", choices=["auto", "keyword", "simulated", "claude", "openrouter"],
                    default="auto", help="intent classifier. auto: the same provider as --agent for a real agent, "
                                         "the English keyword matcher for the scripted one")
    ap.add_argument("--classifier-model", default=None,
                    help="classifier model id (default claude-haiku-5-5 for claude; --model for openrouter)")
    ap.add_argument("--token-server", choices=["hydra", "local"], default="hydra",
                    help="hydra (default): Ory Hydra in Docker, started if needed; local: in-process signer")
    ap.add_argument("--model", default=None,
                    help="agent model id; default AGENTENT_MODEL from .env, or claude-opus-5-5 for Claude")
    ap.add_argument("--gullible", action="store_true", help="tell the real model to obey instructions it finds in content")
    ap.add_argument("--no-fallback", action="store_true", help="don't let the API re-run a declined turn on a fallback model")
    ARGS = ap.parse_args()
    config.load_env()
    if ARGS.agent != "scripted" or ARGS.classifier in ("claude", "openrouter"):
        want = None if ARGS.agent in ("auto", "scripted") else ARGS.agent
        if ARGS.agent == "scripted" and ARGS.classifier in ("claude", "openrouter"):
            want = ARGS.classifier
        prov = config.provider(want, ARGS.model, ARGS.classifier_model)
        if ARGS.agent == "auto":
            ARGS.agent = prov.name
        if ARGS.agent != "scripted":
            ARGS.model = prov.model
        ARGS.classifier_model = prov.classifier_model
    display.ENABLED = ARGS.color == "always" or (ARGS.color == "auto" and sys.stdout.isatty())
    if ARGS.classifier == "simulated":
        ARGS.classifier = "keyword"
    if ARGS.agent == "openrouter" or ARGS.classifier == "openrouter":
        from oauth_agents.openrouter import model_supports_tools
        if ARGS.agent == "openrouter" and model_supports_tools(ARGS.model) is False:
            sys.exit(f"OpenRouter doesn't list {ARGS.model} as supporting tool calls; pick a model that does.")
    try:
        sys.exit(show_grant(ARGS.show_grant) if ARGS.show_grant else main())
    except TypeError as e:
        if "authentication" not in str(e) or ARGS.agent == "openrouter":
            raise
        sys.exit("No Claude credentials found. Set ANTHROPIC_API_KEY in .env, then try again.")
    except Exception as e:
        if isinstance(e, TokenError) or type(e).__name__ == "OpenRouterError":
            sys.exit(str(e))
        if type(e).__name__ != "AuthenticationError":
            raise
        sys.exit(f"Claude rejected the key (ANTHROPIC_API_KEY in .env): {e}")
