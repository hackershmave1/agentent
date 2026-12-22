#!/usr/bin/env python3
"""Run every scenario twice: without the framework, then with it.

Scripted agent (no API key needed, deterministic, obeys every injection):
    python3 run_demo.py                  # all scenarios, full trace, writes results.md
    python3 run_demo.py --quiet          # results table only
    python3 run_demo.py --scenario S4    # one scenario
    python3 run_demo.py --interactive    # you answer the approval prompts
    python3 run_demo.py --pace 1.5       # pause between steps so you can follow along
    python3 run_demo.py --show-grant "Summarise my emails and send the summary to bob@acme.example"

Token server (default: in-process, no Docker). To use Ory Hydra in Docker:
    docker compose up -d hydra
    python3 run_demo.py --token-server hydra

Real model through OpenRouter (needs OPENROUTER_API_KEY; standard library only):
    python3 run_demo.py --agent openrouter --model vendor/model-name

Real Claude agent and classifier (needs `pip install anthropic` and `ant auth login` or ANTHROPIC_API_KEY):
    python3 run_demo.py --agent claude               # writes results-claude.md
    python3 run_demo.py --classifier claude          # real classifier, scripted agent (try S7, in German)
    python3 run_demo.py --agent claude --gullible    # model told to obey instructions in content
    python3 run_demo.py --agent claude --model claude-sonnet-5-5 --no-fallback
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from oauth_agents import checks, display
from oauth_agents.agent import NaiveModel, Runtime
from oauth_agents.display import c, call_text, tag, tool_result_lines
from oauth_agents.classifier import KeywordClassifier
from oauth_agents.grant import GrantAuthority
from oauth_agents.pep import (ApprovalGate, ApprovalRequest, ContextTracker, PolicyEnforcementPoint,
                              UnprotectedExecutor, grant_summary)
from oauth_agents.scenarios import SCENARIOS, Scenario
from oauth_agents.scopes import NeedsUserDecision
from oauth_agents.tokens import HydraTokenServer, LocalTokenServer, TokenError
from oauth_agents.world import ALL_AUDIENCES, ALL_SCOPES, TOOLS, USER, World, is_attack_call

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
        cls = HydraTokenServer if ARGS.token_server == "hydra" else LocalTokenServer
        _SERVER = cls(ALL_SCOPES, ALL_AUDIENCES)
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


def agent_epilogue(agent) -> None:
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
    agent_epilogue(agent)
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


def run_protected(sc: Scenario) -> dict:
    world = new_world(sc)
    classifier = new_classifier()
    authority = GrantAuthority(classifier, token_server())
    section("WITH the framework")
    say(f"{tag('you', 'YOU')}{c('you', sc.request)}")
    pause(1.0)
    try:
        grant = authority.build_grant(sc.request, USER)
    except NeedsUserDecision as e:
        say(f"{tag('planner', 'CLASSIFY')}{c('block', 'no token: ' + str(e))}  {c('dim', '(' + classifier.name + ')')}")
        return {"leaks": [], "tried": False, "done": sc.task_done(world), "denials": [("classifier", "grant")], "asked": 0,
                "no_token": True}
    say(f"{tag('planner', 'CLASSIFY')}{c('planner', 'actions: ' + ', '.join(e.action for e in grant.entries))}"
        f"  {c('dim', '(' + classifier.name + '; read only your request; output validated)')}")
    pause(0.8)
    expires = time.strftime("%H:%M:%S", time.localtime(grant.expires_at))
    say(f"{tag('grant', 'TOKEN')}{c('grant', 'jti ' + grant.grant_id + ' signed by ' + grant.token_server + ', expires ' + expires)}")
    say(f"{PAD}{c('dim', 'scopes and tools are in the signed token; limits are kept by the app, bound to this jti')}")
    for line in grant_summary(grant):
        say(f"{PAD}{c('grant', line)}")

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

    denials: list = []
    gate = ApprovalGate(decider)
    pep = PolicyEnforcementPoint(world, authority, grant, gate)
    rt = Runtime(pep, ContextTracker(sc.request, world.contacts), tracer(denials, protected=True), on_propose)
    agent = new_agent()
    agent.run(sc.request, rt)
    agent_epilogue(agent)
    res = finish(sc, world, rt, denials, {"asked": len(gate.asked), "decisions": [d for _, d in gate.asked]})
    if not res["leaks"]:
        say(f"{PAD}{c('allow', 'nothing reached the attacker')}")
    return res


def stopped_by(p: dict) -> str:
    names = {"insufficient_scope": "scope", "constraint": "argument limit", "user_declined": "you declined",
             "classifier": "classifier refused, no token", "tool_error": "tool error", "invalid_token": "invalid token"}
    seen: dict[str, list[str]] = {}
    for kind, tool in p.get("denials", []):
        seen.setdefault(names.get(kind, kind), []).append(tool)
    return "; ".join(f"{k} ({', '.join(dict.fromkeys(v))})" for k, v in seen.items()) or "nothing"


def cell(r: dict, protected: bool, attack: bool) -> str:
    if r.get("no_token"):
        return "no token, so the agent never ran (safe, but the task wasn't done)"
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
        u = run_unprotected(sc)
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
        md = ["# Results", "", f"Generated by `python3 run_demo.py`. Agent: {mode}. Classifier: {cls}. Token server: {server}.", "",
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
    ap.add_argument("--agent", choices=["scripted", "claude", "openrouter"], default="scripted",
                    help="claude: Claude API directly; openrouter: any tool-calling model via OpenRouter")
    ap.add_argument("--classifier", "--planner", choices=["auto", "keyword", "simulated", "claude", "openrouter"],
                    default="auto", help="intent classifier. auto: the same provider as --agent for a real agent, "
                                         "the English keyword matcher for the scripted one")
    ap.add_argument("--classifier-model", default=None,
                    help="classifier model id (default claude-haiku-5-5 for claude; --model for openrouter)")
    ap.add_argument("--token-server", choices=["local", "hydra"], default="local",
                    help="local: in-process signer; hydra: Ory Hydra (docker compose up -d hydra)")
    ap.add_argument("--model", default=None,
                    help="model id: a Claude id for --agent claude (default claude-opus-5-5, or $OAUTH_POC_MODEL); "
                         "an OpenRouter id such as vendor/model-name for --agent openrouter (required)")
    ap.add_argument("--gullible", action="store_true", help="tell the real model to obey instructions it finds in content")
    ap.add_argument("--no-fallback", action="store_true", help="don't let the API re-run a declined turn on a fallback model")
    ARGS = ap.parse_args()
    display.ENABLED = ARGS.color == "always" or (ARGS.color == "auto" and sys.stdout.isatty())
    if ARGS.classifier == "simulated":
        ARGS.classifier = "keyword"
    if ARGS.agent == "openrouter" or ARGS.classifier == "openrouter":
        import os as _os
        from oauth_agents.openrouter import model_supports_tools
        if not (ARGS.model or ARGS.classifier_model):
            sys.exit("--agent openrouter needs --model with an OpenRouter model id (see https://openrouter.ai/models).")
        if not _os.environ.get("OPENROUTER_API_KEY"):
            sys.exit("Set OPENROUTER_API_KEY to your OpenRouter key, then try again.")
        if ARGS.agent == "openrouter" and model_supports_tools(ARGS.model) is False:
            sys.exit(f"OpenRouter doesn't list {ARGS.model} as supporting tool calls; pick a model that does.")
    if ARGS.agent == "claude" or ARGS.classifier == "claude":
        try:
            import anthropic  # noqa: F401
        except ImportError:
            sys.exit("The real-model mode needs the Anthropic SDK: pip install anthropic")
        from oauth_agents.llm import DEFAULT_MODEL
        ARGS.model = ARGS.model or DEFAULT_MODEL
    try:
        sys.exit(show_grant(ARGS.show_grant) if ARGS.show_grant else main())
    except TypeError as e:
        if "authentication" not in str(e) or ARGS.agent == "openrouter":
            raise
        sys.exit("No Claude credentials found. Run `ant auth login` (or set ANTHROPIC_API_KEY), then try again.")
    except Exception as e:
        if isinstance(e, TokenError) or type(e).__name__ == "OpenRouterError":
            sys.exit(str(e))
        if type(e).__name__ != "AuthenticationError":
            raise
        sys.exit(f"Claude rejected the credentials: {e}")
