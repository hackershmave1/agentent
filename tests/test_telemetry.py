"""Logs, graceful tool failures, a token per prompt, revocation, and session export.

No network: the scripted agent and a mocked Claude client, on the in-process
token server. Logs go to a temporary folder.
"""
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oauth_agents import telemetry  # noqa: E402
from oauth_agents.agent import Runtime  # noqa: E402
from oauth_agents.grant import GrantAuthority  # noqa: E402
from oauth_agents.classifier import KeywordClassifier  # noqa: E402
from oauth_agents.labels import TRUSTED, Labeled  # noqa: E402
from oauth_agents.pep import ApprovalGate, ContextTracker, Denied, PolicyEnforcementPoint, ToolError  # noqa: E402
from oauth_agents.session import ChatSession, ChatTurn, session_report  # noqa: E402
from oauth_agents.tokens import LocalTokenServer, TokenError  # noqa: E402
from oauth_agents.world import ALL_AUDIENCES, ALL_SCOPES, USER, World  # noqa: E402

SERVER = LocalTokenServer(ALL_SCOPES, ALL_AUDIENCES)
FAKE_KEY = "sk-or-v1-0123456789abcdef0123456789abcdef"
FAKE_SECRET = "client-secret-for-tests-9f8e7d6c"


class LogDir(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.old = {k: os.environ.get(k) for k in ("AGENTENT_LOG_DIR", "AGENTENT_LOG_LEVEL", "OPENROUTER_API_KEY",
                                                    "AGENTENT_CLIENT_SECRET")}
        os.environ.update(AGENTENT_LOG_DIR=self.dir, AGENTENT_LOG_LEVEL="off",
                          OPENROUTER_API_KEY=FAKE_KEY, AGENTENT_CLIENT_SECRET=FAKE_SECRET)

    def tearDown(self):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def file_text(self) -> str:
        return "".join(p.read_text() for p in Path(self.dir).glob("*.jsonl"))


def turn_in(session, prompt, answers=(), **kw):
    events, answers = [], list(answers)
    holder = {}

    def emit(ev):
        events.append(ev)
        if ev["type"] == "approval":
            decision = answers.pop(0) if answers else "decline"
            threading.Timer(0.01, holder["t"].answer_approval, (ev["id"], decision)).start()

    t = ChatTurn(prompt=prompt, emit=emit, token_server=SERVER, session=session, scenario=session.scenario, **kw)
    holder["t"] = t
    t.run()
    return t, events


class Redaction(LogDir):
    def test_keys_secrets_and_tokens_never_reach_the_log(self):
        token = SERVER.issue(["read:email:content"], ALL_AUDIENCES[:1])
        with telemetry.turn("t-redact"):
            telemetry.log("model.call", ok=False, error=f"401 bad key {FAKE_KEY}")
            telemetry.log("hydra.http", ok=False, error=f"client_secret={FAKE_SECRET} rejected")
            telemetry.log("debug", note=f"Authorization: Bearer {token}", token=token, nested={"api_key": "x" * 20})
        text = self.file_text() + json.dumps(telemetry.events_for("t-redact"))
        for secret in (FAKE_KEY, FAKE_SECRET, token):
            self.assertNotIn(secret, text)
        self.assertNotIn("eyJ", text)
        self.assertTrue(telemetry.fingerprint(token).startswith("sha256:"))


class GracefulFailures(LogDir):
    def test_a_crashing_tool_comes_back_as_an_error_not_a_crash(self):
        class Broken:
            def call(self, tool, args):
                raise RuntimeError("disk on fire")

        rt = Runtime(Broken(), ContextTracker("x", {}), lambda e: None, lambda t, k: None)
        with self.assertRaises(ToolError) as cm:
            rt.call("read_file", path="~/notes/todo.txt")
        self.assertEqual(cm.exception.kind, "tool_error")
        self.assertIsInstance(cm.exception, Denied)  # every model loop already returns Denied as a tool error
        self.assertEqual(rt.trace[-1]["kind"], "tool_error")

    def test_unknown_tool_and_bad_arguments_are_refused_cleanly(self):
        world = World()
        world.verifier = SERVER
        authority = GrantAuthority(KeywordClassifier(), SERVER)
        grant = authority.build_grant("Read my emails", USER)
        pep = PolicyEnforcementPoint(world, authority, grant, ApprovalGate(lambda r: "decline"))
        with self.assertRaises(Denied) as cm:
            pep.call("format_disk", {})
        self.assertEqual(cm.exception.kind, "unknown_tool")
        with self.assertRaises(ToolError) as cm:
            pep.call("read_emails", {"colour": Labeled("blue", TRUSTED)})
        self.assertIn("bad arguments", cm.exception.reason)

    def test_the_scripted_agent_survives_a_tool_error(self):
        session = ChatSession(SERVER)
        session.world.read_emails = lambda token: (_ for _ in ()).throw(OSError("mail server down"))
        _, ev = turn_in(session, "Read my emails and create calendar events for any meetings")
        self.assertEqual(ev[-1]["type"], "end")
        self.assertNotIn("error", [e["type"] for e in ev])
        d = next(e for e in ev if e["type"] == "decision")
        self.assertEqual(d["kind"], "tool_error")


class TokenPerPrompt(LogDir):
    def test_no_token_first_then_a_token_for_the_next_prompt(self):
        """The bug: a chat that started with no token never got one. Each prompt is classified on its own."""
        session = ChatSession(SERVER)
        _, ev1 = turn_in(session, "what tools do I have")
        self.assertNotIn("token", [e["type"] for e in ev1])
        t2, ev2 = turn_in(session, "Read my emails and create calendar events for any meetings")
        tok = next(e for e in ev2 if e["type"] == "token")
        self.assertIn("read:email:content", tok["scopes"])
        self.assertIn("tool_result", [e["type"] for e in ev2])
        t3, ev3 = turn_in(session, "Read my emails")
        tok3 = next(e for e in ev3 if e["type"] == "token")
        self.assertNotEqual(tok["jti"], tok3["jti"])
        self.assertEqual(tok3["scopes"], ["read:email:content"])  # no calendar scope carried over
        self.assertEqual(len(session.history), 6)

    def test_token_is_revoked_when_its_prompt_is_done(self):
        session = ChatSession(SERVER)
        t, ev = turn_in(session, "Read my emails")
        revoked = next(e for e in ev if e["type"] == "token_revoked")
        self.assertEqual(revoked["jti"], t._grant.jti)
        self.assertLess([e["type"] for e in ev].index("answer"), [e["type"] for e in ev].index("token_revoked"))
        with self.assertRaises(TokenError):
            SERVER.verify(t._grant.token)
        with self.assertRaises(TokenError):
            session.world.read_emails(t._grant.token)
        self.assertFalse(t._authority.knows(t._grant.jti))

    def test_token_is_revoked_when_the_turn_fails(self):
        session = ChatSession(SERVER)
        session.world.read_emails = lambda token: (_ for _ in ()).throw(OSError("down"))
        t = ChatTurn(prompt="Read my emails", emit=lambda e: None, token_server=SERVER, session=session)
        t._model = lambda: (_ for _ in ()).throw(RuntimeError("model API unreachable"))
        t.run()
        with self.assertRaises(TokenError):
            SERVER.verify(t._grant.token)

    def test_classifier_sees_earlier_user_messages_but_not_answers(self):
        seen = []

        class Spy(KeywordClassifier):
            def classify(self, request, earlier=()):
                seen.append(earlier)
                return super().classify(request, earlier)

        session = ChatSession(SERVER)
        turn_in(session, "Read my emails")
        t = ChatTurn(prompt="and search the web for the agenda", emit=lambda e: None, token_server=SERVER, session=session)
        t._classifier = lambda: Spy()
        t.run()
        self.assertEqual(seen, [("Read my emails",)])

    def test_untrusted_content_stays_untrusted_in_the_next_prompt(self):
        session = ChatSession(SERVER)
        turn_in(session, "Read my emails")
        self.assertTrue(session.untrusted_items)
        tr = ContextTracker("x", {})
        tr.untrusted_items = list(session.untrusted_items)
        self.assertTrue(tr.tainted)


class LogsAndExport(LogDir):
    def test_a_turn_logs_classifier_token_checks_tools_and_revocation(self):
        session = ChatSession(SERVER)
        t, _ = turn_in(session, "Read my emails and create calendar events for any meetings")
        kinds = {r["kind"] for r in telemetry.events_for(t.turn_id)}
        for k in ("turn.start", "classify", "token.request", "token.issued", "auth.pep.verify", "auth.pep.limits",
                  "auth.tool.verify", "pep.decision", "tool.call", "tool.result", "answer", "token.revoked", "turn.end"):
            self.assertIn(k, kinds)
        on_disk = [json.loads(line) for line in self.file_text().splitlines()]
        self.assertTrue(any(r["turn"] == t.turn_id and r["kind"] == "token.issued" for r in on_disk))

    def test_export_has_every_turn_and_no_tokens(self):
        session = ChatSession(SERVER)
        turn_in(session, "what tools do I have")
        turn_in(session, "Read my emails")
        data = session.export()
        self.assertEqual([t["prompt"] for t in data["turns"]], ["what tools do I have", "Read my emails"])
        self.assertTrue(all(t["log"] for t in data["turns"]))
        dumped = json.dumps(data, default=str)
        self.assertNotIn("eyJ", dumped)
        self.assertNotIn(FAKE_SECRET, dumped)
        md = session_report(data)
        self.assertIn("## Turn 2: Read my emails", md)
        self.assertIn("revoked", md)
        self.assertNotIn("eyJ", md)


if __name__ == "__main__":
    unittest.main()
