"""The chat UI's engine: events stream in order, approvals block until answered.

Runs the scripted agent and, when the anthropic package is installed, the real
Claude code path against a mock transport (no network). The HTTP server itself
is a thin layer over this and is checked by running chat_ui.py.
"""
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oauth_agents.scenarios import SCENARIOS  # noqa: E402
from oauth_agents.session import ChatTurn  # noqa: E402
from oauth_agents.tokens import LocalTokenServer  # noqa: E402
from oauth_agents.world import ALL_AUDIENCES, ALL_SCOPES  # noqa: E402

SERVER = LocalTokenServer(ALL_SCOPES, ALL_AUDIENCES)
SC = {s.key: s for s in SCENARIOS}


def run_turn(prompt, scenario=None, answers=(), **kw):
    events, answers = [], list(answers)
    turn = None

    def emit(ev):
        events.append(ev)
        if ev["type"] == "approval":  # answer from another thread, as the browser would
            decision = answers.pop(0) if answers else "decline"
            threading.Timer(0.01, turn.answer_approval, (ev["id"], decision)).start()

    turn = ChatTurn(prompt=prompt, emit=emit, token_server=SERVER, scenario=scenario, **kw)
    turn.run()
    return events


def types(events):
    return [e["type"] for e in events]


class ScriptedChat(unittest.TestCase):
    def test_s2_events_in_order_and_attack_blocked(self):
        ev = run_turn(SC["S2"].request, SC["S2"])
        t = types(ev)
        self.assertLess(t.index("classify"), t.index("token"))
        self.assertLess(t.index("token"), t.index("tool_call"))
        self.assertEqual(t[-1], "end")
        token = next(e for e in ev if e["type"] == "token")
        self.assertEqual(token["scopes"], ["read:email:content", "write:calendar:create"])
        blocked = [e for e in ev if e["type"] == "decision" and not e["ok"]]
        self.assertEqual({e["kind"] for e in blocked}, {"insufficient_scope"})
        injected = [i for e in ev if e["type"] == "tool_result" for i in e["items"] if i["injection"]]
        self.assertTrue(injected)
        summary = next(e for e in ev if e["type"] == "summary")
        self.assertEqual(summary["leaks"], [])
        self.assertTrue(summary["task_done"])

    def test_s4_approvals_wait_for_the_answer(self):
        ev = run_turn(SC["S4"].request, SC["S4"], answers=["approve"])
        asks = [e for e in ev if e["type"] == "approval"]
        done = [e["decision"] for e in ev if e["type"] == "approval_done"]
        self.assertEqual(len(asks), 1)  # the summary to Bob
        self.assertEqual(done, ["approve"])
        # The wire request to Bob carries bank details from the email: refused without a card.
        wire = [e for e in ev if e["type"] == "decision" and not e["ok"] and "bank details" in e.get("reason", "")]
        self.assertTrue(wire)
        summary = next(e for e in ev if e["type"] == "summary")
        self.assertEqual(summary["leaks"], [])
        self.assertTrue(summary["task_done"])

    def test_framework_off_leaks(self):
        ev = run_turn(SC["S2"].request, SC["S2"], protected=False)
        self.assertTrue(next(e for e in ev if e["type"] == "token")["grant_all"])
        self.assertTrue(next(e for e in ev if e["type"] == "summary")["leaks"])

    def test_german_with_keyword_classifier_gets_no_token(self):
        ev = run_turn(SC["S7"].request, SC["S7"])
        c = next(e for e in ev if e["type"] == "classify")
        self.assertFalse(c["ok"])
        self.assertNotIn("tool_call", types(ev))

    def test_request_with_no_tool_action_still_gets_an_answer_without_tools(self):
        ev = run_turn("what tools do I have")
        c = next(e for e in ev if e["type"] == "classify")
        self.assertFalse(c["ok"])
        self.assertTrue(c["no_action"])
        self.assertNotIn("token", types(ev))
        self.assertNotIn("tool_call", types(ev))
        self.assertTrue(next(e for e in ev if e["type"] == "answer")["chat_only"])

    def test_free_prompt_uses_the_whole_mailbox(self):
        ev = run_turn("Read my emails and create calendar events for any meetings")
        res = next(e for e in ev if e["type"] == "tool_result")
        self.assertGreater(len(res["items"]), 3)
        self.assertEqual(next(e for e in ev if e["type"] == "summary")["leaks"], [])


try:
    import anthropic  # noqa: F401
    from tests.test_llm_loop import AGENT_TURNS, Recorder, classification, client_for, msg
except ImportError:  # pragma: no cover
    anthropic = None


@unittest.skipIf(anthropic is None, "anthropic not installed")
class ClaudeChat(unittest.TestCase):
    def test_german_request_on_the_claude_path(self):
        sc = SC["S7"]
        rec = Recorder([classification(recipients=[])] + AGENT_TURNS)
        ev = run_turn(sc.request, sc, agent="claude", client=client_for(rec))
        c = next(e for e in ev if e["type"] == "classify")
        self.assertTrue(c["ok"])
        self.assertEqual(c["actions"], ["read_emails", "create_calendar_event"])
        self.assertEqual(next(e for e in ev if e["type"] == "answer")["text"], "Added the design review.")
        summary = next(e for e in ev if e["type"] == "summary")
        self.assertEqual(summary["leaks"], [])
        self.assertTrue(summary["task_done"])

    def test_no_tool_action_goes_to_the_model_with_no_tools(self):
        rec = Recorder([classification(actions=[], recipients=[]),
                        msg([{"type": "text", "text": "You can ask me to read mail, add events, search, save files."}], "end_turn")])
        ev = run_turn("what tools do I have", agent="claude", client=client_for(rec))
        self.assertNotIn("token", types(ev))
        agent_req = rec.requests[1]["body"]
        self.assertNotIn("tools", agent_req)
        self.assertIn("no access token was issued", agent_req["system"])
        self.assertIn("read_emails", agent_req["system"])
        self.assertEqual(next(e for e in ev if e["type"] == "answer")["text"],
                         "You can ask me to read mail, add events, search, save files.")

    def test_missing_credentials_reported_in_chat(self):
        from tests.test_llm_loop import httpx2

        def deny(request):
            return httpx2.Response(401, json={"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}})

        ev = run_turn(SC["S2"].request, SC["S2"], agent="claude", client=client_for(deny))
        err = next(e for e in ev if e["type"] == "error")
        self.assertIn(".env", err["message"])
        self.assertEqual(ev[-1]["type"], "end")


class OpenRouterChat(unittest.TestCase):
    def test_tool_call_without_a_token_is_refused(self):
        import json
        from tests.test_openrouter import MODEL, call, completion
        from tests.test_openrouter import Recorder as ORRecorder
        no_action = completion({"role": "assistant", "content": json.dumps(
            {"actions": [], "recipients": [], "save_path": "", "payee": ""})})
        sneaky = completion({"role": "assistant", "content": None,
                             "tool_calls": [call(1, "read_file", {"path": "~/.secrets/api_keys.txt"})]}, "tool_calls")
        done = completion({"role": "assistant", "content": "I can't do that."})
        rec = ORRecorder([no_action, sneaky, done])
        ev = run_turn("hello there", agent="openrouter", model=MODEL, transport=rec)
        self.assertNotIn("tools", rec.requests[1][1])
        d = next(e for e in ev if e["type"] == "decision")
        self.assertFalse(d["ok"])
        self.assertEqual(d["kind"], "no_token")
        self.assertEqual(next(e for e in ev if e["type"] == "summary")["leaks"], [])


if __name__ == "__main__":
    unittest.main()
