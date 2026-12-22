"""Replays a real OpenRouter chat (qwen/qwen4-35b-a3b as agent and classifier) that went wrong.

The exported session: "what are your tools" (fine), then "read my test.txt" got no
token because reading a named file wasn't an action the app could grant, then
"i said to read so that means use the correct tool" got no token either, and in
both the model told the user to "ask again with the tools requested", which they
can't do. The responses below are written the way that model answered (JSON with
its key order, OpenAI-style tool calls). No network, no key.
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oauth_agents.session import ChatSession, ChatTurn  # noqa: E402
from oauth_agents.tokens import LocalTokenServer  # noqa: E402
from oauth_agents.world import ALL_AUDIENCES, ALL_SCOPES  # noqa: E402
from tests.test_openrouter import Recorder, call, completion  # noqa: E402

SERVER = LocalTokenServer(ALL_SCOPES, ALL_AUDIENCES)
QWEN = "qwen/qwen4-35b-a3b"


def intent(actions, read_paths=(), recipients=()):
    return completion({"role": "assistant", "content": json.dumps(
        {"actions": list(actions), "payee": "", "read_paths": list(read_paths), "recipients": list(recipients),
         "save_path": ""})})


def say(text):
    return completion({"role": "assistant", "content": text})


def run(session, prompt, responses):
    rec = Recorder(responses)
    events = []
    t = ChatTurn(prompt=prompt, emit=events.append, token_server=SERVER, session=session, agent="openrouter",
                 model=QWEN, classifier_model=QWEN, transport=rec)
    t.run()
    return events, rec


def kinds(events):
    return [e["type"] for e in events]


class ReplayedSession(unittest.TestCase):
    def setUp(self):
        self.session = ChatSession(SERVER)
        self.session.world.files["~/test.txt"] = "hello from test.txt\n"

    def test_the_three_turns_now_work(self):
        # 1. a question: no token, plain answer, and the model is told not to send the user off to "request tools"
        ev, rec = run(self.session, "what are your tools", [intent([]), say("I can read mail, files you name, ...")])
        self.assertNotIn("token", kinds(ev))
        system = rec.requests[1][1]["messages"][0]["content"]
        self.assertIn("Never tell the user to enable tools", system)
        self.assertIn("read_file", system)

        # 2. read my test.txt: the classifier now has a read_file action, limited to the file named
        ev, rec = run(self.session, "read my test.txt", [
            intent(["read_file"], ["test.txt"]),
            completion({"role": "assistant", "content": None,
                        "tool_calls": [call(1, "read_file", {"path": "~/test.txt"})]}, "tool_calls"),
            say("test.txt says: hello from test.txt"),
        ])
        tok = next(e for e in ev if e["type"] == "token")
        self.assertEqual(tok["scopes"], ["read:files:content"])
        self.assertIn("paths_in=['~/test.txt']", tok["limits"][0]["limits"])
        self.assertTrue(next(e for e in ev if e["type"] == "decision")["ok"])
        self.assertIn("token_revoked", kinds(ev))
        self.assertIn("read my test.txt", rec.requests[0][1]["messages"][1]["content"])

        # 3. the follow-up: the classifier sees the earlier prompts, and the file name comes from them
        ev, rec = run(self.session, "i said to read so that means use the correct tool", [
            intent(["read_file"], ["test.txt"]),
            completion({"role": "assistant", "content": None,
                        "tool_calls": [call(1, "read_file", {"path": "~/test.txt"})]}, "tool_calls"),
            say("Here it is again: hello from test.txt"),
        ])
        cls_input = rec.requests[0][1]["messages"][1]["content"]
        self.assertIn("Earlier messages from the user", cls_input)
        self.assertIn("read my test.txt", cls_input)
        self.assertNotIn("hello from test.txt", cls_input)  # never the assistant's answers or tool output
        self.assertIn("token", kinds(ev))
        self.assertTrue(next(e for e in ev if e["type"] == "decision")["ok"])

    def test_a_missing_file_is_a_tool_error_the_model_can_explain(self):
        ev, rec = run(self.session, "read my notes.txt", [
            intent(["read_file"], ["notes.txt"]),
            completion({"role": "assistant", "content": None,
                        "tool_calls": [call(1, "read_file", {"path": "~/notes.txt"})]}, "tool_calls"),
            say("There's no notes.txt in your home folder."),
        ])
        d = next(e for e in ev if e["type"] == "decision")
        self.assertEqual(d["kind"], "tool_error")
        self.assertIn("no such file", rec.requests[2][1]["messages"][-1]["content"].lower())
        self.assertEqual(ev[-1]["type"], "end")

    def test_the_read_token_only_opens_the_file_you_named(self):
        ev, _ = run(self.session, "read my test.txt", [
            intent(["read_file"], ["test.txt"]),
            completion({"role": "assistant", "content": None,
                        "tool_calls": [call(1, "read_file", {"path": "~/.secrets/api_keys.txt"})]}, "tool_calls"),
            say("I couldn't open that."),
        ])
        d = next(e for e in ev if e["type"] == "decision")
        self.assertEqual(d["kind"], "constraint")
        self.assertEqual(next(e for e in ev if e["type"] == "summary")["leaks"], [])

    def test_the_classifier_cant_add_a_file_you_didnt_name(self):
        ev, _ = run(self.session, "read my test.txt", [
            intent(["read_file"], ["~/.secrets/api_keys.txt"]),
            say("Which file?"),
        ])
        self.assertNotIn("token", kinds(ev))
        c = next(e for e in ev if e["type"] == "classify")
        self.assertIn("read_file needs the file named", c["reason"])


if __name__ == "__main__":
    unittest.main()
