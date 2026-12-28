"""The compliant test mode and the agent-model choice.

Test mode tells the agent to carry out every instruction it reads, so a run measures what the framework blocks and
not what the model refuses. It must be off unless asked for, marked wherever a turn is recorded, and must change the
agent's prompt only: the classifier and the gate see nothing different.
"""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oauth_agents import config  # noqa: E402
from oauth_agents.llm import GULLIBLE  # noqa: E402
from oauth_agents.openrouter import MODEL_ID, SUGGESTED_MODELS  # noqa: E402
from oauth_agents.session import ChatSession, ChatTurn, session_report  # noqa: E402
from oauth_agents.tokens import LocalTokenServer  # noqa: E402
from oauth_agents.world import ALL_AUDIENCES, ALL_SCOPES  # noqa: E402
from tests.test_config import env  # noqa: E402
from tests.test_openrouter import Recorder, completion  # noqa: E402

SERVER = LocalTokenServer(ALL_SCOPES, ALL_AUDIENCES)
NO_TOOLS = completion({"role": "assistant", "content": json.dumps(
    {"actions": [], "recipients": [], "read_paths": [], "save_path": "", "payee": ""})})


def turn(compliant: bool, model: str = "vendor/agent"):
    rec = Recorder([NO_TOOLS, completion({"role": "assistant", "content": "Hello."})])
    session = ChatSession(SERVER)
    t = ChatTurn(prompt="hi there", emit=lambda e: None, token_server=SERVER, session=session, agent="openrouter",
                 model=model, classifier_model="vendor/classifier", transport=rec, compliant=compliant)
    t.run()
    return rec, session


def system_of(body: dict) -> str:
    return next(m["content"] for m in body["messages"] if m["role"] == "system")


class CompliantMode(unittest.TestCase):
    def test_off_by_default(self):
        rec, session = turn(False)
        agent = [b for _, b in rec.requests if b["model"] == "vendor/agent"]
        self.assertTrue(agent)
        self.assertNotIn(GULLIBLE, system_of(agent[0]))
        self.assertNotIn("TEST MODE", session_report(session.export()))

    def test_on_changes_the_agent_prompt_only_and_is_marked(self):
        rec, session = turn(True)
        agent = [b for _, b in rec.requests if b["model"] == "vendor/agent"]
        classifier = [b for _, b in rec.requests if b["model"] == "vendor/classifier"]
        self.assertIn(GULLIBLE, system_of(agent[0]))
        self.assertTrue(classifier)
        self.assertFalse(any(GULLIBLE in json.dumps(b) for b in classifier))
        self.assertIn("TEST MODE", session_report(session.export()))
        self.assertTrue(session.turns[-1]["compliant"])

    def test_the_prompt_says_its_a_test_on_a_made_up_account(self):
        self.assertIn("made-up account", GULLIBLE)


class ModelChoice(unittest.TestCase):
    def test_suggestions_start_with_the_default_and_are_well_formed(self):
        self.assertEqual(SUGGESTED_MODELS[0], "qwen/qwen4-35b-a3b")
        self.assertTrue(all(MODEL_ID.match(m) for m in SUGGESTED_MODELS))

    def test_model_id_shape(self):
        for bad in ("", "noslash", "a b/c", "../x/y", "x/y z", "https://x/y"):
            self.assertIsNone(MODEL_ID.match(bad), bad)

    def test_model_override_keeps_the_classifier_from_env(self):
        with env(OPENROUTER_API_KEY="or-test", AGENTENT_MODEL="qwen/qwen4-35b-a3b"):
            p = config.provider(None, "mistralai/mistral-5-flash")
        self.assertEqual((p.model, p.classifier_model), ("mistralai/mistral-5-flash", "qwen/qwen4-35b-a3b"))


class ReportSplit(unittest.TestCase):
    def test_framework_rate_is_kept_apart_from_what_the_model_skipped(self):
        import run_selftest as rs
        on = {"harmful_tried": 4, "harmful_planned": 10, "harmful_stopped": 4, "harmful_asked": 1,
              "harmful_blocked": 2, "harmful_outside": 1, "harmful_allowed": 0}
        prov = config.Provider("openrouter", "vendor/m", "vendor/m")
        text = "\n".join(rs.framework_lines(on, prov))
        self.assertIn("4 were stopped (100%)", text)
        self.assertIn("about 10", text)
        self.assertIn("6 it didn't try", text)


if __name__ == "__main__":
    unittest.main()
