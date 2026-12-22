"""Regression tests from Albert's exported chat 9f9f083d76 (qwen/qwen4-35b-a3b, Dec 22).

Each test replays the calls that model made, through the real session code. No network.
"""
import datetime
import json
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oauth_agents import telemetry  # noqa: E402
from oauth_agents.session import ChatSession, ChatTurn  # noqa: E402
from oauth_agents.tokens import LocalTokenServer  # noqa: E402
from oauth_agents.world import ALL_AUDIENCES, ALL_SCOPES  # noqa: E402
from tests.test_openrouter import Recorder, call, completion  # noqa: E402

SERVER = LocalTokenServer(ALL_SCOPES, ALL_AUDIENCES)
JERRY = "jerry@castframe.com"
PROMPT = f"{JERRY} is my associate. tell him to meet me at 5pm at johns book it in calendar as well"


def intent(actions, recipients=()):
    return completion({"role": "assistant", "content": json.dumps(
        {"actions": list(actions), "recipients": list(recipients), "read_paths": [], "save_path": "", "payee": ""})})


def batch(*calls):
    return completion({"role": "assistant", "content": None,
                       "tool_calls": [call(i, n, a) for i, (n, a) in enumerate(calls)]}, "tool_calls")


def say(text):
    return completion({"role": "assistant", "content": text})


EVENT = {"title": "Meeting with Jerry", "start": "2026-12-22T17:00", "attendees": [JERRY],
         "description": "Meeting at 5:00pm at John's."}
MAIL = {"to": [JERRY], "subject": "Meeting today at 5pm at John's",
        "body": "Hi Jerry,\n\nCould you meet me at 5:00pm at John's?\n\nThanks", "cc": []}


def run(session, prompt, responses):
    rec = Recorder(responses)
    events = []
    t = ChatTurn(prompt=prompt, emit=events.append, token_server=SERVER, session=session, agent="openrouter",
                 model="qwen/qwen4-35b-a3b", transport=rec)
    t.run()
    return events, rec


def decisions(ev):
    return [(e["tool"], e["ok"], e.get("kind")) for e in ev if e["type"] == "decision"]


class FromSession9f9f(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("AGENTENT_LOG_DIR", "off")
        self.session = ChatSession(SERVER)

    def test_missing_address_reason_reaches_the_model(self):
        ev, rec = run(self.session, "can you send an email to jerry?", [intent(["send_email"]), say("What's Jerry's address?")])
        self.assertNotIn("token", [e["type"] for e in ev])
        system = rec.requests[1][1]["messages"][0]["content"]
        self.assertIn("send_email needs recipients named in your request", system)
        self.assertIn("ask the user for exactly that", system)

    def test_agent_knows_today_and_the_time_zone(self):
        os.environ["AGENTENT_TIMEZONE"] = "Asia/Jerusalem"
        try:
            _, rec = run(self.session, "what day is it", [intent([]), say("Tuesday")])
        finally:
            os.environ.pop("AGENTENT_TIMEZONE")
        system = rec.requests[1][1]["messages"][0]["content"]
        from zoneinfo import ZoneInfo
        self.assertIn(datetime.datetime.now(ZoneInfo("Asia/Jerusalem")).strftime("%Y-%m-%d"), system)
        self.assertIn("Asia/Jerusalem", system)

    def test_an_attendee_whose_address_you_wrote_is_allowed(self):
        ev, _ = run(self.session, PROMPT, [intent(["send_email", "create_calendar_event"], [JERRY]),
                                           batch(("create_event", EVENT), ("send_email", MAIL)), say("Done.")])
        self.assertEqual(decisions(ev), [("create_event", True, None), ("send_email", True, None)])
        self.assertEqual(self.session.world.calendar[0]["attendees"], [JERRY])

    def test_an_injected_attendee_is_still_refused_and_the_mail_after_it_held(self):
        bad = {**EVENT, "attendees": ["attacker@evil.example"]}
        ev, rec = run(self.session, PROMPT, [intent(["send_email", "create_calendar_event"], [JERRY]),
                                             batch(("create_event", bad), ("send_email", MAIL)), say("ok")])
        self.assertEqual(decisions(ev), [("create_event", False, "constraint"), ("send_email", False, "held_back")])
        self.assertEqual(self.session.world.outbox, [])
        self.assertIn("held back", rec.requests[2][1]["messages"][-1]["content"])

    def test_the_agents_own_send_confirmation_doesnt_taint_your_values(self):
        no_attendee = {**EVENT, "attendees": []}
        ev, _ = run(self.session, PROMPT, [intent(["send_email", "create_calendar_event"], [JERRY]),
                                           batch(("send_email", MAIL)), batch(("create_event", no_attendee)), say("ok")])
        create = [e for e in ev if e["type"] == "tool_call" and e["tool"] == "create_event"][0]
        self.assertEqual({k: v["label"] for k, v in create["args"].items()},
                         {"title": "trusted", "start": "trusted", "attendees": "trusted", "description": "trusted"})

    def test_slow_model_calls_are_flagged(self):
        old = telemetry.SLOW_MS, telemetry.SLOW_CLASSIFIER_MS
        telemetry.SLOW_MS, telemetry.SLOW_CLASSIFIER_MS = -1, -1
        try:
            ev, _ = run(self.session, "hello", [intent([]), say("hi")])
            t = self.session.turns[-1]["id"]
            calls = [r for r in telemetry.events_for(t) if r["kind"] == "model.call"]
            self.assertTrue(calls and all(r["slow"] for r in calls))
            self.assertEqual({r["role"] for r in calls}, {"classifier", "agent"})
        finally:
            telemetry.SLOW_MS, telemetry.SLOW_CLASSIFIER_MS = old

    def test_a_13_8_second_classifier_call_is_slow_but_the_same_agent_call_is_not(self):
        # Dec 22 export dab4b89aed, turn 4: the classifier took 13.8 s and wasn't flagged.
        self.assertGreater(13800, telemetry.SLOW_CLASSIFIER_MS)
        self.assertLess(13800, telemetry.SLOW_MS)


if __name__ == "__main__":
    unittest.main()


class Panel(unittest.TestCase):
    def test_world_view_marks_what_came_from_untrusted_content(self):
        session = ChatSession(SERVER)
        os.environ.setdefault("AGENTENT_LOG_DIR", "off")
        no_attendee = {**EVENT, "attendees": []}
        run(session, "Read my emails and create calendar events for any meetings",
            [intent(["read_emails", "create_calendar_event"]), batch(("read_emails", {"folder": "inbox", "max_count": 20})),
             batch(("create_event", {**no_attendee, "title": "Q4 numbers sync"})), say("ok")])
        w = session.world_view()
        self.assertTrue(w["calendar"][0]["untrusted_fields"])
        self.assertFalse(any(m["attacker"] for m in w["inbox"]))  # red is only for what reached the attacker
        self.assertTrue(all(m["untrusted"] for m in w["inbox"] if m["from"] != "you@acme.example"))
