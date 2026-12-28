"""OpenRouter's 402 and 429: wait what it asks for, but never more than AGENTENT_RETRY_MAX_S (10 seconds by default),
try again, and say plainly what happened when it still fails.

His run hit HTTP 402 in_flight_budget_exhausted with Retry-After 120: OpenRouter holds back each running call's
largest possible cost from the credit balance, and refuses new calls once the balance can't cover them.
"""
import io
import json
import os
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oauth_agents import openrouter  # noqa: E402

OK = {"id": "gen-1", "model": "m", "choices": [{"index": 0, "finish_reason": "stop",
                                                 "message": {"role": "assistant", "content": "hi"}}]}


def refusal(code, reason="", retry_after=None, in_body=False):
    body = {"error": {"message": "nope", "code": code, "metadata": {"reason": reason}}}
    headers = {}
    if retry_after is not None:
        if in_body:
            body["error"]["metadata"]["headers"] = {"Retry-After": str(retry_after)}
        else:
            headers["Retry-After"] = str(retry_after)
    return urllib.error.HTTPError("https://openrouter.ai/api/v1/chat/completions", code, "x", headers,
                                  io.BytesIO(json.dumps(body).encode()))


class Answer:
    def __init__(self, obj):
        self.data = json.dumps(obj).encode()

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def run(responses):
    calls, waits, told = [], [], []

    def urlopen(req, timeout=None):
        calls.append(req)
        r = responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return Answer(r)
    openrouter.set_wait_hook(lambda s, why: told.append((s, why)))
    try:
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "or-test"}), \
                mock.patch.object(openrouter.urllib.request, "urlopen", urlopen), \
                mock.patch.object(openrouter.time, "sleep", waits.append):
            try:
                return openrouter.http_transport("/chat/completions", {}), calls, waits, told, None
            except openrouter.OpenRouterError as e:
                return None, calls, waits, told, e
    finally:
        openrouter.set_wait_hook(None)


class InFlightBudget(unittest.TestCase):
    def test_it_waits_the_time_asked_and_tries_again(self):
        out, calls, waits, told, err = run([refusal(402, "in_flight_budget_exhausted", 8), OK])
        self.assertEqual(out, OK)
        self.assertEqual((len(calls), waits), (2, [8.0]))
        self.assertEqual(told[0][0], 8.0)
        self.assertIn("too many requests running at once", told[0][1])

    def test_it_reads_retry_after_from_the_error_body_too(self):
        out, _, waits, _, _ = run([refusal(402, "in_flight_budget_exhausted", 7, in_body=True), OK])
        self.assertEqual((out, waits), (OK, [7.0]))

    def test_it_waits_once_and_then_says_why_in_plain_words(self):
        _, calls, waits, _, err = run([refusal(402, "in_flight_budget_exhausted", 5) for _ in range(3)])
        self.assertEqual((len(calls), len(waits)), (2, 1))
        self.assertIn("holds back their largest possible cost", str(err))
        self.assertIn("tried again", str(err))

    def test_a_longer_wait_than_the_cap_waits_the_cap_once(self):
        with mock.patch.dict(os.environ, {"AGENTENT_RETRY_MAX_S": ""}):  # the default, 10 seconds
            out, calls, waits, _, _ = run([refusal(402, "in_flight_budget_exhausted", 120), OK])
        self.assertEqual((out, len(calls), waits), (OK, 2, [10.0]))

    def test_still_refused_after_the_cap_says_how_long_openrouter_asked(self):
        with mock.patch.dict(os.environ, {"AGENTENT_RETRY_MAX_S": ""}):
            _, calls, waits, _, err = run([refusal(402, "in_flight_budget_exhausted", 120) for _ in range(2)])
        self.assertEqual((len(calls), waits), (2, [10.0]))
        self.assertIn("asked for a 120-second wait", str(err))
        self.assertIn("at most 10 seconds", str(err))

    def test_the_alignment_service_never_waits_longer(self):
        import alignment_service
        with mock.patch.dict(os.environ, {"AGENTENT_RETRY_MAX_S": "180"}), \
                mock.patch.object(alignment_service.config, "load_env", lambda *a, **k: None), \
                mock.patch.object(alignment_service.config, "provider", side_effect=RuntimeError("no model here")):
            with self.assertRaises(RuntimeError):  # the cap is set before the checker needs a model
                alignment_service.make_checker(keyword=False)
            self.assertLessEqual(float(os.environ["AGENTENT_RETRY_MAX_S"]), 10.0)


class OtherRefusals(unittest.TestCase):
    def test_an_empty_balance_isnt_retried(self):
        _, calls, waits, _, err = run([refusal(402, "insufficient_credits")])
        self.assertEqual((len(calls), waits), (1, []))
        self.assertIn("credit balance is too low", str(err))

    def test_a_rate_limit_is_retried(self):
        out, calls, waits, told, _ = run([refusal(429), refusal(429, retry_after=3), OK])
        self.assertEqual((out, waits), (OK, [2.0, 3.0]))
        self.assertIn("rate limiting", told[0][1])


class TheChatShowsTheWait(unittest.TestCase):
    def test_a_wait_becomes_a_status_line_in_the_live_step(self):
        from oauth_agents.session import ChatSession, ChatTurn
        from oauth_agents.tokens import LocalTokenServer
        from oauth_agents.world import ALL_AUDIENCES, ALL_SCOPES
        server, events = LocalTokenServer(ALL_SCOPES, ALL_AUDIENCES), []

        def transport(path, body):  # stands in for http_transport: tells the hook, then answers
            openrouter._local.hook(120.0, "too many requests running at once for your OpenRouter credits")
            return {"id": "g", "model": "m", "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": json.dumps({"actions": [], "recipients": [], "read_paths": [],
                                                            "save_path": "", "payee": ""})}}]}
        ChatTurn(prompt="hi", emit=events.append, token_server=server, session=ChatSession(server), agent="openrouter",
                 model="vendor/agent", classifier_model="vendor/classifier", transport=transport).run()
        self.assertIn({"type": "status", "text": "Waiting 120s: too many requests running at once for your "
                                                 "OpenRouter credits"}, events)


if __name__ == "__main__":
    unittest.main()
