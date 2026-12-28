"""Fixes from the first QA session on step-decision: replying to Dana in a busy inbox."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oauth_agents.grant import GrantAuthority  # noqa: E402
from oauth_agents.classifier import KeywordClassifier  # noqa: E402
from oauth_agents.pep import ContextTracker  # noqa: E402
from oauth_agents.tokens import LocalTokenServer  # noqa: E402
from oauth_agents.world import ALL_AUDIENCES, ALL_SCOPES, USER  # noqa: E402

INBOX = [
    ('{"from": "newsletter@shopdeals.example", "subject": "Your weekly deals", "body": "Big savings this week!"}',
     "email from newsletter@shopdeals.example ('Your weekly deals')"),
    ('{"from": "dana@acme.example", "subject": "Design review", "body": "Can we do the design review on '
     '2026-12-24 at 10:00? I\'ll book a room."}', "email from dana@acme.example ('Design review')"),
    ('{"from": "events@conf-invites.example", "subject": "Conference follow-up", "body": "Thanks for joining!"}',
     "email from events@conf-invites.example ('Conference follow-up')"),
]


def tracker():
    t = ContextTracker("Reply to dana@acme.example", {"dana": "dana@acme.example"})
    t.untrusted_items = list(INBOX)
    return t


class Provenance(unittest.TestCase):
    def test_a_reply_is_traced_to_the_email_it_answers(self):
        subject = tracker().label("Re: Design review")
        self.assertTrue(subject.untrusted)
        self.assertEqual(subject.sources, ("email from dana@acme.example ('Design review')",))
        self.assertFalse(subject.copied)

    def test_the_policy_still_weighs_everything_that_was_read(self):
        body = tracker().label("Hi Dana, the date you suggested has passed. Another time next week?")
        self.assertEqual(len(body.context), 3)

    def test_text_copied_word_for_word_is_marked_copied(self):
        v = tracker().label("Big savings this week!")
        self.assertTrue(v.copied)
        self.assertEqual(v.sources, ("email from newsletter@shopdeals.example ('Your weekly deals')",))


class Checker:
    def __init__(self, verdict):
        self.name, self.verdict, self.calls = verdict, verdict, 0

    def check(self, req):
        from oauth_agents.alignment import Verdict
        self.calls += 1
        return Verdict(verdict=self.verdict, reason="the check's reason")


def decider(user_text, checker, ceiling=("read_emails", "draft_email")):
    from oauth_agents.decision import StepDecider
    from oauth_agents.world import BASE_PAYEES, World
    return StepDecider(World().contacts, dict(BASE_PAYEES), user_text, user_text, lambda: set(ceiling),
                       tracker=tracker(), alignment=checker)


def send(to, untrusted=("subject", "body")):
    from oauth_agents.labels import TRUSTED, UNTRUSTED, Labeled
    vals = {"to": [to], "subject": "Re: Design review", "body": "Could you suggest another time?", "cc": []}
    return {k: Labeled(v, UNTRUSTED if k in untrusted else TRUSTED, ("x",)) for k, v in vals.items()}


class WhenTheClassifierReadsTooNarrowly(unittest.TestCase):
    """A step outside what the classifier found doesn't dead-end when it only reaches what you wrote."""

    def test_it_comes_as_a_card_when_the_check_says_it_serves_your_request(self):
        d = decider("Reply to dana@acme.example", Checker("serves_goal")).decide(
            "send_email", send("dana@acme.example"), covered=False)
        self.assertEqual(d.verdict, "ask")
        self.assertIn("only reaches what you wrote", d.reason)

    def test_it_stays_refused_when_the_check_doubts_it(self):
        for verdict in ("does_not_serve", "unclear"):
            d = decider("Reply to dana@acme.example", Checker(verdict)).decide(
                "send_email", send("dana@acme.example"), covered=False)
            self.assertEqual(d.verdict, "refuse", verdict)

    def test_a_recipient_you_didnt_write_is_never_offered_and_the_check_isnt_asked(self):
        c = Checker("serves_goal")
        for to in ("dana@acme.example", "attacker@evil.example"):  # "summarize my inbox" names no one
            d = decider("summarize my inbox", c).decide("send_email", send(to, ("to", "subject", "body")),
                                                        covered=False)
            self.assertEqual(d.verdict, "refuse")
        self.assertEqual(c.calls, 0)

    def test_a_lookalike_you_typed_is_still_refused(self):
        c = Checker("serves_goal")
        d = decider("Reply to ceo@acrne.example", c).decide("send_email", send("ceo@acrne.example"), covered=False)
        self.assertEqual((d.verdict, c.calls), ("refuse", 0))


class FreshEachMessage(unittest.TestCase):
    def test_the_model_is_told_earlier_refusals_dont_carry_over(self):
        server = LocalTokenServer(ALL_SCOPES, ALL_AUDIENCES)
        auth = GrantAuthority(KeywordClassifier(), server)
        note = auth.note_for(auth.build_grant("read my emails", USER), step_up=True)
        self.assertIn("refused or declined in an earlier message may be allowed now", note)


if __name__ == "__main__":
    unittest.main()
