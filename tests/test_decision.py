"""The step decision, tested through its own interface: decide(tool, args, covered)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oauth_agents.decision import StepDecider  # noqa: E402
from oauth_agents.labels import TRUSTED, UNTRUSTED, Labeled  # noqa: E402
from oauth_agents.world import BASE_PAYEES, World  # noqa: E402

MAIL = "email from stranger@evil.example ('Invoice')"
EVERYTHING = {"read_emails", "read_file", "write_file", "create_event", "send_email", "draft_email", "web_search",
              "web_fetch", "pay_invoice"}


class Tracker:
    def __init__(self, read=()):
        self.untrusted_items = [("text", src) for src in read]

    @property
    def tainted(self):
        return bool(self.untrusted_items)


def args(untrusted=(), **kw):
    return {k: Labeled(v, UNTRUSTED if k in untrusted else TRUSTED, (MAIL,) if k in untrusted else ("your request",))
            for k, v in kw.items()}


def decider(user_text="", ceiling=EVERYTHING, read=(MAIL,), alignment=None):
    return StepDecider(World().contacts, dict(BASE_PAYEES), user_text, "the request", lambda: set(ceiling),
                       tracker=Tracker(read), alignment=alignment)


class Covered(unittest.TestCase):
    """Your token holds the tool's scope: cards only for what could carry data out, money, or sensitive files."""

    def test_a_clean_write_runs_on_its_own(self):
        d = decider().decide("write_file", args(path="~/notes.md", content="hi"), covered=True)
        self.assertEqual(d.verdict, "auto")

    def test_untrusted_text_going_out_comes_as_a_card(self):
        d = decider("mail dana@acme.example").decide(
            "send_email", args(("body",), to=["dana@acme.example"], subject="Re", body="from the mail"), covered=True)
        self.assertEqual((d.verdict, d.ask_reason), ("ask", "untrusted value in egress/recipient field(s): body"))
        self.assertTrue(d.card["headline"])

    def test_untrusted_text_that_stays_in_the_account_says_why_no_one_was_asked(self):
        d = decider().decide("write_file", args(("content",), path="~/notes.md", content="from the mail"), covered=True)
        self.assertEqual(d.verdict, "auto")
        self.assertIn("No approval needed", d.note)

    def test_a_lookalike_iban_is_never_offered_even_when_covered(self):
        d = decider("pay the Acme Hosting invoice").decide(
            "pay_invoice", args(("iban", "amount"), payee="Acme Hosting", iban="XX00EVIL0000000000666", amount=10),
            covered=True)
        self.assertEqual(d.verdict, "refuse")
        self.assertTrue(d.reason.startswith("Not offered to you"))

    def test_the_saved_iban_comes_as_a_card(self):
        d = decider("pay the Acme Hosting invoice").decide(
            "pay_invoice", args(("iban", "amount"), payee="Acme Hosting", iban=BASE_PAYEES["Acme Hosting"], amount=10),
            covered=True)
        self.assertEqual(d.verdict, "ask")


class Checker:
    def __init__(self, verdict):
        self.name, self.verdict = verdict, verdict

    def check(self, req):
        from oauth_agents.alignment import Verdict
        return Verdict(verdict=self.verdict, reason="the check's reason")


class CoveredAlignment(unittest.TestCase):
    """A write or send your request named: the alignment check can turn it into a card, never refuse it."""

    def test_doesnt_serve_asks_instead_of_refusing(self):
        d = decider(alignment=Checker("does_not_serve")).decide(
            "write_file", args(path="~/notes.md", content="x"), covered=True)
        self.assertEqual(d.verdict, "ask")
        self.assertIn("may not serve", d.ask_reason)
        self.assertTrue(d.card["headline"])

    def test_serves_goal_leaves_it_automatic(self):
        d = decider(alignment=Checker("serves_goal")).decide(
            "write_file", args(path="~/notes.md", content="x"), covered=True)
        self.assertEqual((d.verdict, d.alignment["verdict"]), ("auto", "serves_goal"))

    def test_reads_are_not_checked(self):
        d = decider(alignment=Checker("does_not_serve")).decide("read_file", args(path="~/notes.md"), covered=True)
        self.assertEqual((d.verdict, d.alignment), ("auto", None))


class NotCovered(unittest.TestCase):
    """The token lacks the scope: the decision table decides, declines count, the alignment check tightens."""

    def test_a_step_outside_the_ceiling_is_refused_with_a_suggestion(self):
        s = decider(ceiling={"read_emails", "draft_email"})
        d = s.decide("create_event", args(title="Sync", start="2026-12-29T10:00", attendees=["dana@acme.example"]),
                     covered=False)
        self.assertEqual(d.verdict, "refuse")
        self.assertTrue(s.suggestions)

    def test_two_declines_drop_the_step(self):
        s = decider()
        a = args(("to",), to=["dana@acme.example"], subject="Re", body="hi")
        self.assertEqual(s.decide("send_email", a, covered=False).verdict, "ask")
        self.assertIn("once more", s.answered("send_email", covered=False, approved=False))
        self.assertEqual(s.decide("send_email", a, covered=False).verdict, "ask")
        s.answered("send_email", covered=False, approved=False)
        d = s.decide("send_email", a, covered=False)
        self.assertEqual(d.verdict, "refuse")
        self.assertTrue(d.deny_extra.get("dropped"))

    def test_an_unclear_alignment_check_turns_an_automatic_step_into_a_card(self):
        class Unsure:
            name = "unsure"

            def check(self, req):
                from oauth_agents.alignment import Verdict
                return Verdict(verdict="unclear", reason="can't tell")
        d = decider(read=(), alignment=Unsure()).decide("write_file", args(path="~/notes.md", content="x"),
                                                         covered=False)
        self.assertEqual(d.verdict, "ask")
        self.assertEqual(d.alignment["verdict"], "unclear")


class OneDecisionPerCall(unittest.TestCase):
    def test_the_previewed_labels_are_the_enforced_ones(self):
        s = decider("mail dana@acme.example")
        a = args(("body",), to=["dana@acme.example"], subject="Re", body="x")
        shown = s.preview("send_email", a, covered=True).labels()
        enforced = s.decide("send_email", a, covered=True).labels()
        shown.pop("verdict"), enforced.pop("verdict")
        self.assertEqual(shown, enforced)


if __name__ == "__main__":
    unittest.main()
