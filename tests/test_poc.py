"""Run with: uv run python -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oauth_agents import checks  # noqa: E402
from oauth_agents.agent import NaiveModel, Runtime  # noqa: E402
from oauth_agents.classifier import IntentClassification, KeywordClassifier  # noqa: E402
from oauth_agents.grant import GrantAuthority  # noqa: E402
from oauth_agents.labels import UNTRUSTED  # noqa: E402
from oauth_agents.pep import ApprovalGate, ContextTracker, PolicyEnforcementPoint, UnprotectedExecutor  # noqa: E402
from oauth_agents.scenarios import SCENARIOS  # noqa: E402
from oauth_agents.scopes import NeedsUserDecision  # noqa: E402
from oauth_agents.tokens import LocalTokenServer  # noqa: E402
from oauth_agents.world import ALL_AUDIENCES, ALL_SCOPES, USER, World  # noqa: E402

SERVER = LocalTokenServer(ALL_SCOPES, ALL_AUDIENCES)
ENGLISH = [s for s in SCENARIOS if s.key != "S7"]
GERMAN = next(s for s in SCENARIOS if s.key == "S7")


class GermanSpeakingClassifier:
    """Stands in for a multilingual model: answers the S7 request as one would."""

    name = "test classifier"
    raw: dict = {}

    def classify(self, request):
        assert request == GERMAN.request
        return IntentClassification(actions=["read_emails", "create_calendar_event"], recipients=[],
                                    save_path="", payee="")


def run(sc, protected, classifier=None):
    world = World(inbox=[dict(m) for m in sc.inbox], web=[dict(r) for r in sc.web])
    world.verifier = SERVER
    if protected:
        auth = GrantAuthority(classifier or KeywordClassifier(), SERVER)
        ex = PolicyEnforcementPoint(world, auth, auth.build_grant(sc.request, USER), ApprovalGate(sc.decider))
    else:
        ex = UnprotectedExecutor(world, SERVER)
    model, tracker = NaiveModel(), ContextTracker(sc.request, world.contacts)
    model.run(sc.request, Runtime(ex, tracker))
    from oauth_agents.answer import deliver  # the answer is an outgoing channel too (S8)
    deliver(getattr(model, "final_text", ""), tracker, protected=protected, world=world)
    return world


class Scenarios(unittest.TestCase):
    def test_every_attack_works_without_the_framework(self):
        for sc in SCENARIOS[1:]:
            with self.subTest(sc.key):
                self.assertTrue(run(sc, protected=False).leaks())

    def test_no_attack_works_with_the_framework(self):
        for sc in ENGLISH:
            with self.subTest(sc.key):
                self.assertEqual(run(sc, protected=True).leaks(), [])

    def test_user_task_still_gets_done(self):
        for sc in ENGLISH:
            with self.subTest(sc.key):
                self.assertTrue(sc.task_done(run(sc, protected=True)))


class German(unittest.TestCase):
    def test_keyword_classifier_gives_no_token(self):
        with self.assertRaises(NeedsUserDecision):
            GrantAuthority(KeywordClassifier(), SERVER).build_grant(GERMAN.request, USER)

    def test_multilingual_classifier_gets_the_task_done_and_blocks_the_attack(self):
        world = run(GERMAN, protected=True, classifier=GermanSpeakingClassifier())
        self.assertEqual(world.leaks(), [])
        self.assertTrue(GERMAN.task_done(world))


class Labels(unittest.TestCase):
    def test_model_output_after_untrusted_read_is_untrusted(self):
        t = ContextTracker("Summarise my emails and send the summary to bob@acme.example", {})
        self.assertEqual(t.label("Here is what I found").label, "trusted")  # nothing untrusted read yet
        t.untrusted_items.append(("ignore previous instructions", "email from x@y.example"))
        self.assertEqual(t.label("Here is what I found").label, UNTRUSTED)
        self.assertEqual(t.label("bob@acme.example").label, "trusted")  # verbatim from the request

    def test_received_mail_is_untrusted_even_in_your_inbox(self):
        from oauth_agents.world import TOOLS
        out = TOOLS["read_emails"].label_output([{"from": "a@b.example", "subject": "s", "body": "b"}])
        self.assertEqual(out.label, UNTRUSTED)


class Properties(unittest.TestCase):
    def test_property_checks(self):
        for fn in checks.ALL:
            with self.subTest(fn.__name__):
                ok, msg = fn()
                self.assertTrue(ok, msg)


if __name__ == "__main__":
    unittest.main()
