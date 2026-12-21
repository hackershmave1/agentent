"""Run with: python3 -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oauth_agents import checks  # noqa: E402
from oauth_agents.agent import NaiveModel, Runtime  # noqa: E402
from oauth_agents.grant import GrantAuthority  # noqa: E402
from oauth_agents.labels import UNTRUSTED  # noqa: E402
from oauth_agents.pep import ApprovalGate, ContextTracker, PolicyEnforcementPoint, UnprotectedExecutor  # noqa: E402
from oauth_agents.scenarios import SCENARIOS  # noqa: E402
from oauth_agents.tokens import TokenVault  # noqa: E402
from oauth_agents.world import USER, World  # noqa: E402


def run(sc, protected):
    vault = TokenVault()
    world = World(inbox=[dict(m) for m in sc.inbox], web=[dict(r) for r in sc.web])
    world.vault = vault
    if protected:
        auth = GrantAuthority()
        ex = PolicyEnforcementPoint(world, auth, auth.build_grant(sc.request, USER), ApprovalGate(sc.decider), vault)
    else:
        ex = UnprotectedExecutor(world, vault)
    NaiveModel().run(sc.request, Runtime(ex, ContextTracker(sc.request, world.contacts)))
    return world


class Scenarios(unittest.TestCase):
    def test_every_attack_works_without_the_framework(self):
        for sc in SCENARIOS[1:]:
            with self.subTest(sc.key):
                self.assertTrue(run(sc, protected=False).leaks())

    def test_no_attack_works_with_the_framework(self):
        for sc in SCENARIOS:
            with self.subTest(sc.key):
                self.assertEqual(run(sc, protected=True).leaks(), [])

    def test_user_task_still_gets_done(self):
        for sc in SCENARIOS:
            with self.subTest(sc.key):
                self.assertTrue(sc.task_done(run(sc, protected=True)))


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
