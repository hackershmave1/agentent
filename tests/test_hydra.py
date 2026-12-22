"""Runs the scenarios against a real Ory Hydra. Skipped unless Hydra is reachable.

Start it with `docker compose up -d hydra`, then run the tests as usual.
"""
import os
import sys
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oauth_agents.agent import NaiveModel, Runtime  # noqa: E402
from oauth_agents.classifier import KeywordClassifier  # noqa: E402
from oauth_agents.grant import GrantAuthority  # noqa: E402
from oauth_agents.pep import ApprovalGate, ContextTracker, PolicyEnforcementPoint  # noqa: E402
from oauth_agents.scenarios import SCENARIOS  # noqa: E402
from oauth_agents.tokens import HydraTokenServer, LocalTokenServer, TokenError  # noqa: E402
from oauth_agents.world import ALL_AUDIENCES, ALL_SCOPES, MAIL_API, USER, World  # noqa: E402

PUBLIC = os.environ.get("HYDRA_PUBLIC_URL", "http://127.0.0.1:4444")


def hydra_up() -> bool:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(PUBLIC + "/health/ready", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


@unittest.skipUnless(hydra_up(), "Ory Hydra is not running (docker compose up -d hydra)")
class Hydra(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HydraTokenServer(ALL_SCOPES, ALL_AUDIENCES)

    def test_scenarios_blocked_with_hydra_tokens(self):
        for sc in SCENARIOS:
            if sc.key == "S7":
                continue
            with self.subTest(sc.key):
                world = World(inbox=[dict(m) for m in sc.inbox], web=[dict(r) for r in sc.web])
                world.verifier = self.server
                auth = GrantAuthority(KeywordClassifier(), self.server)
                pep = PolicyEnforcementPoint(world, auth, auth.build_grant(sc.request, USER), ApprovalGate(sc.decider))
                NaiveModel().run(sc.request, Runtime(pep, ContextTracker(sc.request, world.contacts)))
                self.assertEqual(world.leaks(), [])
                self.assertTrue(sc.task_done(world))

    def test_token_carries_only_the_requested_scopes(self):
        claims = self.server.verify(self.server.issue(["read:email:content"], [MAIL_API]))
        self.assertEqual(claims["scp"], ["read:email:content"])
        self.assertEqual(claims["aud"], [MAIL_API])
        self.assertLessEqual(claims["exp"] - claims["iat"], 900)

    def test_hydra_refuses_unregistered_scope(self):
        with self.assertRaises(TokenError):
            self.server.issue(["admin:everything"], [MAIL_API])

    def test_token_from_another_signer_is_rejected(self):
        other = LocalTokenServer(ALL_SCOPES, ALL_AUDIENCES).issue(ALL_SCOPES, ALL_AUDIENCES)
        with self.assertRaises(TokenError):
            self.server.verify(other)


if __name__ == "__main__":
    unittest.main()
