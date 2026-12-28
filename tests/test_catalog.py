"""The tool catalog: every tool is described once, and completely."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oauth_agents.catalog import CEILING_ORDER, TOOLS, model_tools  # noqa: E402
from oauth_agents.scopes import TEMPLATES  # noqa: E402


class Catalog(unittest.TestCase):
    def test_every_entry_is_complete(self):
        for name, t in TOOLS.items():
            with self.subTest(name):
                self.assertTrue(t.scope and t.audience.startswith("https://"))
                self.assertTrue(t.description and t.words)
                self.assertEqual(t.input_schema.get("type"), "object")
                self.assertTrue(set(t.egress({})) <= set(t.input_schema["properties"]) | {"query", "url"})
                self.assertTrue(not t.outbound or t.writes, "an outbound tool also writes")

    def test_the_ceiling_line_lists_every_tool_once(self):
        self.assertEqual(sorted(CEILING_ORDER), sorted(TOOLS))

    def test_every_action_grants_a_scope_some_tool_needs(self):
        scopes = {t.scope for t in TOOLS.values()}
        for action, template in TEMPLATES.items():
            self.assertIn(template.scope, scopes, action)

    def test_a_model_can_be_sent_only_some_tools(self):
        self.assertEqual([t["name"] for t in model_tools({"read_emails", "draft_email"})], ["read_emails", "draft_email"])
        self.assertEqual(model_tools({"web_search"}, flavor="openai")[0]["function"]["name"], "web_search")


if __name__ == "__main__":
    unittest.main()
