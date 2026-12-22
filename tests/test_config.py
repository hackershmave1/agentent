"""Settings from .env: the real stack is the default, and a missing key is a clear stop."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oauth_agents import config  # noqa: E402

KEYS = ("AGENTENT_PROVIDER", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "OPENROUTER_API_KEY",
        "AGENTENT_MODEL", "AGENTENT_CLASSIFIER_MODEL", "OAUTH_POC_MODEL", "OAUTH_POC_CLASSIFIER_MODEL")


def env(**kw):
    clean = {k: v for k, v in os.environ.items() if k not in KEYS}
    clean.update(kw)
    return mock.patch.dict(os.environ, clean, clear=True)


class Provider(unittest.TestCase):
    def test_no_keys_is_a_clear_stop_not_a_fallback(self):
        with env(), self.assertRaises(config.SetupError) as e:
            config.provider()
        self.assertIn(".env", str(e.exception))
        self.assertIn("--agent scripted", str(e.exception))

    def test_claude_key_gives_the_claude_defaults(self):
        with env(ANTHROPIC_API_KEY="sk-test"):
            p = config.provider()
        self.assertEqual((p.name, p.model, p.classifier_model), ("claude", "claude-opus-5-5", "claude-haiku-5-5"))

    def test_openrouter_needs_a_model(self):
        with env(OPENROUTER_API_KEY="or-test"), self.assertRaises(config.SetupError):
            config.provider()
        with env(OPENROUTER_API_KEY="or-test", AGENTENT_MODEL="vendor/model"):
            p = config.provider()
        self.assertEqual((p.name, p.model, p.classifier_model), ("openrouter", "vendor/model", "vendor/model"))

    def test_provider_setting_wins_over_key_order(self):
        with env(ANTHROPIC_API_KEY="sk-test", OPENROUTER_API_KEY="or-test", AGENTENT_PROVIDER="openrouter",
                 AGENTENT_MODEL="vendor/model"):
            self.assertEqual(config.provider().name, "openrouter")

    def test_env_file_loads_but_never_overrides_the_shell(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / ".env"
            f.write_text("ANTHROPIC_API_KEY=from-file\nAGENTENT_MODEL=claude-sonnet-5-6\n")
            with env(AGENTENT_MODEL="from-shell"), mock.patch.object(config, "ENV_FILE", f):
                config.load_env()
                self.assertEqual(os.environ["ANTHROPIC_API_KEY"], "from-file")
                self.assertEqual(os.environ["AGENTENT_MODEL"], "from-shell")


class GitIgnore(unittest.TestCase):
    def test_env_is_ignored_and_example_is_not(self):
        lines = (config.ROOT / ".gitignore").read_text().split()
        self.assertIn(".env", lines)
        self.assertTrue((config.ROOT / ".env.example").exists())


if __name__ == "__main__":
    unittest.main()
