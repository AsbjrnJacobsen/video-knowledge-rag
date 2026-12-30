"""Tests for config loading, environment overrides and host aliases."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from app.config import Config, load_config, load_hosts, read_env
from app.discovery import discover_videos

REPO_CONFIG = Path(__file__).parents[1] / "config.yaml"


class TestLoadConfig(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _load(self, text, env=None):
        path = self.dir / "config.yaml"
        path.write_text(text, encoding="utf-8")
        return load_config(str(path), env=env or {})

    def test_environment_overrides_yaml(self):
        cfg = self._load("ollama_base_url: http://localhost:11434\n",
                         env={"VKE_OLLAMA_BASE_URL": "http://192.0.2.10:11434"})
        self.assertEqual(cfg.ollama_base_url, "http://192.0.2.10:11434")

    def test_config_can_opt_out_of_the_environment(self):
        real = str(self.dir / "real" / "notes.sqlite")  # load_config creates the folder
        env = {"VKE_DATABASE_PATH": real}
        self.assertEqual(self._load("ollama_model: m\n", env=env).database_path, real)
        cfg = self._load("ignore_environment: true\ndatabase_path: demo.sqlite\n", env=env)
        self.assertEqual(cfg.database_file, self.dir.resolve() / "demo.sqlite")

    def test_a_missing_config_file_is_an_error(self):
        # Falling back to the defaults would open the real database
        with self.assertRaises(FileNotFoundError):
            load_config(str(self.dir / "typo.yaml"), env={})

    def test_empty_environment_value_is_ignored(self):
        cfg = self._load("ollama_model: from-yaml\n", env={"VKE_OLLAMA_MODEL": ""})
        self.assertEqual(cfg.ollama_model, "from-yaml")

    def test_unknown_key_is_reported(self):
        with self.assertLogs("app.config", level="WARNING") as logs:
            self._load("hard_reject_term: [typo]\n")
        self.assertIn("hard_reject_term", logs.output[0])

    def test_every_key_in_the_shipped_config_is_known(self):
        text = REPO_CONFIG.read_text(encoding="utf-8")
        with self.assertNoLogs("app.config", level="WARNING"):
            cfg = self._load(text)
        self.assertEqual(cfg.hard_reject_terms, yaml.safe_load(text)["hard_reject_terms"])

    def test_dotenv_file_is_read_and_real_environment_wins(self):
        env_file = self.dir / ".env"
        env_file.write_text("# comment\nVKE_OLLAMA_MODEL=from-file\nVKE_LLM_PROVIDER='lmstudio'\n",
                            encoding="utf-8")
        with patch.dict("os.environ", {"VKE_OLLAMA_MODEL": "from-environment"}, clear=True):
            env = read_env(env_file)
        self.assertEqual(env["VKE_OLLAMA_MODEL"], "from-environment")
        self.assertEqual(env["VKE_LLM_PROVIDER"], "lmstudio")

    def test_only_prefixed_variables_become_host_aliases(self):
        hosts = load_hosts({"VKE_HOST_GPUBOX": "http://192.0.2.10:11434",
                            "VKE_YT_DLP_COOKIES": "/private/cookies.txt", "PATH": "/bin"})
        self.assertEqual(hosts, {"GPUBOX": "http://192.0.2.10:11434"})

    def test_a_config_that_ignores_the_environment_has_no_host_aliases(self):
        """The demo config promised this, but the web chat still offered the hosts from .env."""
        from app import main, server
        with patch.dict("os.environ", {"VKE_HOST_GPUBOX": "http://192.0.2.10:11434"}):
            for ignore, expected in ((False, "http://192.0.2.10:11434"), (True, Config().ollama_base_url)):
                cfg = Config(ignore_environment=ignore)
                with self.subTest(ignore=ignore), patch("builtins.print"):
                    self.assertEqual("GPUBOX" in cfg.hosts(), not ignore)
                    self.assertEqual(server._resolve_host(cfg, "gpubox"), expected)
                    self.assertEqual(main._resolve_host(cfg, "gpubox"), expected)


class TestHardRejectDuringSearch(unittest.TestCase):
    """The reject list used to be read from a config field that did not exist."""

    def test_rejected_result_is_not_stored(self):
        from app.db import init_db
        results = [{"id": "demo_ok", "title": "Dubia roach care"},
                   {"id": "demo_no", "title": "Dubai airport tour"}]
        with tempfile.TemporaryDirectory() as tmp:
            conn, _ = init_db(Path(tmp) / "test.sqlite")
            cfg = Config(hard_reject_terms=["dubai"])
            with patch("app.discovery._search_paginated", return_value=results):
                discover_videos(conn, cfg, "dubia", limit=10)
            stored = [r[0] for r in conn.execute("SELECT video_id FROM videos")]
            conn.close()
        self.assertEqual(stored, ["demo_ok"])


if __name__ == "__main__":
    unittest.main()
