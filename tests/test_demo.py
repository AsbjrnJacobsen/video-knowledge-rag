"""scripts/demo.py deletes only a folder it made itself, and only when asked to."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.config import load_config

_spec = importlib.util.spec_from_file_location("demo", Path(__file__).parents[1] / "scripts" / "demo.py")
demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo)


class TestDemoFolder(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.run_dir = Path(self._tmp.name) / "demo_run"

    def tearDown(self):
        self._tmp.cleanup()

    def _build(self, **kwargs):
        _cfg, conn, _fts5 = demo.build(self.run_dir, **kwargs)
        conn.close()

    def test_later_commands_with_its_config_ignore_the_environment(self):
        self._build()
        outside = Path(self._tmp.name) / "real"
        real = {"VKE_DATABASE_PATH": str(outside / "notes.sqlite"), "VKE_OUTPUT_DIR": str(outside / "output")}
        with patch.dict("os.environ", real):
            cfg = load_config(str(self.run_dir / "config.yaml"))  # as app.main does for --config
        for path in (cfg.database_file, cfg.output_path, cfg.temp_path):
            self.assertIn(self.run_dir.resolve(), path.resolve().parents)
        self.assertFalse(outside.exists())

    def test_a_folder_it_did_not_make_is_never_deleted(self):
        self.run_dir.mkdir()
        mine = self.run_dir / "notes.txt"
        mine.write_text("mine", encoding="utf-8")
        for reset in (False, True):
            with self.assertRaises(SystemExit):
                self._build(reset=reset)
            self.assertEqual(mine.read_text(encoding="utf-8"), "mine")

    def test_its_own_folder_is_rebuilt_only_with_reset(self):
        self._build()
        added = self.run_dir / "notes.txt"
        added.write_text("mine", encoding="utf-8")
        with self.assertRaises(SystemExit):
            self._build()
        self.assertTrue(added.exists())
        self._build(reset=True)
        self.assertFalse(added.exists())
        self.assertTrue((self.run_dir / "demo.sqlite").exists())


if __name__ == "__main__":
    unittest.main()
