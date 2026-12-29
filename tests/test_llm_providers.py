"""Tests for LLM provider abstraction (Ollama + LM Studio)."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from io import BytesIO

from app.llm import (
    OllamaProvider,
    LMStudioProvider,
    get_provider,
    is_llm_available,
    generate_notes,
    _parse_combined_response,
)


# ---------------------------------------------------------------------------
# Fake HTTP helpers
# ---------------------------------------------------------------------------

def _fake_response(body: dict, status: int = 200):
    """Create a fake urllib response context manager."""
    raw = json.dumps(body).encode("utf-8")
    m = MagicMock()
    m.status = status
    m.read.return_value = raw
    m.__enter__ = lambda s: s
    m.__exit__ = MagicMock(return_value=False)
    return m


def _fake_urlopen_ok(status=200):
    """urlopen that returns 200 OK (availability check)."""
    resp = MagicMock()
    resp.status = status
    resp.__enter__ = lambda s: s
    resp.__exit__ = MagicMock(return_value=False)
    return resp


# ---------------------------------------------------------------------------
# Fake combined LLM response (all four sections)
# ---------------------------------------------------------------------------

_COMBINED_LLM_RESPONSE = """\
## SUMMARY

### Short Summary (2-3 sentences)
This video covers dubia roach breeding for reptile keepers.

### Detailed Summary (1-3 paragraphs)
The speaker explains colony setup, temperature management at 30°C (86°F), and gut-loading techniques.

## KNOWLEDGE

### Key Concepts
- Blaptica dubia require 28-32°C for active breeding
- Gut-loading with high-protein feed improves nutritional value

### Practical Takeaways
Maintain colony temperature at 30°C (86°F) and gut-load 24h before feeding.

## KEY_POINTS

1. Keep breeding colony at 30°C (86°F).
2. Separate males and females to control breeding rate.
3. Gut-load feeders 24 hours before offering to reptiles.

## ACTION_ITEMS

- [ ] Set up a thermostat-regulated enclosure at 30°C (86°F)
- [ ] Start gut-loading feeders the night before use
"""


# ---------------------------------------------------------------------------
# Fake Config
# ---------------------------------------------------------------------------

class FakeConfig:
    enable_llm_analysis = True
    llm_provider = "ollama"
    ollama_model = "llama3.1:8b"
    ollama_base_url = "http://localhost:11434"
    lmstudio_model = ""
    lmstudio_base_url = "http://localhost:1234"
    llm_max_transcript_chars = 12000
    llm_combined_max_tokens = 4096


# ---------------------------------------------------------------------------
# OllamaProvider
# ---------------------------------------------------------------------------

class TestOllamaProvider(unittest.TestCase):

    def setUp(self):
        self.provider = OllamaProvider("http://localhost:11434", "llama3.1:8b")

    def test_name_contains_model_and_url(self):
        self.assertIn("llama3.1:8b", self.provider.name)
        self.assertIn("11434", self.provider.name)

    def test_is_available_true(self):
        with patch("urllib.request.urlopen") as mock_open:
            mock_open.return_value = _fake_urlopen_ok(200)
            self.assertTrue(self.provider.is_available())

    def test_is_available_false_on_connection_error(self):
        with patch("urllib.request.urlopen", side_effect=Exception("refused")):
            self.assertFalse(self.provider.is_available())

    def test_generate_returns_text(self):
        response_body = {"response": "Here are the key points..."}
        with patch("urllib.request.urlopen", return_value=_fake_response(response_body)):
            result = self.provider.generate("Extract key points from this transcript.")
        self.assertEqual(result, "Here are the key points...")

    def test_generate_returns_none_on_empty_response(self):
        response_body = {"response": ""}
        with patch("urllib.request.urlopen", return_value=_fake_response(response_body)):
            result = self.provider.generate("prompt")
        self.assertIsNone(result)

    def test_generate_returns_none_on_network_error(self):
        import urllib.error
        with patch("urllib.request.urlopen",
                   side_effect=urllib.error.URLError("connection refused")):
            result = self.provider.generate("prompt")
        self.assertIsNone(result)

    def test_generate_uses_correct_endpoint(self):
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["url"] = req.full_url
            captured["data"] = json.loads(req.data.decode())
            return _fake_response({"response": "ok"})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.provider.generate("test prompt")

        self.assertIn("/api/generate", captured["url"])
        self.assertEqual(captured["data"]["model"], "llama3.1:8b")
        self.assertEqual(captured["data"]["prompt"], "test prompt")
        self.assertFalse(captured["data"]["stream"])

    def test_generate_passes_max_tokens(self):
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["data"] = json.loads(req.data.decode())
            return _fake_response({"response": "ok"})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.provider.generate("prompt", max_tokens=1024)

        self.assertEqual(captured["data"]["options"]["num_predict"], 1024)

    def test_generate_sends_system_prompt(self):
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["data"] = json.loads(req.data.decode())
            return _fake_response({"response": "ok"})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.provider.generate("prompt", system_prompt="You are an expert.")

        self.assertEqual(captured["data"]["system"], "You are an expert.")

    def test_generate_omits_system_when_not_given(self):
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["data"] = json.loads(req.data.decode())
            return _fake_response({"response": "ok"})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.provider.generate("prompt")

        self.assertNotIn("system", captured["data"])

    def test_generate_raises_context_overflow_on_http400(self):
        import urllib.error
        from app.llm import _ContextOverflowError
        with patch("urllib.request.urlopen",
                   side_effect=urllib.error.HTTPError(None, 400, "Bad Request", {}, None)):
            with self.assertRaises(_ContextOverflowError):
                self.provider.generate("prompt")

    def test_generate_default_temperature_is_0_3(self):
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["data"] = json.loads(req.data.decode())
            return _fake_response({"response": "ok"})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.provider.generate("prompt")

        self.assertEqual(captured["data"]["options"]["temperature"], 0.3)

    def test_generate_passes_custom_temperature(self):
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["data"] = json.loads(req.data.decode())
            return _fake_response({"response": "ok"})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.provider.generate("prompt", temperature=0.0)

        self.assertEqual(captured["data"]["options"]["temperature"], 0.0)

    def test_generate_omits_top_p_top_k_repeat_penalty_when_unset(self):
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["data"] = json.loads(req.data.decode())
            return _fake_response({"response": "ok"})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.provider.generate("prompt")

        self.assertNotIn("top_p", captured["data"]["options"])
        self.assertNotIn("top_k", captured["data"]["options"])
        self.assertNotIn("repeat_penalty", captured["data"]["options"])

    def test_generate_passes_top_p_top_k_repeat_penalty_when_set(self):
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["data"] = json.loads(req.data.decode())
            return _fake_response({"response": "ok"})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.provider.generate("prompt", top_p=0.9, top_k=40, repeat_penalty=1.1)

        self.assertEqual(captured["data"]["options"]["top_p"], 0.9)
        self.assertEqual(captured["data"]["options"]["top_k"], 40)
        self.assertEqual(captured["data"]["options"]["repeat_penalty"], 1.1)


# ---------------------------------------------------------------------------
# LMStudioProvider
# ---------------------------------------------------------------------------

class TestLMStudioProvider(unittest.TestCase):

    def setUp(self):
        self.provider = LMStudioProvider("http://localhost:1234", "mistral-7b")

    def test_name_contains_model_and_url(self):
        self.assertIn("mistral-7b", self.provider.name)
        self.assertIn("1234", self.provider.name)

    def test_name_without_model_shows_active(self):
        p = LMStudioProvider("http://localhost:1234", "")
        self.assertIn("active model", p.name)

    def test_is_available_true(self):
        with patch("urllib.request.urlopen") as mock_open:
            mock_open.return_value = _fake_urlopen_ok(200)
            self.assertTrue(self.provider.is_available())

    def test_is_available_false_on_error(self):
        with patch("urllib.request.urlopen", side_effect=Exception("refused")):
            self.assertFalse(self.provider.is_available())

    def test_is_available_checks_v1_models(self):
        captured_url = []

        def fake_urlopen(url, timeout=None):
            captured_url.append(url)
            return _fake_urlopen_ok(200)

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.provider.is_available()

        self.assertTrue(any("v1/models" in str(u) for u in captured_url))

    def test_generate_returns_text(self):
        response_body = {
            "choices": [{"message": {"content": "Summary: This video covers..."}}]
        }
        with patch("urllib.request.urlopen", return_value=_fake_response(response_body)):
            result = self.provider.generate("Summarize this.")
        self.assertEqual(result, "Summary: This video covers...")

    def test_generate_returns_none_on_empty_choices(self):
        response_body = {"choices": []}
        with patch("urllib.request.urlopen", return_value=_fake_response(response_body)):
            result = self.provider.generate("prompt")
        self.assertIsNone(result)

    def test_generate_returns_none_on_network_error(self):
        import urllib.error
        with patch("urllib.request.urlopen",
                   side_effect=urllib.error.URLError("connection refused")):
            result = self.provider.generate("prompt")
        self.assertIsNone(result)

    def test_generate_uses_chat_completions_endpoint(self):
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["url"] = req.full_url
            captured["data"] = json.loads(req.data.decode())
            return _fake_response({"choices": [{"message": {"content": "ok"}}]})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.provider.generate("test prompt")

        self.assertIn("/v1/chat/completions", captured["url"])

    def test_generate_wraps_prompt_as_user_message(self):
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["data"] = json.loads(req.data.decode())
            return _fake_response({"choices": [{"message": {"content": "ok"}}]})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.provider.generate("Extract key points")

        messages = captured["data"]["messages"]
        roles = [m["role"] for m in messages]
        self.assertIn("user", roles)
        self.assertIn("system", roles)
        user_msg = next(m for m in messages if m["role"] == "user")
        self.assertEqual(user_msg["content"], "Extract key points")

    def test_generate_uses_system_prompt_parameter(self):
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["data"] = json.loads(req.data.decode())
            return _fake_response({"choices": [{"message": {"content": "ok"}}]})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.provider.generate("prompt", system_prompt="Custom system text")

        messages = captured["data"]["messages"]
        sys_msg = next(m for m in messages if m["role"] == "system")
        self.assertEqual(sys_msg["content"], "Custom system text")

    def test_generate_includes_model_when_set(self):
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["data"] = json.loads(req.data.decode())
            return _fake_response({"choices": [{"message": {"content": "ok"}}]})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.provider.generate("prompt")

        self.assertEqual(captured["data"].get("model"), "mistral-7b")

    def test_generate_omits_model_when_blank(self):
        p = LMStudioProvider("http://localhost:1234", "")
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["data"] = json.loads(req.data.decode())
            return _fake_response({"choices": [{"message": {"content": "ok"}}]})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            p.generate("prompt")

        # model key should be absent when blank
        self.assertNotIn("model", captured["data"])

    def test_generate_passes_max_tokens(self):
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["data"] = json.loads(req.data.decode())
            return _fake_response({"choices": [{"message": {"content": "ok"}}]})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.provider.generate("prompt", max_tokens=512)

        self.assertEqual(captured["data"]["max_tokens"], 512)

    def test_generate_default_temperature_is_0_3(self):
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["data"] = json.loads(req.data.decode())
            return _fake_response({"choices": [{"message": {"content": "ok"}}]})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.provider.generate("prompt")

        self.assertEqual(captured["data"]["temperature"], 0.3)

    def test_generate_passes_custom_temperature(self):
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["data"] = json.loads(req.data.decode())
            return _fake_response({"choices": [{"message": {"content": "ok"}}]})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.provider.generate("prompt", temperature=0.0)

        self.assertEqual(captured["data"]["temperature"], 0.0)

    def test_generate_raises_context_overflow_on_http400(self):
        import urllib.error
        from app.llm import _ContextOverflowError
        with patch("urllib.request.urlopen",
                   side_effect=urllib.error.HTTPError(None, 400, "Bad Request", {}, None)):
            with self.assertRaises(_ContextOverflowError):
                self.provider.generate("prompt")


# ---------------------------------------------------------------------------
# Provider factory
# ---------------------------------------------------------------------------

class TestGetProvider(unittest.TestCase):

    def test_ollama_provider_returned_for_ollama(self):
        cfg = FakeConfig()
        cfg.llm_provider = "ollama"
        provider = get_provider(cfg)
        self.assertIsInstance(provider, OllamaProvider)

    def test_lmstudio_provider_returned_for_lmstudio(self):
        cfg = FakeConfig()
        cfg.llm_provider = "lmstudio"
        provider = get_provider(cfg)
        self.assertIsInstance(provider, LMStudioProvider)

    def test_unknown_provider_falls_back_to_ollama(self):
        cfg = FakeConfig()
        cfg.llm_provider = "somethingelse"
        provider = get_provider(cfg)
        self.assertIsInstance(provider, OllamaProvider)

    def test_returns_none_when_llm_disabled(self):
        cfg = FakeConfig()
        cfg.enable_llm_analysis = False
        provider = get_provider(cfg)
        self.assertIsNone(provider)

    def test_ollama_provider_uses_config_values(self):
        cfg = FakeConfig()
        cfg.llm_provider = "ollama"
        cfg.ollama_model = "mistral:7b"
        cfg.ollama_base_url = "http://192.0.2.10:11434"
        provider = get_provider(cfg)
        self.assertIsInstance(provider, OllamaProvider)
        self.assertEqual(provider.model, "mistral:7b")
        self.assertEqual(provider.base_url, "http://192.0.2.10:11434")

    def test_lmstudio_provider_uses_config_values(self):
        cfg = FakeConfig()
        cfg.llm_provider = "lmstudio"
        cfg.lmstudio_model = "phi-3-mini"
        cfg.lmstudio_base_url = "http://192.0.2.10:1234"
        provider = get_provider(cfg)
        self.assertIsInstance(provider, LMStudioProvider)
        self.assertEqual(provider.model, "phi-3-mini")
        self.assertEqual(provider.base_url, "http://192.0.2.10:1234")

    def test_lmstudio_with_blank_model(self):
        cfg = FakeConfig()
        cfg.llm_provider = "lmstudio"
        cfg.lmstudio_model = ""
        provider = get_provider(cfg)
        self.assertIsInstance(provider, LMStudioProvider)
        self.assertEqual(provider.model, "")


# ---------------------------------------------------------------------------
# is_llm_available (provider-agnostic)
# ---------------------------------------------------------------------------

class TestIsLLMAvailable(unittest.TestCase):

    def test_available_when_ollama_up(self):
        cfg = FakeConfig()
        cfg.llm_provider = "ollama"
        with patch("urllib.request.urlopen", return_value=_fake_urlopen_ok()):
            self.assertTrue(is_llm_available(cfg))

    def test_not_available_when_ollama_down(self):
        cfg = FakeConfig()
        cfg.llm_provider = "ollama"
        with patch("urllib.request.urlopen", side_effect=Exception("down")):
            self.assertFalse(is_llm_available(cfg))

    def test_available_when_lmstudio_up(self):
        cfg = FakeConfig()
        cfg.llm_provider = "lmstudio"
        with patch("urllib.request.urlopen", return_value=_fake_urlopen_ok()):
            self.assertTrue(is_llm_available(cfg))

    def test_not_available_when_disabled(self):
        cfg = FakeConfig()
        cfg.enable_llm_analysis = False
        # Should return False without even checking network
        with patch("urllib.request.urlopen") as mock_open:
            result = is_llm_available(cfg)
        self.assertFalse(result)
        mock_open.assert_not_called()


# ---------------------------------------------------------------------------
# _parse_combined_response
# ---------------------------------------------------------------------------

class TestParseCombinedResponse(unittest.TestCase):

    def test_parses_all_four_sections(self):
        sections = _parse_combined_response(_COMBINED_LLM_RESPONSE)
        self.assertIn("summary", sections)
        self.assertIn("knowledge", sections)
        self.assertIn("key_points", sections)
        self.assertIn("action_items", sections)

    def test_section_content_is_non_empty(self):
        sections = _parse_combined_response(_COMBINED_LLM_RESPONSE)
        for key, content in sections.items():
            self.assertGreater(len(content), 0, f"Section {key!r} should be non-empty")

    def test_summary_content_is_correct(self):
        sections = _parse_combined_response(_COMBINED_LLM_RESPONSE)
        self.assertIn("Short Summary", sections["summary"])

    def test_case_insensitive_headers(self):
        text = "## summary\nFoo\n## knowledge\nBar\n## key_points\nBaz\n## action_items\nQux"
        sections = _parse_combined_response(text)
        self.assertIn("summary", sections)
        self.assertIn("knowledge", sections)
        self.assertIn("key_points", sections)
        self.assertIn("action_items", sections)

    def test_returns_empty_dict_for_no_headers(self):
        sections = _parse_combined_response("Just some plain text without section headers.")
        self.assertEqual(sections, {})

    def test_partial_response_only_returns_present_sections(self):
        text = "## SUMMARY\nSome summary text\n## KEY_POINTS\n1. First point"
        sections = _parse_combined_response(text)
        self.assertIn("summary", sections)
        self.assertIn("key_points", sections)
        self.assertNotIn("knowledge", sections)
        self.assertNotIn("action_items", sections)


# ---------------------------------------------------------------------------
# generate_notes integration (both providers, mocked HTTP)
# ---------------------------------------------------------------------------

class TestGenerateNotes(unittest.TestCase):

    def _make_avail_mock(self):
        m = MagicMock()
        m.status = 200
        m.__enter__ = lambda s: s
        m.__exit__ = MagicMock(return_value=False)
        return m

    def test_ollama_generates_all_four_notes(self):
        """Single combined LLM call produces all four note files."""
        llm_call_count = [0]

        def fake_urlopen(req, timeout=None):
            url = getattr(req, "full_url", str(req))
            if "api/tags" in url:
                return self._make_avail_mock()
            llm_call_count[0] += 1
            return _fake_response({"response": _COMBINED_LLM_RESPONSE})

        tmpdir = tempfile.mkdtemp()
        try:
            out_dir = Path(tmpdir) / "output"
            out_dir.mkdir()
            transcript = out_dir / "transcript_clean.md"
            transcript.write_text("This video covers dubia roach breeding.\n" * 20,
                                  encoding="utf-8")
            cfg = FakeConfig()
            cfg.llm_provider = "ollama"
            with patch("urllib.request.urlopen", side_effect=fake_urlopen):
                result = generate_notes("test001", "Title", "Chan",
                                        transcript, out_dir, cfg)
            # All four sections should be present
            self.assertIsNotNone(result["summary"])
            self.assertIsNotNone(result["knowledge"])
            self.assertIsNotNone(result["key_points"])
            self.assertIsNotNone(result["action_items"])
            for p in result.values():
                if p:
                    self.assertTrue(p.exists())
                    self.assertGreater(p.stat().st_size, 0)
            # Only 1 LLM call (not 4)
            self.assertEqual(llm_call_count[0], 1)
        finally:
            import shutil; shutil.rmtree(tmpdir, ignore_errors=True)

    def test_retries_only_the_missing_section(self):
        """A combined response missing one section triggers exactly one
        follow-up call for that section only -- not a full 4-section redo."""
        llm_calls = []

        combined_missing_action_items = _COMBINED_LLM_RESPONSE.split("## ACTION_ITEMS")[0]
        retry_response = (
            "## ACTION_ITEMS\n\n"
            "- [ ] Set up a thermostat-regulated enclosure at 30°C (86°F)\n"
        )

        def fake_urlopen(req, timeout=None):
            url = getattr(req, "full_url", str(req))
            if "api/tags" in url:
                return self._make_avail_mock()
            body = json.loads(req.data.decode("utf-8"))
            prompt = body.get("prompt", "")
            llm_calls.append(prompt)
            if len(llm_calls) == 1:
                return _fake_response({"response": combined_missing_action_items})
            return _fake_response({"response": retry_response})

        tmpdir = tempfile.mkdtemp()
        try:
            out_dir = Path(tmpdir) / "output"
            out_dir.mkdir()
            transcript = out_dir / "transcript_clean.md"
            transcript.write_text("This video covers dubia roach breeding.\n" * 20,
                                  encoding="utf-8")
            cfg = FakeConfig()
            cfg.llm_provider = "ollama"
            with patch("urllib.request.urlopen", side_effect=fake_urlopen):
                result = generate_notes("test001", "Title", "Chan",
                                        transcript, out_dir, cfg)
            # First (combined) call + exactly one retry call, not 4 separate calls
            self.assertEqual(len(llm_calls), 2)
            # The retry prompt only asked for the missing section
            self.assertIn("ACTION_ITEMS", llm_calls[1])
            self.assertNotIn("## SUMMARY", llm_calls[1])
            # All four sections still ended up present, including the recovered one
            self.assertIsNotNone(result["summary"])
            self.assertIsNotNone(result["knowledge"])
            self.assertIsNotNone(result["key_points"])
            self.assertIsNotNone(result["action_items"])
            self.assertIn("thermostat", result["action_items"].read_text(encoding="utf-8"))
        finally:
            import shutil; shutil.rmtree(tmpdir, ignore_errors=True)

    def test_lmstudio_generates_all_four_notes(self):
        """Single combined LLM call via LM Studio produces all four note files."""
        llm_call_count = [0]

        def fake_urlopen(req, timeout=None):
            url = getattr(req, "full_url", str(req))
            if "v1/models" in url:
                return self._make_avail_mock()
            llm_call_count[0] += 1
            return _fake_response({
                "choices": [{"message": {"content": _COMBINED_LLM_RESPONSE}}]
            })

        tmpdir = tempfile.mkdtemp()
        try:
            out_dir = Path(tmpdir) / "output"
            out_dir.mkdir()
            transcript = out_dir / "transcript_clean.md"
            transcript.write_text("This video covers dubia roach breeding.\n" * 20,
                                  encoding="utf-8")
            cfg = FakeConfig()
            cfg.llm_provider = "lmstudio"
            with patch("urllib.request.urlopen", side_effect=fake_urlopen):
                result = generate_notes("test001", "Title", "Chan",
                                        transcript, out_dir, cfg)
            self.assertIsNotNone(result["summary"])
            self.assertIsNotNone(result["knowledge"])
            self.assertIsNotNone(result["key_points"])
            self.assertIsNotNone(result["action_items"])
            self.assertEqual(llm_call_count[0], 1)
        finally:
            import shutil; shutil.rmtree(tmpdir, ignore_errors=True)

    def test_llm_failure_does_not_crash(self):
        """If the combined LLM call fails, result dict is returned without crashing."""
        import urllib.error

        def fake_urlopen(req, timeout=None):
            url = getattr(req, "full_url", str(req))
            if "api/tags" in url:
                return _fake_urlopen_ok(200)
            raise urllib.error.URLError("simulated failure")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "output"
            out_dir.mkdir()
            transcript = out_dir / "transcript_clean.md"
            transcript.write_text("Content " * 100, encoding="utf-8")

            cfg = FakeConfig()
            cfg.llm_provider = "ollama"

            with patch("urllib.request.urlopen", side_effect=fake_urlopen):
                result = generate_notes("v1", "T", "C", transcript, out_dir, cfg)

        # All None — but no exception raised
        self.assertIsInstance(result, dict)
        self.assertIn("summary", result)
        self.assertIn("knowledge", result)
        self.assertIsNone(result["summary"])
        self.assertIsNone(result["knowledge"])

    def test_partial_response_saves_available_sections(self):
        """If LLM response only contains some sections, those are saved."""
        partial_response = "## SUMMARY\nA summary of the video.\n## KEY_POINTS\n1. Key fact."

        def fake_urlopen(req, timeout=None):
            url = getattr(req, "full_url", str(req))
            if "api/tags" in url:
                return self._make_avail_mock()
            return _fake_response({"response": partial_response})

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "output"
            out_dir.mkdir()
            transcript = out_dir / "transcript_clean.md"
            transcript.write_text("Content " * 100, encoding="utf-8")
            cfg = FakeConfig()
            cfg.llm_provider = "ollama"
            with patch("urllib.request.urlopen", side_effect=fake_urlopen):
                result = generate_notes("v1", "T", "C", transcript, out_dir, cfg)

        self.assertIsNotNone(result["summary"])
        self.assertIsNotNone(result["key_points"])
        self.assertIsNone(result["knowledge"])
        self.assertIsNone(result["action_items"])

    def test_partial_resume_skips_existing_notes(self):
        """If some note files already exist, only the missing ones are regenerated."""
        llm_call_count = [0]

        def fake_urlopen(req, timeout=None):
            url = getattr(req, "full_url", str(req))
            if "api/tags" in url:
                return self._make_avail_mock()
            llm_call_count[0] += 1
            return _fake_response({"response": _COMBINED_LLM_RESPONSE})

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "output"
            out_dir.mkdir()
            transcript = out_dir / "transcript_clean.md"
            transcript.write_text("Content " * 100, encoding="utf-8")

            # Pre-create summary and knowledge notes (> 50 chars so size check passes)
            pre_summary = "Pre-existing summary of dubia roach video with enough content to pass size check." * 2
            pre_knowledge = "Pre-existing knowledge notes with enough content to pass the size threshold check." * 2
            notes_dir = out_dir / "notes"
            notes_dir.mkdir()
            (notes_dir / "summary.md").write_text(pre_summary, encoding="utf-8")
            (notes_dir / "knowledge.md").write_text(pre_knowledge, encoding="utf-8")

            cfg = FakeConfig()
            cfg.llm_provider = "ollama"
            with patch("urllib.request.urlopen", side_effect=fake_urlopen):
                result = generate_notes("v1", "T", "C", transcript, out_dir, cfg)

            # All four should exist (2 pre-existing + 2 newly generated)
            self.assertIsNotNone(result["summary"])
            self.assertIsNotNone(result["knowledge"])
            self.assertIsNotNone(result["key_points"])
            self.assertIsNotNone(result["action_items"])
            # LLM was called once (to generate the 2 missing notes)
            self.assertEqual(llm_call_count[0], 1)
            # Pre-existing files were not overwritten
            self.assertEqual(
                (notes_dir / "summary.md").read_text(encoding="utf-8"),
                pre_summary,
            )

    def test_all_notes_exist_skips_llm(self):
        """If all 4 note files already exist, no LLM call is made."""
        llm_call_count = [0]

        def fake_urlopen(req, timeout=None):
            url = getattr(req, "full_url", str(req))
            if "api/tags" in url:
                return self._make_avail_mock()
            llm_call_count[0] += 1
            return _fake_response({"response": _COMBINED_LLM_RESPONSE})

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "output"
            out_dir.mkdir()
            transcript = out_dir / "transcript_clean.md"
            transcript.write_text("Content " * 100, encoding="utf-8")

            notes_dir = out_dir / "notes"
            notes_dir.mkdir()
            for fname in ["summary.md", "knowledge.md", "key_points.md", "action_items.md"]:
                (notes_dir / fname).write_text(
                    "Existing substantial content for " + fname + "." * 30,
                    encoding="utf-8",
                )

            cfg = FakeConfig()
            cfg.llm_provider = "ollama"
            with patch("urllib.request.urlopen", side_effect=fake_urlopen):
                result = generate_notes("v1", "T", "C", transcript, out_dir, cfg)

        # All four returned without calling LLM
        self.assertIsNotNone(result["summary"])
        self.assertIsNotNone(result["knowledge"])
        self.assertEqual(llm_call_count[0], 0)


# ---------------------------------------------------------------------------
# Provider switching — config drives the choice
# ---------------------------------------------------------------------------

class TestQaOllamaKwargs(unittest.TestCase):
    def setUp(self):
        self.cfg = FakeConfig()
        self.cfg.qa_num_ctx = 0
        self.cfg.qa_top_p = 0.0
        self.cfg.qa_top_k = 0
        self.cfg.qa_repeat_penalty = 0.0

    def test_returns_empty_for_lmstudio_provider(self):
        from app.llm import qa_ollama_kwargs
        self.cfg.qa_num_ctx = 8192
        provider = LMStudioProvider("http://localhost:1234", "some-model")
        self.assertEqual(qa_ollama_kwargs(provider, self.cfg), {})

    def test_returns_empty_for_ollama_when_all_unset(self):
        from app.llm import qa_ollama_kwargs
        provider = OllamaProvider("http://localhost:11434", "llama3.1:8b")
        self.assertEqual(qa_ollama_kwargs(provider, self.cfg), {})

    def test_includes_only_set_values_for_ollama(self):
        from app.llm import qa_ollama_kwargs
        self.cfg.qa_num_ctx = 8192
        self.cfg.qa_top_k = 40
        provider = OllamaProvider("http://localhost:11434", "llama3.1:8b")
        result = qa_ollama_kwargs(provider, self.cfg)
        self.assertEqual(result, {"num_ctx": 8192, "top_k": 40})

    def test_includes_all_when_all_set(self):
        from app.llm import qa_ollama_kwargs
        self.cfg.qa_num_ctx = 8192
        self.cfg.qa_top_p = 0.9
        self.cfg.qa_top_k = 40
        self.cfg.qa_repeat_penalty = 1.1
        provider = OllamaProvider("http://localhost:11434", "llama3.1:8b")
        result = qa_ollama_kwargs(provider, self.cfg)
        self.assertEqual(result, {"num_ctx": 8192, "top_p": 0.9, "top_k": 40, "repeat_penalty": 1.1})


class TestSafeGenerate(unittest.TestCase):
    def test_returns_answer_on_success(self):
        from app.llm import safe_generate
        provider = MagicMock()
        provider.generate.return_value = "an answer"
        self.assertEqual(safe_generate(provider, "prompt"), "an answer")

    def test_returns_none_on_context_overflow(self):
        from app.llm import safe_generate, _ContextOverflowError
        provider = MagicMock()
        provider.generate.side_effect = _ContextOverflowError()
        self.assertIsNone(safe_generate(provider, "prompt"))

    def test_returns_none_on_generic_exception(self):
        from app.llm import safe_generate
        provider = MagicMock()
        provider.generate.side_effect = RuntimeError("boom")
        self.assertIsNone(safe_generate(provider, "prompt"))

    def test_forwards_kwargs(self):
        from app.llm import safe_generate
        provider = MagicMock()
        provider.generate.return_value = "ok"
        safe_generate(provider, "prompt", max_tokens=512, temperature=0.1)
        provider.generate.assert_called_once_with("prompt", max_tokens=512, temperature=0.1)


class TestProviderSwitching(unittest.TestCase):

    def test_switch_from_ollama_to_lmstudio(self):
        """Changing llm_provider in config switches the backend."""
        cfg_ollama = FakeConfig()
        cfg_ollama.llm_provider = "ollama"

        cfg_lmstudio = FakeConfig()
        cfg_lmstudio.llm_provider = "lmstudio"

        p1 = get_provider(cfg_ollama)
        p2 = get_provider(cfg_lmstudio)

        self.assertIsInstance(p1, OllamaProvider)
        self.assertIsInstance(p2, LMStudioProvider)
        self.assertNotEqual(type(p1), type(p2))

    def test_providers_hit_different_endpoints(self):
        """OllamaProvider uses /api/generate; LMStudioProvider uses /v1/chat/completions."""
        ollama = OllamaProvider("http://localhost:11434", "llama3.1:8b")
        lmstudio = LMStudioProvider("http://localhost:1234", "")

        ollama_urls = []
        lmstudio_urls = []

        def ollama_fake(req, timeout=None):
            ollama_urls.append(req.full_url)
            return _fake_response({"response": "ok"})

        def lmstudio_fake(req, timeout=None):
            lmstudio_urls.append(req.full_url)
            return _fake_response({"choices": [{"message": {"content": "ok"}}]})

        with patch("urllib.request.urlopen", side_effect=ollama_fake):
            ollama.generate("prompt")
        with patch("urllib.request.urlopen", side_effect=lmstudio_fake):
            lmstudio.generate("prompt")

        self.assertTrue(any("/api/generate" in u for u in ollama_urls))
        self.assertTrue(any("/v1/chat/completions" in u for u in lmstudio_urls))


if __name__ == "__main__":
    unittest.main()
