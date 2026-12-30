"""What the chats really send to a model server. A small server records the requests."""

import argparse
import contextlib
import io
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.config import Config
from app.db import init_db
from app.llm import LMStudioProvider, OllamaProvider
from app.main import cmd_chat
from app.prompts import CHAT_SYSTEM_PROMPT
from app.retrieval import ContextResult
from app.server import VKEHandler


class ModelServer(BaseHTTPRequestHandler):
    def do_GET(self):
        self._answer({"models": []})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, body))
        self._answer({"message": {"content": "28 C."}, "done": True})

    def _answer(self, body):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode("utf-8") + b"\n")

    def log_message(self, *args):
        pass


class TestChatRequests(unittest.TestCase):
    def setUp(self):
        self.server = HTTPServer(("127.0.0.1", 0), ModelServer)
        self.server.requests = []
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.cfg = Config()
        self.cfg.ollama_base_url = self.url
        self.cfg.qa_num_ctx = 8192

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def _web_chat(self, messages, parts, **payload):
        handler = VKEHandler.__new__(VKEHandler)  # skip the socket set-up
        handler._config, handler._conn, handler._vec = self.cfg, None, False
        body = json.dumps({"messages": messages, **payload}).encode("utf-8")
        handler.headers = {"Content-Length": str(len(body))}
        handler.rfile, handler.wfile = io.BytesIO(body), io.BytesIO()
        handler.send_response = handler.send_header = lambda *a: None
        handler.end_headers = lambda: None
        with patch("app.retrieval.gather_context", return_value=ContextResult(parts=parts, sources=[])):
            handler._handle_chat_api()
        return handler.wfile.getvalue().decode("utf-8")

    def _command_line_chat(self, question, parts):
        state = SimpleNamespace(config=self.cfg, conn=None, vec=False, fts5=True)
        with patch("app.main.get_state", return_value=state), \
             patch("app.retrieval.gather_context", return_value=ContextResult(parts=parts, sources=[])), \
             patch("builtins.input", side_effect=[question, "quit"]), \
             contextlib.redirect_stdout(io.StringIO()):
            cmd_chat(argparse.Namespace(host=None))

    def test_ollama_gets_the_instructions_as_a_message(self):
        """/api/chat has no "system" field. It ignored the one we sent, without an error."""
        list(OllamaProvider(self.url, "m").chat_stream([{"role": "user", "content": "Q"}], system_prompt="RULES"))
        path, body = self.server.requests[0]
        self.assertEqual(path, "/api/chat")
        self.assertEqual(body["messages"], [{"role": "system", "content": "RULES"}, {"role": "user", "content": "Q"}])
        self.assertNotIn("system", body)

    def test_the_callers_history_is_not_changed(self):
        history = [{"role": "user", "content": "Q"}]
        for provider in (OllamaProvider(self.url, "m"), LMStudioProvider(self.url, "m")):
            list(provider.chat_stream(history, system_prompt="RULES"))
        self.assertEqual(history, [{"role": "user", "content": "Q"}])

    def test_web_chat_sends_the_notes_and_the_rules(self):
        reply = self._web_chat([{"role": "user", "content": "How warm?"}], ["Keep them at 28 C."])
        messages = self.server.requests[0][1]["messages"]
        self.assertEqual(messages[0], {"role": "system", "content": CHAT_SYSTEM_PROMPT})
        self.assertIn("Keep them at 28 C.", messages[-1]["content"])
        self.assertTrue(messages[-1]["content"].endswith("How warm?"))
        self.assertIn("28 C.", reply)

    def test_both_chats_send_the_same_request(self):
        """The chat evaluation builds its requests like the command-line chat. It only covers the web chat if they match."""
        for parts in (["Note one.", "Note two."], []):
            self.server.requests.clear()
            self._web_chat([{"role": "user", "content": "How warm?"}], parts)
            self._command_line_chat("How warm?", parts)
            web, command_line = self.server.requests
            self.assertEqual(web, command_line)
            self.assertEqual(web[1]["options"]["num_ctx"], 8192)


if __name__ == "__main__":
    unittest.main()
