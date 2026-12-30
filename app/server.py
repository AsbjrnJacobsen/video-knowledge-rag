"""Minimal web UI for browsing processed video notes."""

from __future__ import annotations

import datetime
import html as html_mod
import ipaddress
import json
import socket
import sqlite3
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse, parse_qs, quote

from app.config import Config
from app.logging_setup import get_logger

logger = get_logger(__name__)

_SOURCES_MARKER = "\x00SOURCES\x00"


def _log_chat_turn(cfg: Config, question: str, reply: str, sources: list[str], host_arg: Optional[str]) -> None:
    """
    Append one Q/A turn to <chat_log_dir>/YYYY-MM-DD.jsonl (best-effort, never raises).
    Off unless chat_log_dir is set. Never written inside the notes folder, which may be shared.
    """
    if not cfg.chat_log_dir:
        return
    try:
        log_dir = cfg.resolve_path(cfg.chat_log_dir).resolve()
        notes_dir = cfg.output_path.resolve()
        if log_dir == notes_dir or notes_dir in log_dir.parents:
            logger.warning("Chat not logged: chat_log_dir must be outside the notes folder")
            return
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{datetime.date.today().isoformat()}.jsonl"
        entry = {
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "host": host_arg,
            "question": question,
            "reply": reply,
            "sources": sources,
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as e:
        logger.warning("Failed to log chat turn: %s", e)


def _resolve_host(cfg: Config, host_arg: str) -> str:
    return cfg.hosts().get(host_arg.upper(), cfg.ollama_base_url)


# ---------------------------------------------------------------------------
# Shared HTML chrome
# ---------------------------------------------------------------------------

_CSS = """
<style>
:root{--bg:#1a1a1a;--card:#252525;--border:#333;--text:#e0e0e0;--muted:#888;
      --accent:#4a9eff;--green:#4caf50;--yellow:#ffb300;--red:#f44336}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font-family:system-ui,sans-serif;font-size:15px;line-height:1.6}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
nav{background:var(--card);border-bottom:1px solid var(--border);
    padding:12px 24px;display:flex;align-items:center;gap:16px;flex-wrap:wrap}
.nav-brand{color:var(--accent);font-weight:700;font-size:18px}
.search-form{display:flex;gap:8px;flex:1;min-width:200px;max-width:480px}
.search-form input{flex:1;background:var(--bg);color:var(--text);
  border:1px solid var(--border);border-radius:4px;padding:6px 12px}
.search-form button{background:var(--accent);color:#fff;border:none;
  border-radius:4px;padding:6px 16px;cursor:pointer;font-size:14px}
main{max-width:1100px;margin:0 auto;padding:24px}
h1{font-size:22px;margin-bottom:16px}
h2{font-size:17px;margin:20px 0 10px}
.card{background:var(--card);border:1px solid var(--border);
  border-radius:6px;padding:16px;margin-bottom:12px}
.card:hover{border-color:var(--accent)}
.card-title{color:var(--accent);font-weight:600;font-size:16px}
.meta{color:var(--muted);font-size:13px;margin-top:4px}
.badge{display:inline-block;padding:2px 8px;border-radius:3px;font-size:12px;font-weight:600}
.badge-high{background:var(--green);color:#fff}
.badge-low{background:var(--yellow);color:#000}
.badge-warn{background:var(--red);color:#fff}
.prose{line-height:1.75;white-space:pre-wrap;overflow-wrap:anywhere}
.section{margin-top:24px}
.section-label{font-size:13px;font-weight:600;text-transform:uppercase;
  letter-spacing:.06em;color:var(--muted);border-bottom:1px solid var(--border);
  padding-bottom:6px;margin-bottom:12px}
.stats{color:var(--muted);font-size:13px;margin-bottom:14px}
.back{display:inline-block;margin-bottom:16px;font-size:14px}
.tag{background:var(--border);color:var(--text);padding:2px 8px;
  border-radius:3px;font-size:12px;margin-right:4px;display:inline-block}
.empty{color:var(--muted);font-style:italic}
.snippet em{background:#3a3000;color:#ffdd66;font-style:normal;padding:0 2px}
.chat-toolbar{display:flex;align-items:center;gap:8px;margin-bottom:14px;font-size:13px;color:var(--muted)}
.chat-toolbar select{background:var(--card);color:var(--text);border:1px solid var(--border);
  border-radius:4px;padding:4px 8px;font-size:13px}
.chat-log{display:flex;flex-direction:column;gap:12px;min-height:200px;margin-bottom:14px}
.msg{position:relative;max-width:80%;padding:10px 14px;border-radius:8px;white-space:pre-wrap;word-wrap:break-word}
.msg-user{align-self:flex-end;background:var(--accent);color:#fff}
.msg-assistant{align-self:flex-start;background:var(--card);border:1px solid var(--border)}
.msg-assistant.pending{color:var(--muted);font-style:italic}
.msg-error{align-self:flex-start;background:#3a1a1a;border:1px solid var(--red);color:#ffbdbd}
.msg-copy{position:absolute;top:4px;right:6px;background:transparent;border:1px solid var(--border);
  color:var(--muted);border-radius:3px;padding:1px 6px;cursor:pointer;font-size:11px;opacity:0;
  transition:opacity .15s}
.msg:hover .msg-copy{opacity:1}
.msg-sources{align-self:flex-start;font-size:12px;color:var(--muted);margin-top:-6px}
.msg-assistant .md-h{display:block;margin:8px 0 4px;font-size:1.05em}
.msg-assistant ul,.msg-assistant ol{margin:4px 0 4px 20px}
.msg-assistant li{margin-bottom:2px}
.msg-assistant pre{background:#2a2a2a;padding:8px 10px;border-radius:4px;overflow-x:auto;font-size:13px;margin:6px 0}
.msg-assistant code{background:#2a2a2a;padding:1px 5px;border-radius:3px;font-family:monospace}
.msg-assistant pre code{background:none;padding:0}
.chat-input-row{display:flex;gap:8px}
.chat-input-row textarea{flex:1;background:var(--card);color:var(--text);border:1px solid var(--border);
  border-radius:4px;padding:8px 12px;font-family:inherit;font-size:14px;resize:vertical}
.chat-input-row button{background:var(--accent);color:#fff;border:none;border-radius:4px;
  padding:0 20px;cursor:pointer;font-size:14px}
.chat-input-row button:disabled{opacity:.5;cursor:default}
#chat-status{min-height:18px}
</style>
"""

_HEAD = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>__PAGE_TITLE__ — VKE</title>
""" + _CSS + "</head>\n"

_NAV = """<nav>
  <a class="nav-brand" href="/">VKE</a>
  <form class="search-form" action="/search">
    <input name="q" value="{q}" placeholder="Search notes…" autocomplete="off">
    <button type="submit">Search</button>
  </form>
  <a href="/chat">Chat</a>
</nav>
"""


def _page(title: str, body: str, q: str = "") -> str:
    return (
        _HEAD.replace("__PAGE_TITLE__", html_mod.escape(title))
        + _NAV.format(q=html_mod.escape(q))
        + "<main>\n"
        + body
        + "\n</main>\n</html>"
    )


def _md_to_html(text: str) -> str:
    """
    Show a note as escaped plain text. Notes and transcripts come from other people's
    videos, and Markdown allows raw HTML, so they are never rendered as HTML.
    """
    return '<pre class="prose">' + html_mod.escape(text) + "</pre>"


def _conf_badge(conf: Optional[float]) -> str:
    if conf is None:
        return ""
    if conf >= 0.7:
        return f'<span class="badge badge-high">{conf:.0%}</span>'
    if conf >= 0.4:
        return f'<span class="badge badge-low">{conf:.0%}</span>'
    return f'<span class="badge badge-warn">{conf:.0%}</span>'


# ---------------------------------------------------------------------------
# Request handler
# ---------------------------------------------------------------------------

class VKEHandler(BaseHTTPRequestHandler):
    _config: Config = None  # set by subclass
    _conn: sqlite3.Connection = None  # set by subclass, read-only (PRAGMA query_only)
    _vec: bool = False  # set by subclass
    # Gateway queue API. None unless
    # `serve --enable-queue-api` opened a second, writable connection — kept
    # separate from `_conn` so the browsing/chat UI's read-only guarantee is
    # never weakened by adding this.
    _queue_conn: Optional[sqlite3.Connection] = None
    _host: str = "localhost"  # what `serve --host` was given

    # Socket read/write timeout. HTTPServer is single-threaded — a client that opens a
    # connection and never finishes sending a request would otherwise block every other
    # request indefinitely. Only bounds idle socket I/O, not in-request compute time (long
    # LLM generation gaps between wfile.write() calls aren't affected).
    timeout = 60

    def log_message(self, fmt, *args):
        logger.debug("HTTP %s", fmt % args)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        params = parse_qs(parsed.query)
        if self._refuse_unknown_host():
            return

        try:
            if path == "/":
                self._serve_home(params)
            elif path == "/search":
                self._serve_search(params)
            elif path == "/chat":
                self._serve_chat_page()
            elif path.startswith("/video/"):
                video_id = path[len("/video/"):]
                self._serve_video(video_id)
            elif path == "/api/queue-status":
                self._handle_queue_status()
            else:
                self._send_404()
        except Exception as e:
            logger.exception("Request error: %s", e)
            self._send_error(500, str(e))

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        if self._refuse_unknown_host():
            return
        try:
            if path == "/api/chat":
                self._handle_chat_api()
            elif path == "/api/claim-job":
                self._handle_claim_job()
            elif path == "/api/complete-job":
                self._handle_complete_job()
            else:
                self._send_404()
        except Exception as e:
            logger.exception("POST error: %s", e)
            self._send_json(500, {"error": str(e)})

    def _refuse_unknown_host(self) -> bool:
        """
        A web page can point its own hostname at this machine and then read the notes. The browser
        still sends that name in Host, so only names that must mean this machine are answered.
        """
        try:
            name = urlparse(f"//{self.headers.get('Host', '')}").hostname or ""
        except ValueError:
            name = ""
        machine = socket.gethostname().lower()
        if name in ("localhost", self._host.lower(), machine, f"{machine}.local") or _is_ip_address(name):
            return False
        self._send_json(403, {"error": "Unknown host name. Use localhost or the IP address."})
        return True

    # ------------------------------------------------------------------
    # Pages
    # ------------------------------------------------------------------

    def _serve_home(self, params):
        page_raw = params.get("page", ["1"])[0]
        try:
            page = max(1, int(page_raw))
        except ValueError:
            page = 1

        per_page = 30
        offset = (page - 1) * per_page

        conn = self._conn
        total = conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE status LIKE 'DONE_%'"
        ).fetchone()[0]

        rows = conn.execute(
            """
            SELECT v.video_id, v.title, v.channel, v.category,
                   v.processed_at, v.processing_confidence, v.duration_seconds
            FROM videos v
            JOIN jobs j ON v.video_id = j.video_id
            WHERE j.status LIKE 'DONE_%'
            ORDER BY v.processed_at DESC
            LIMIT ? OFFSET ?
            """,
            (per_page, offset),
        ).fetchall()

        parts = [f'<h1>Processed Videos</h1>\n<p class="stats">{total} video(s) processed</p>\n']

        for row in rows:
            title = html_mod.escape(row["title"] or row["video_id"])
            vid_id = row["video_id"]
            channel = html_mod.escape(row["channel"] or "")
            cat = html_mod.escape(row["category"] or "uncategorized")
            conf = _conf_badge(row["processing_confidence"])
            dur = _fmt_duration(row["duration_seconds"])
            parts.append(
                f'<div class="card">'
                f'<a class="card-title" href="/video/{quote(vid_id)}">{title}</a>'
                f'<div class="meta">'
                f'<span class="tag">{cat}</span> '
                f'{channel}  ·  {dur}  {conf}'
                f"</div></div>\n"
            )

        # Pagination
        total_pages = max(1, (total + per_page - 1) // per_page)
        if total_pages > 1:
            parts.append('<div class="meta" style="margin-top:16px">')
            if page > 1:
                parts.append(f'<a href="/?page={page-1}">← Prev</a>  ')
            parts.append(f"Page {page} / {total_pages}")
            if page < total_pages:
                parts.append(f'  <a href="/?page={page+1}">Next →</a>')
            parts.append("</div>")

        self._send_html(_page("Home", "".join(parts)))

    def _serve_search(self, params):
        q = (params.get("q", [""])[0]).strip()
        if not q:
            self._redirect("/")
            return

        conn = self._conn
        try:
            rows = conn.execute(
                """
                SELECT ki.video_id, ki.title, ki.channel,
                       snippet(knowledge_fts, 3, char(2), char(3), '…', 25) AS snippet
                FROM knowledge_fts
                JOIN knowledge_index ki ON knowledge_fts.rowid = ki.id
                WHERE knowledge_fts MATCH ?
                ORDER BY rank
                LIMIT 30
                """,
                (q,),
            ).fetchall()
            use_fts = True
        except Exception:
            use_fts = False
            rows = []

        if not use_fts:
            pat = f"%{q}%"
            rows = conn.execute(
                """
                SELECT video_id, title, channel,
                       SUBSTR(text, MAX(1, INSTR(LOWER(text), LOWER(?)) - 60), 200) AS snippet
                FROM knowledge_index
                WHERE LOWER(title) LIKE LOWER(?) OR LOWER(text) LIKE LOWER(?)
                LIMIT 30
                """,
                (q, pat, pat),
            ).fetchall()

        body_parts = [f'<h1>Search: <em>{html_mod.escape(q)}</em></h1>\n']
        body_parts.append(f'<p class="stats">{len(rows)} result(s)</p>\n')

        if not rows:
            body_parts.append('<p class="empty">No results found.</p>')
        else:
            for row in rows:
                title = html_mod.escape(row["title"] or row["video_id"])
                vid_id = row["video_id"]
                channel = html_mod.escape(row["channel"] or "")
                # Indexed text comes from other people's transcripts: escape it, then
                # turn the FTS match markers (STX/ETX) into highlighting.
                snippet = html_mod.escape((row["snippet"] or "").strip())
                snippet = snippet.replace("\x02", "<em>").replace("\x03", "</em>")
                body_parts.append(
                    f'<div class="card">'
                    f'<a class="card-title" href="/video/{quote(vid_id)}">{title}</a>'
                    f'<div class="meta">{channel}</div>'
                    f'<div class="snippet" style="margin-top:6px;font-size:13px;color:var(--muted)">{snippet}</div>'
                    f"</div>\n"
                )

        self._send_html(_page(f"Search: {q}", "".join(body_parts), q=q))

    def _serve_video(self, video_id: str):
        conn = self._conn
        row = conn.execute(
            "SELECT * FROM videos WHERE video_id = ?", (video_id,)
        ).fetchone()
        if not row:
            self._send_404()
            return

        title = row["title"] or video_id
        channel = row["channel"] or ""
        url = row["url"] or ""
        cat = row["category"] or "uncategorized"
        conf = row["processing_confidence"]
        dur = _fmt_duration(row["duration_seconds"])
        output_folder = row["output_folder"]

        parts = [
            f'<a class="back" href="/">← All videos</a>\n',
            f'<h1>{html_mod.escape(title)}</h1>\n',
            f'<div class="meta" style="margin-bottom:16px">',
        ]
        if channel:
            parts.append(f'<strong>{html_mod.escape(channel)}</strong>  ·  ')
        parts.append(f'<span class="tag">{html_mod.escape(cat)}</span>  ')
        parts.append(f'{dur}  {_conf_badge(conf)}')
        if url:
            parts.append(f'  <a href="{html_mod.escape(url)}" target="_blank" rel="noopener">Watch on YouTube</a>')
        parts.append("</div>\n")

        # Notes sections — read from disk
        if output_folder and Path(output_folder).exists():
            folder = Path(output_folder)
            sections = [
                ("Summary",        "notes/summary.md"),
                ("Key Points",     "notes/key_points.md"),
                ("Knowledge",      "notes/knowledge.md"),
                ("Action Items",   "notes/action_items.md"),
                ("Clean Transcript", "transcripts/transcript_clean.md"),
            ]
            found_any = False
            for label, rel in sections:
                f = folder / rel
                if f.exists():
                    content = f.read_text(encoding="utf-8", errors="replace").strip()
                    if content:
                        rendered = _md_to_html(content)
                        parts.append(
                            f'<div class="section">'
                            f'<div class="section-label">{html_mod.escape(label)}</div>'
                            f'{rendered}</div>\n'
                        )
                        found_any = True
            if not found_any:
                parts.append('<p class="empty">No notes generated yet. Run the processor to analyze this video.</p>')
        else:
            parts.append('<p class="empty">Output folder not found on disk.</p>')

        self._send_html(_page(title, "".join(parts)))

    def _serve_chat_page(self) -> None:
        hosts = self._config.hosts()
        options = "".join(
            f'<option value="{html_mod.escape(alias.lower())}">{html_mod.escape(alias.lower())}</option>'
            for alias in sorted(hosts)
        )
        body = f"""<h1>Chat</h1>
<div class="chat-toolbar">
  <label for="host">Model host:</label>
  <select id="host">
    <option value="">local (config default)</option>
    {options}
  </select>
  <span id="chat-status"></span>
</div>
<div id="chat-log" class="chat-log"></div>
<form id="chat-form" class="chat-input-row">
  <textarea id="chat-input" rows="2" placeholder="Ask about your notes… (Enter to send, Shift+Enter for newline)" autocomplete="off"></textarea>
  <button type="submit" id="chat-send">Send</button>
</form>
<script>
(function() {{
  const log = document.getElementById('chat-log');
  const form = document.getElementById('chat-form');
  const input = document.getElementById('chat-input');
  const send = document.getElementById('chat-send');
  const hostSel = document.getElementById('host');
  const status = document.getElementById('chat-status');
  const SOURCES_MARKER = '\\u0000SOURCES\\u0000';
  const messages = [];

  function escapeHtml(s) {{
    const d = document.createElement('div');
    d.textContent = s;
    return d.innerHTML;
  }}

  function renderMarkdown(text) {{
    let h = escapeHtml(text);
    h = h.replace(/```([\\s\\S]*?)```/g, function(_, code) {{ return '<pre><code>' + code + '</code></pre>'; }});
    h = h.replace(/`([^`]+)`/g, '<code>$1</code>');
    h = h.replace(/^#{{1,6}}\\s+(.+)$/gm, '<strong class="md-h">$1</strong>');
    h = h.replace(/\\*\\*\\*(.+?)\\*\\*\\*/g, '<strong><em>$1</em></strong>');
    h = h.replace(/\\*\\*(.+?)\\*\\*/g, '<strong>$1</strong>');
    h = h.replace(/(^|[^*])\\*([^*\\n]+)\\*(?!\\*)/g, '$1<em>$2</em>');
    h = h.replace(/^\\s*\\d+[.)]\\s+(.+)$/gm, '<li class="ol">$1</li>');
    h = h.replace(/^\\s*[-*]\\s+(.+)$/gm, '<li>$1</li>');
    h = h.replace(/(<li class="ol">[\\s\\S]*?<\\/li>\\n?)+/g, function(m) {{ return '<ol>' + m + '</ol>'; }});
    h = h.replace(/(<li>[\\s\\S]*?<\\/li>\\n?)+/g, function(m) {{ return '<ul>' + m + '</ul>'; }});
    return h;
  }}

  function addCopyButton(bubble, getText) {{
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'msg-copy';
    btn.textContent = 'Copy';
    btn.addEventListener('click', function(e) {{
      e.stopPropagation();
      navigator.clipboard.writeText(getText()).then(function() {{
        btn.textContent = 'Copied!';
      }}, function() {{
        btn.textContent = 'Failed';
      }}).finally(function() {{
        setTimeout(function() {{ btn.textContent = 'Copy'; }}, 1200);
      }});
    }});
    bubble.appendChild(btn);
  }}

  function addBubble(role, text) {{
    const div = document.createElement('div');
    div.className = 'msg msg-' + role;
    div.innerHTML = escapeHtml(text);
    log.appendChild(div);
    log.scrollTop = log.scrollHeight;
    if (role === 'user') {{
      addCopyButton(div, function() {{ return text; }});
    }}
    return div;
  }}

  function addSources(titles) {{
    const div = document.createElement('div');
    div.className = 'msg-sources';
    div.textContent = 'Sources: ' + titles.join(', ');
    log.appendChild(div);
    log.scrollTop = log.scrollHeight;
  }}

  form.addEventListener('submit', async function(e) {{
    e.preventDefault();
    const text = input.value.trim();
    if (!text) return;

    addBubble('user', text);
    messages.push({{role: 'user', content: text}});
    input.value = '';
    input.disabled = true;
    send.disabled = true;
    status.textContent = 'Thinking…';

    const bubble = addBubble('assistant', '');
    bubble.classList.add('pending');

    try {{
      const resp = await fetch('/api/chat', {{
        method: 'POST',
        headers: {{'Content-Type': 'application/json'}},
        body: JSON.stringify({{messages: messages, host: hostSel.value || null}})
      }});
      if (!resp.ok) {{
        const err = await resp.json().catch(() => ({{error: resp.statusText}}));
        bubble.className = 'msg msg-error';
        bubble.textContent = err.error || 'Request failed';
        status.textContent = '';
        input.disabled = false;
        send.disabled = false;
        input.focus();
        return;
      }}

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      bubble.classList.remove('pending');
      while (true) {{
        const {{done, value}} = await reader.read();
        if (done) break;
        buf += decoder.decode(value, {{stream: true}});
        const shown = buf.includes(SOURCES_MARKER) ? buf.split(SOURCES_MARKER)[0] : buf;
        bubble.innerHTML = escapeHtml(shown);
        log.scrollTop = log.scrollHeight;
      }}

      let reply = buf;
      if (buf.includes(SOURCES_MARKER)) {{
        const [replyText, sourcesJson] = buf.split(SOURCES_MARKER);
        reply = replyText;
        try {{
          const sources = JSON.parse(sourcesJson);
          if (sources.length) addSources(sources);
        }} catch (e) {{}}
      }}
      const finalReply = reply.trim();
      bubble.innerHTML = renderMarkdown(finalReply);
      if (finalReply) {{
        messages.push({{role: 'assistant', content: finalReply}});
        addCopyButton(bubble, function() {{ return finalReply; }});
      }}
    }} catch (err) {{
      bubble.className = 'msg msg-error';
      bubble.textContent = 'Connection error: ' + err.message;
    }} finally {{
      status.textContent = '';
      input.disabled = false;
      send.disabled = false;
      input.focus();
    }}
  }});

  input.addEventListener('keydown', function(e) {{
    if (e.key === 'Enter' && !e.shiftKey) {{
      e.preventDefault();
      form.requestSubmit();
    }}
  }});

  input.focus();
}})();
</script>
"""
        self._send_html(_page("Chat", body))

    # ------------------------------------------------------------------
    # Gateway queue API — lets a
    # worker machine pull and complete jobs from THIS
    # machine's queue over HTTP instead of touching its DB file directly.
    # Off by default: `_queue_conn` is only set when `serve` is started with
    # --enable-queue-api, so a plain `serve` call's behavior is unchanged.
    # ------------------------------------------------------------------

    def _queue_api_unavailable(self) -> bool:
        if self._queue_conn is None:
            self._send_json(
                403,
                {"error": "Queue API not enabled on this server — start with "
                          "'serve --enable-queue-api' to turn it on."},
            )
            return True
        if self._is_foreign_request():
            self._send_json(403, {"error": "Requests from other web pages are not accepted"})
            return True
        return False

    def _is_foreign_request(self) -> bool:
        """
        True if the request may come from another web page in the user's browser. Such a page
        cannot read the answer, but its POST would still claim a job. Browsers put the page's
        address in Origin, and a page that points its own hostname at 127.0.0.1 is seen in Host.
        """
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        try:
            hostname = urlparse(f"//{host}").hostname or ""
        except ValueError:
            return True
        return not _is_loopback(hostname) or (origin is not None and origin != f"http://{host}")

    def _handle_queue_status(self) -> None:
        if self._queue_api_unavailable():
            return
        from app.queue_manager import get_queue_diagnostics, get_queue_summary
        conn = self._queue_conn
        self._send_json(200, {
            "diagnostics": get_queue_diagnostics(conn),
            "summary": get_queue_summary(conn),
        })

    def _handle_claim_job(self) -> None:
        if self._queue_api_unavailable():
            return
        from app.queue_manager import claim_next_job

        # Body is optional (e.g. {"worker": "worker-1"} for logging); a claim
        # needs no input from the caller, so don't fail a POST with no body.
        length = int(self.headers.get("Content-Length", 0) or 0)
        worker = "unknown"
        if length:
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                worker = str(payload.get("worker") or "unknown")
            except Exception:
                pass  # only used for the log line below

        row = claim_next_job(self._queue_conn)
        if row is None:
            self._send_json(200, {"job": None})
            return

        logger.info("Queue API: claimed job %s (video_id=%s) for worker=%s",
                    row["id"], row["video_id"], worker)
        self._send_json(200, {"job": {
            "job_id": row["id"],
            "claim_token": row["claim_token"],
            "video_id": row["video_id"],
            "attempts": row["attempts"],
            "title": row["title"],
            "duration_seconds": row["duration_seconds"],
            "source_type": row["source_type"],
            "url": row["url"],
        }})

    def _handle_complete_job(self) -> None:
        if self._queue_api_unavailable():
            return
        from app.queue_manager import COMPLETION_STATUSES, complete_claimed_job

        payload = self._read_json_object(max_bytes=20_000)
        if payload is None:
            return

        job_id = payload.get("job_id")
        status = payload.get("status")
        error = payload.get("error")
        claim_token = payload.get("claim_token")
        if not isinstance(job_id, int) or isinstance(job_id, bool):
            self._send_json(400, {"error": "job_id (int) required"})
            return
        if status not in COMPLETION_STATUSES:
            self._send_json(400, {"error": f"status must be one of {COMPLETION_STATUSES}"})
            return
        if error is not None and not isinstance(error, str):
            self._send_json(400, {"error": "error must be a string"})
            return

        row = self._queue_conn.execute(
            "SELECT id FROM jobs WHERE id = ?", (job_id,)
        ).fetchone()
        if row is None:
            self._send_json(404, {"error": f"job_id {job_id} not found"})
            return

        if not isinstance(claim_token, str) or not claim_token:
            self._send_json(400, {"error": "claim_token (from /api/claim-job) required"})
            return

        if not complete_claimed_job(self._queue_conn, job_id, claim_token, status, error):
            logger.warning("Queue API: rejected %s for job %s: not the current claim", status, job_id)
            self._send_json(409, {"error": "This is not the current claim on the job. Nothing was changed."})
            return
        logger.info("Queue API: job %s -> %s", job_id, status)
        self._send_json(200, {"ok": True})

    def _handle_chat_api(self) -> None:
        origin = self.headers.get("Origin")
        if origin is not None and origin != f"http://{self.headers.get('Host', '')}":
            # Another page in the browser cannot read the answer, but it could keep the model busy.
            self._send_json(403, {"error": "Requests from other web pages are not accepted"})
            return
        payload = self._read_json_object(max_bytes=200_000)
        if payload is None:
            return

        raw_messages = payload.get("messages")
        if not isinstance(raw_messages, list) or not raw_messages:
            self._send_json(400, {"error": "messages required"})
            return

        clean_messages = []
        for m in raw_messages:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            content = m.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                clean_messages.append({"role": role, "content": content.strip()[:4000]})
        if not clean_messages or clean_messages[-1]["role"] != "user":
            self._send_json(400, {"error": "Last message must be from the user"})
            return

        cfg = self._config
        host_arg = payload.get("host") or None

        from app.llm import get_provider, qa_ollama_kwargs, OllamaProvider
        if host_arg:
            base_url = _resolve_host(cfg, str(host_arg))
            provider = OllamaProvider(base_url=base_url, model=getattr(cfg, "ollama_model", "llama3.1:8b"))
        else:
            provider = get_provider(cfg)

        if not provider:
            self._send_json(503, {"error": "LLM not configured"})
            return
        if not provider.is_available():
            self._send_json(503, {"error": f"LLM provider not available: {provider.name}"})
            return

        question = clean_messages[-1]["content"]
        from app.prompts import CHAT_SYSTEM_PROMPT, looks_like_no_info, with_notes
        from app.retrieval import gather_context

        ctx = gather_context(self._conn, self._vec, cfg, question, article_limit=2)

        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Connection", "close")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        full_reply = ""
        try:
            for token in provider.chat_stream(with_notes(clean_messages, ctx.parts), system_prompt=CHAT_SYSTEM_PROMPT,
                                              max_tokens=1024, temperature=cfg.qa_temperature,
                                              **qa_ollama_kwargs(provider, cfg)):
                full_reply += token
                self.wfile.write(token.encode("utf-8"))
                self.wfile.flush()
        except Exception as e:
            logger.error("Chat stream error: %s", e)
            try:
                self.wfile.write(f"\n[error: {e}]".encode("utf-8"))
            except Exception:
                pass
            return

        # Don't cite sources the model itself just said it didn't use — that's actively
        # misleading (seen in use: happened for both an off-topic question and a species
        # genuinely absent from this corpus). looks_like_no_info() checks for a negative
        # phrase near the start AND no digits anywhere in the reply — the digit check matters
        # because "doesn't mention 45C... it actually recommends 25-30C" also matches the
        # negative phrase (correcting a false premise) but is a real grounded answer that
        # should keep its sources; a genuine "I don't know" bail-out in this numeric-heavy
        # domain never contains a figure.
        display_sources = [
            (s.title or s.id) if s.type == "video" else f"[{s.label}] {s.title}"
            for s in ctx.sources
        ]
        if display_sources and not looks_like_no_info(full_reply):
            try:
                self.wfile.write((_SOURCES_MARKER + json.dumps(display_sources)).encode("utf-8"))
                self.wfile.flush()
            except Exception:
                pass

        _log_chat_turn(cfg, question, full_reply.strip(), display_sources, host_arg)

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    def _read_json_object(self, max_bytes: int) -> Optional[dict]:
        """Read the request body as a JSON object, or answer 400 and return None."""
        length = int(self.headers.get("Content-Length", 0) or 0)
        if length <= 0 or length > max_bytes:
            self._send_json(400, {"error": "Invalid request body"})
            return None
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": "Invalid JSON"})
            return None
        if not isinstance(payload, dict):
            self._send_json(400, {"error": "The body must be a JSON object"})
            return None
        return payload

    def _send_html(self, content: str) -> None:
        encoded = content.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _send_json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_404(self) -> None:
        body = _page("Not Found", "<h1>404 — Not Found</h1>").encode("utf-8")
        self.send_response(404)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, code: int, message: str) -> None:
        body = _page("Error", f"<h1>Error {code}</h1><pre>{html_mod.escape(message)}</pre>").encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _redirect(self, location: str) -> None:
        self.send_response(302)
        self.send_header("Location", location)
        self.end_headers()




# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _fmt_duration(seconds: Optional[int]) -> str:
    if not seconds:
        return ""
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h {m:02d}m"
    return f"{m}m {s:02d}s"


# ---------------------------------------------------------------------------
# Server entry point
# ---------------------------------------------------------------------------

def _is_ip_address(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:  # another hostname, or "" which means every interface
        return False


def run_server(
    config: Config,
    port: int = 8765,
    open_browser: bool = True,
    host: str = "localhost",
    enable_queue_api: bool = False,
    _server_holder: Optional[list] = None,
) -> None:
    """Start the VKE web UI. Blocks until Ctrl+C.

    `host="localhost"` (the default) only accepts local connections — safe,
    unchanged behavior. Pass `host="0.0.0.0"` to accept LAN connections; this is
    an explicit opt-in, not the default, since it shows the notes to every device
    on the LAN, without authentication.

    `enable_queue_api` lets callers change jobs and has no authentication either, so
    it raises ValueError unless `host` is a loopback address. A worker on another
    machine can reach it through an SSH tunnel.

    `_server_holder`: test-only hook. If given a list, the HTTPServer instance
    is appended to it right after binding, before serve_forever() blocks —
    lets a test running this in a background thread retrieve the server and
    call .shutdown() for a clean stop (closing the sqlite connections via the
    `finally` block below), instead of leaving a daemon thread holding the DB
    file open for the rest of the process's life.
    """
    if enable_queue_api and not _is_loopback(host):
        raise ValueError(f"the queue API has no login, so it only runs on localhost, not on {host!r}. "
                         f"Use an SSH tunnel to reach it from another machine.")

    from app.db import get_connection
    from app.embeddings import init_vec

    conn = get_connection(config.database_file)
    vec = init_vec(conn)  # may create tables — must run before the read-only pragma below
    conn.execute("PRAGMA query_only = ON")

    # Queue API writes (claim/complete) need a real writable connection —
    # deliberately separate from `conn` above so the browsing/chat UI's
    # read-only guarantee never has to be relaxed to support this.
    queue_conn = None
    if enable_queue_api:
        queue_conn = get_connection(config.database_file)

    # Build a handler class that captures config, conn, and vec availability
    class Handler(VKEHandler):
        _config = config
        _conn = conn
        _vec = vec
        _queue_conn = queue_conn
        _host = host

    server = HTTPServer((host, port), Handler)
    port = server.server_port  # port 0 means any free port
    if _server_holder is not None:
        _server_holder.append(server)
    url = f"http://{host}:{port}"
    print(f"VKE web UI running at {url}")
    if enable_queue_api:
        print(f"Queue API enabled: POST {url}/api/claim-job, POST {url}/api/complete-job, GET {url}/api/queue-status")
    print("Press Ctrl+C to stop.\n")

    if open_browser:
        import webbrowser
        try:
            webbrowser.open(f"http://localhost:{port}" if host == "0.0.0.0" else url)
        except Exception:
            pass

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        conn.close()
        if queue_conn is not None:
            queue_conn.close()
        print("\nServer stopped.")
