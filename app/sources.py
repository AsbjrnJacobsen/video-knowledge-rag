"""External knowledge sources: Wikipedia, PubMed, Semantic Scholar."""
from __future__ import annotations

import json
import re
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request

_UA = "VideoKnowledgeExtractor/1.0"


def _get_json(url: str, timeout: int = 20, retries: int = 4) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": _UA, "Accept": "application/json"})
    delay = 2.0
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < retries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            raise
    raise RuntimeError(f"Failed after {retries} retries: {url}")


# ---------------------------------------------------------------------------
# Wikipedia
# ---------------------------------------------------------------------------

def fetch_wikipedia(conn: sqlite3.Connection, topic: str, limit: int = 5, lang: str = "en") -> int:
    """Fetch Wikipedia article extracts for *topic* in *lang* (e.g. 'de', 'fr'). Returns count stored."""
    base = f"https://{lang}.wikipedia.org/w/api.php"
    search_url = (
        f"{base}?action=query&list=search"
        f"&srsearch={urllib.parse.quote(topic)}&srlimit={limit}&format=json&utf8=1"
    )
    data = _get_json(search_url)
    results = data.get("query", {}).get("search", [])
    if not results:
        return 0

    stored = 0
    for r in results:
        page_id = str(r["pageid"])
        article_id = f"wikipedia-{lang}:{page_id}"
        if conn.execute("SELECT 1 FROM articles WHERE article_id=?", (article_id,)).fetchone():
            continue

        time.sleep(1.0)  # be polite — Wikipedia is aggressive with 429s
        extract_url = (
            f"{base}?action=query&prop=extracts"
            f"&explaintext=1&pageids={page_id}&format=json&utf8=1"
        )
        try:
            pd = _get_json(extract_url)
            content = pd["query"]["pages"][page_id].get("extract", "") or ""
            content = content[:12000]
        except Exception:
            content = _strip_tags(r.get("snippet", ""))

        title = r["title"]
        url = f"https://{lang}.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
        source_tag = f"wikipedia-{lang}" if lang != "en" else "wikipedia"
        conn.execute(
            "INSERT OR IGNORE INTO articles (article_id, source, url, title, content)"
            " VALUES (?, ?, ?, ?, ?)",
            (article_id, source_tag, url, title, content),
        )
        conn.commit()
        stored += 1
    return stored


# ---------------------------------------------------------------------------
# PubMed (NCBI E-utilities — no API key required, free)
# ---------------------------------------------------------------------------

def fetch_pubmed(conn: sqlite3.Connection, topic: str, limit: int = 10) -> int:
    """Fetch PubMed abstracts for *topic* via E-utilities. Returns count stored.
    NCBI rate limit: 3 req/s without API key — we stay well under that."""
    time.sleep(0.4)
    search_url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        f"?db=pubmed&term={urllib.parse.quote(topic)}&retmax={limit}&retmode=json"
    )
    data = _get_json(search_url)
    ids = data.get("esearchresult", {}).get("idlist", [])
    if not ids:
        return 0

    fetch_url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        f"?db=pubmed&id={','.join(ids)}&retmode=xml&rettype=abstract"
    )
    req = urllib.request.Request(fetch_url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=30) as resp:
        xml = resp.read().decode("utf-8")

    return _ingest_pubmed_xml(conn, xml)


def _ingest_pubmed_xml(conn: sqlite3.Connection, xml: str) -> int:
    stored = 0
    for art_xml in re.findall(r"<PubmedArticle>(.*?)</PubmedArticle>", xml, re.DOTALL):
        m = re.search(r"<PMID[^>]*>(\d+)</PMID>", art_xml)
        if not m:
            continue
        pmid = m.group(1)
        article_id = f"pubmed:{pmid}"
        if conn.execute("SELECT 1 FROM articles WHERE article_id=?", (article_id,)).fetchone():
            continue

        tm = re.search(r"<ArticleTitle>(.*?)</ArticleTitle>", art_xml, re.DOTALL)
        title = _strip_tags(tm.group(1)) if tm else ""

        abstracts = re.findall(r"<AbstractText[^>]*>(.*?)</AbstractText>", art_xml, re.DOTALL)
        abstract = " ".join(_strip_tags(t) for t in abstracts)

        last_names = re.findall(r"<LastName>(.*?)</LastName>", art_xml)
        authors = ", ".join(last_names[:5])
        if len(last_names) > 5:
            authors += " et al."

        ym = re.search(r"<PubDate>.*?<Year>(\d+)</Year>", art_xml, re.DOTALL)
        pub_year = ym.group(1) if ym else None

        conn.execute(
            "INSERT OR IGNORE INTO articles"
            " (article_id, source, url, title, authors, published_at, abstract)"
            " VALUES (?, 'pubmed', ?, ?, ?, ?, ?)",
            (article_id, f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
             title, authors, pub_year, abstract),
        )
        conn.commit()
        stored += 1
    return stored


# ---------------------------------------------------------------------------
# Semantic Scholar (open API — no auth needed for basic search)
# ---------------------------------------------------------------------------

def fetch_semantic_scholar(conn: sqlite3.Connection, topic: str, limit: int = 10) -> int:
    """Fetch paper metadata from Semantic Scholar. Returns count stored.
    Free API: ~1 req/s — callers should sleep between invocations."""
    time.sleep(1.5)
    url = (
        "https://api.semanticscholar.org/graph/v1/paper/search"
        f"?query={urllib.parse.quote(topic)}"
        f"&fields=title,authors,abstract,year,externalIds"
        f"&limit={limit}"
    )
    data = _get_json(url)
    papers = data.get("data", [])
    stored = 0
    for p in papers:
        paper_id = p.get("paperId", "")
        if not paper_id:
            continue
        article_id = f"s2:{paper_id}"
        if conn.execute("SELECT 1 FROM articles WHERE article_id=?", (article_id,)).fetchone():
            continue

        title = p.get("title") or ""
        abstract = p.get("abstract") or ""
        author_list = p.get("authors") or []
        authors = ", ".join(a.get("name", "") for a in author_list[:5])
        if len(author_list) > 5:
            authors += " et al."
        year = str(p["year"]) if p.get("year") else None
        art_url = f"https://www.semanticscholar.org/paper/{paper_id}"

        conn.execute(
            "INSERT OR IGNORE INTO articles"
            " (article_id, source, url, title, authors, published_at, abstract)"
            " VALUES (?, 'semantic_scholar', ?, ?, ?, ?, ?)",
            (article_id, art_url, title, authors, year, abstract),
        )
        conn.commit()
        stored += 1
    return stored


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def search_articles(conn: sqlite3.Connection, query: str, limit: int = 5) -> list[dict]:
    """FTS5 search across articles; LIKE fallback if FTS unavailable."""
    try:
        rows = conn.execute(
            """SELECT a.article_id, a.source, a.url, a.title, a.authors,
                      a.abstract, a.content
               FROM article_fts af
               JOIN articles a ON a.id = af.rowid
               WHERE article_fts MATCH ?
               ORDER BY rank
               LIMIT ?""",
            (query, limit),
        ).fetchall()
        if rows:
            return [dict(r) for r in rows]
    except Exception:
        pass
    pat = f"%{query}%"
    rows = conn.execute(
        """SELECT article_id, source, url, title, authors, abstract, content
           FROM articles WHERE title LIKE ? OR abstract LIKE ? OR content LIKE ?
           LIMIT ?""",
        (pat, pat, pat, limit),
    ).fetchall()
    return [dict(r) for r in rows]


def count_articles(conn: sqlite3.Connection) -> dict[str, int]:
    rows = conn.execute(
        "SELECT source, COUNT(*) as cnt FROM articles GROUP BY source"
    ).fetchall()
    return {r["source"]: r["cnt"] for r in rows}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _strip_tags(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text).strip()
