"""BBC News Afaan Oromoo scraper (assignment stage 1: data collection).

Crawls https://www.bbc.com/afaanoromoo with ``requests`` + ``BeautifulSoup`` and turns each
article into a record with raw and Qubee-normalized text. The output feeds three parts of the
project:

- ``articles.jsonl``  one JSON record per article (metadata, raw paragraphs, normalized text)
- ``corpus.txt``      one normalized paragraph per line, for BPE tokenizer training
- ``broadcast_candidates.csv``  articles that embed audio/video, laid out like the
  ``data/broadcasts/manifest.csv`` that ``scripts/eval_broadcasts.py`` reads, so clips can be
  collected and transcribed by hand for the real-broadcast evaluation set

Crawling is polite: robots.txt is honoured, requests are spaced by ``delay`` seconds and only
pages under ``/afaanoromoo`` are followed. Parsing functions take HTML strings so they can be
tested without network access.
"""

from __future__ import annotations

import csv
import json
import re
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator
from urllib.parse import urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser

from bs4 import BeautifulSoup

from src.normalize import normalize_qubee_text, script_profile

BASE_URL = "https://www.bbc.com"
HOME_URL = f"{BASE_URL}/afaanoromoo"
USER_AGENT = "afaan-oromoo-asr-summarizer/1.0 (academic NLP course project)"

# Article pages: /afaanoromoo/articles/<id>; legacy pages: /afaanoromoo/<slug>-<8+ digits>
# (excluding "institutional-…" about/privacy pages, which share the legacy shape)
_ARTICLE_PATH_RE = re.compile(r"^/afaanoromoo/(?:articles/[a-z0-9]+|(?!institutional-)[a-z-]+-\d{8,})$")
# Listing pages worth following to discover more articles
_LISTING_PATH_RE = re.compile(r"^/afaanoromoo(?:/topics/[a-z0-9]+|/popular/read)?$")
_MEDIA_BLOCK_TYPES = {"video", "audio", "media", "aresMedia", "mediaBlock"}
_MIN_PARAGRAPH_CHARS = 20

MANIFEST_FIELDS = ["audio_file", "source", "reference_transcript", "reference_summary"]
CANDIDATE_FIELDS = MANIFEST_FIELDS + ["url", "title", "published", "media_types"]


@dataclass
class Article:
    url: str
    title: str
    description: str
    published: str
    paragraphs: list[str]
    text: str
    media_types: list[str] = field(default_factory=list)
    latin_ratio: float = 1.0

    @property
    def has_media(self) -> bool:
        return bool(self.media_types)

    def to_dict(self) -> dict:
        out = asdict(self)
        out["has_media"] = self.has_media
        return out


# --------------------------------------------------------------------------- URL helpers


def canonical_url(href: str, base: str = BASE_URL) -> str | None:
    """Resolve ``href`` against ``base`` and return it without query/fragment, or None if
    it leaves bbc.com/afaanoromoo."""
    url, _ = urldefrag(urljoin(base, href))
    parsed = urlparse(url)
    if parsed.netloc not in ("www.bbc.com", "bbc.com") or not parsed.path.startswith("/afaanoromoo"):
        return None
    return f"https://www.bbc.com{parsed.path.rstrip('/')}"


def is_article_url(url: str) -> bool:
    return bool(_ARTICLE_PATH_RE.match(urlparse(url).path))


def is_listing_url(url: str) -> bool:
    return bool(_LISTING_PATH_RE.match(urlparse(url).path))


def extract_links(html: str, base: str = BASE_URL) -> tuple[list[str], list[str]]:
    """Return ``(article_urls, listing_urls)`` linked from a page, de-duplicated in order."""
    soup = BeautifulSoup(html, "html.parser")
    articles: dict[str, None] = {}
    listings: dict[str, None] = {}
    for a in soup.find_all("a", href=True):
        url = canonical_url(a["href"], base)
        if url is None:
            continue
        if is_article_url(url):
            articles[url] = None
        elif is_listing_url(url):
            listings[url] = None
    return list(articles), list(listings)


# --------------------------------------------------------------------------- article parsing


def _json_ld_article(soup: BeautifulSoup) -> dict:
    for tag in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(tag.string or "")
        except json.JSONDecodeError:
            continue
        nodes = data.get("@graph", [data]) if isinstance(data, dict) else data
        for node in nodes if isinstance(nodes, list) else []:
            if isinstance(node, dict) and "Article" in str(node.get("@type", "")):
                return node
    return {}


def _meta(soup: BeautifulSoup, prop: str) -> str:
    tag = soup.find("meta", attrs={"property": prop}) or soup.find("meta", attrs={"name": prop})
    return (tag.get("content") or "").strip() if tag else ""


def _block_types(node) -> Iterator[str]:
    if isinstance(node, dict):
        if isinstance(node.get("type"), str):
            yield node["type"]
        for value in node.values():
            yield from _block_types(value)
    elif isinstance(node, list):
        for value in node:
            yield from _block_types(value)


def _media_types(soup: BeautifulSoup) -> list[str]:
    found: set[str] = set()
    next_data = soup.find("script", id="__NEXT_DATA__")
    if next_data and next_data.string:
        try:
            blocks = json.loads(next_data.string)["props"]["pageProps"]["pageData"]["content"]
        except (json.JSONDecodeError, KeyError, TypeError):
            blocks = None
        found.update(t for t in _block_types(blocks) if t in _MEDIA_BLOCK_TYPES)
    for tag in ("audio", "video"):
        if soup.find(tag):
            found.add(tag)
    return sorted(found)


def _paragraphs(soup: BeautifulSoup) -> list[str]:
    root = soup.find("main") or soup
    # BBC marks body text with CSS-module classes such as "Paragraph_paragraph__7b6wa";
    # this skips image captions and copyright lines that are also <p> tags.
    tags = root.select('p[class*="Paragraph_paragraph"]') or root.find_all("p")
    out: list[str] = []
    for p in tags:
        text = " ".join(p.get_text(" ", strip=True).split())
        if len(text) >= _MIN_PARAGRAPH_CHARS and text not in out:
            out.append(text)
    return out


def parse_article(html: str, url: str) -> Article | None:
    """Parse a BBC Afaan Oromoo article page. Returns None if it has no body text."""
    soup = BeautifulSoup(html, "html.parser")
    ld = _json_ld_article(soup)
    paragraphs = _paragraphs(soup)
    if not paragraphs:
        return None

    h1 = soup.find("h1")
    title = ld.get("headline") or (h1.get_text(" ", strip=True) if h1 else "") or _meta(soup, "og:title")
    time_tag = soup.find("time")
    published = ld.get("datePublished") or _meta(soup, "article:published_time") or (
        time_tag.get("datetime", "") if time_tag else ""
    )
    normalized = [normalize_qubee_text(p) for p in paragraphs]
    text = "\n".join(p for p in normalized if p)
    return Article(
        url=url,
        title=normalize_qubee_text(title),
        description=normalize_qubee_text(ld.get("description") or _meta(soup, "og:description")),
        published=published,
        paragraphs=paragraphs,
        text=text,
        media_types=_media_types(soup),
        latin_ratio=latin_ratio(" ".join(paragraphs)),
    )


def latin_ratio(text: str) -> float:
    """Share of script-bearing tokens written in Latin (Qubee) letters; 1.0 if none."""
    counts = script_profile(text)["token_counts"]
    scripted = sum(n for name, n in counts.items() if name != "other")
    return round(counts.get("latin", 0) / scripted, 4) if scripted else 1.0


# --------------------------------------------------------------------------- crawling


Fetcher = Callable[[str], "str | None"]


def make_fetcher(delay: float = 1.0, timeout: float = 20.0, respect_robots: bool = True) -> Fetcher:
    """Build a rate-limited, robots.txt-aware HTTP GET function."""
    import requests

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    robots = RobotFileParser(f"{BASE_URL}/robots.txt")
    if respect_robots:
        try:
            robots.parse(session.get(robots.url, timeout=timeout).text.splitlines())
        except requests.RequestException:
            robots.allow_all = True
    last = [0.0]

    def fetch(url: str) -> str | None:
        if respect_robots and not robots.can_fetch(USER_AGENT, url):
            return None
        wait = delay - (time.monotonic() - last[0])
        if wait > 0:
            time.sleep(wait)
        last[0] = time.monotonic()
        try:
            resp = session.get(url, timeout=timeout)
        except requests.RequestException:
            return None
        return resp.text if resp.ok else None

    return fetch


def crawl(
    fetch: Fetcher,
    seeds: Iterable[str] = (HOME_URL,),
    max_articles: int = 200,
    max_listing_pages: int = 30,
    min_latin_ratio: float = 0.9,
    log: Callable[[str], None] = lambda _msg: None,
) -> Iterator[Article]:
    """Breadth-first crawl: listing pages are expanded first, then their articles are parsed.

    Articles whose text is mostly non-Latin (e.g. Amharic pages) are skipped via
    ``min_latin_ratio``.
    """
    listings = deque(dict.fromkeys(seeds))
    seen_listings: set[str] = set()
    queue: deque[str] = deque()
    seen_articles: set[str] = set()
    yielded = 0

    while yielded < max_articles and (queue or listings):
        if listings and (not queue or len(seen_listings) < max_listing_pages):
            page = listings.popleft()
            if page in seen_listings or len(seen_listings) >= max_listing_pages:
                continue
            seen_listings.add(page)
            html = fetch(page)
            if not html:
                continue
            found_articles, found_listings = extract_links(html, page)
            if is_article_url(page):
                found_articles.insert(0, page)
            queue.extend(u for u in found_articles if u not in seen_articles)
            seen_articles.update(found_articles)
            listings.extend(u for u in found_listings if u not in seen_listings)
            log(f"[listing] {page}: +{len(found_articles)} articles")
            continue

        url = queue.popleft()
        html = fetch(url)
        if not html:
            continue
        article = parse_article(html, url)
        if article is None or article.latin_ratio < min_latin_ratio:
            log(f"[skip] {url}")
            continue
        yielded += 1
        log(f"[{yielded}/{max_articles}] {article.title[:70]}")
        yield article


# --------------------------------------------------------------------------- outputs


def write_outputs(articles: Iterable[Article], out_dir: str | Path) -> dict:
    """Write ``articles.jsonl``, ``corpus.txt`` and ``broadcast_candidates.csv``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {"articles": 0, "with_media": 0, "paragraphs": 0, "words": 0}
    with (
        (out_dir / "articles.jsonl").open("w", encoding="utf-8") as jf,
        (out_dir / "corpus.txt").open("w", encoding="utf-8") as cf,
        (out_dir / "broadcast_candidates.csv").open("w", encoding="utf-8", newline="") as mf,
    ):
        writer = csv.DictWriter(mf, fieldnames=CANDIDATE_FIELDS)
        writer.writeheader()
        for art in articles:
            jf.write(json.dumps(art.to_dict(), ensure_ascii=False) + "\n")
            lines = [line for line in art.text.split("\n") if line]
            cf.writelines(line + "\n" for line in lines)
            stats["articles"] += 1
            stats["paragraphs"] += len(lines)
            stats["words"] += sum(len(line.split()) for line in lines)
            if art.has_media:
                stats["with_media"] += 1
                writer.writerow({
                    "audio_file": "",
                    "source": "BBC Afaan Oromoo",
                    "reference_transcript": "",
                    "reference_summary": "",
                    "url": art.url,
                    "title": art.title,
                    "published": art.published,
                    "media_types": ";".join(art.media_types),
                })
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats
