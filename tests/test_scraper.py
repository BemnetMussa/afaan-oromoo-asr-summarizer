"""Offline unit tests for the BBC Afaan Oromoo scraper (no network access)."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.scraper import (
    canonical_url,
    crawl,
    extract_links,
    is_article_url,
    is_listing_url,
    latin_ratio,
    parse_article,
    write_outputs,
)

ARTICLE_URL = "https://www.bbc.com/afaanoromoo/articles/c0e97gvwlnvo"

ARTICLE_HTML = """<html><head>
<meta property="og:title" content="OG title - BBC News Afaan Oromoo">
<script type="application/ld+json">{"@context":"https://schema.org","@graph":[{"@type":"ReportageNewsArticle",
 "headline":"Kitaabni ‘Ida’amuu’ arfaffaa maal irratti xiyyeeffata?",
 "description":"MM Abiy kitaaba isaanii arfaffaa maxxansiisaniiru.",
 "datePublished":"2025-08-21T04:20:28.519Z"}]}</script>
<script id="__NEXT_DATA__" type="application/json">{"props":{"pageProps":{"pageData":{"content":{"model":{"blocks":[
 {"type":"headline"},{"type":"video","model":{"blocks":[{"type":"aresMedia"}]}},{"type":"text"}]}}}}}}</script>
</head><body><main>
<h1>Kitaabni Ida'amuu</h1>
<p class="Text_text Copyright_copyright__LGY24">Madda suuraa, FBC</p>
<p class="Text_text Paragraph_paragraph__7b6wa">MM Itoophiyaa Dr Abiy Ahimed kitaaba isaanii ‘Mootummaa Ida’amuu’ jedhu barreessaniiru.</p>
<p class="Text_text Paragraph_paragraph__7b6wa">Odeeffannoo dabalataaf https://www.bbc.com/afaanoromoo ilaalaa​.</p>
<p class="Text_text Paragraph_paragraph__7b6wa">Gabaabaa.</p>
<p class="Text_text Paragraph_paragraph__7b6wa">MM Itoophiyaa Dr Abiy Ahimed kitaaba isaanii ‘Mootummaa Ida’amuu’ jedhu barreessaniiru.</p>
</main></body></html>"""

LISTING_HTML = """<html><body>
<a href="https://www.bbc.com/afaanoromoo/articles/c0e97gvwlnvo">a</a>
<a href="/afaanoromoo/articles/c1721w5enz8o#comments">b</a>
<a href="/afaanoromoo/oduu-12345678">legacy</a>
<a href="/afaanoromoo/articles/c0e97gvwlnvo?at_medium=x">dup</a>
<a href="/afaanoromoo/topics/c06gq6440j8t">topic</a>
<a href="/afaanoromoo/institutional-49281861">about</a>
<a href="/amharic/articles/c123">other service</a>
<a href="https://example.com/afaanoromoo/articles/zzz">offsite</a>
<a href="/afaanoromoo/manifest.json">manifest</a>
</body></html>"""


class UrlTests(unittest.TestCase):
    def test_canonical_url_strips_query_and_fragment(self):
        self.assertEqual(canonical_url("/afaanoromoo/articles/abc?x=1#y"), "https://www.bbc.com/afaanoromoo/articles/abc")

    def test_canonical_url_rejects_other_sites_and_services(self):
        self.assertIsNone(canonical_url("https://example.com/afaanoromoo/articles/abc"))
        self.assertIsNone(canonical_url("/amharic/articles/abc"))

    def test_article_and_listing_patterns(self):
        self.assertTrue(is_article_url(ARTICLE_URL))
        self.assertTrue(is_article_url("https://www.bbc.com/afaanoromoo/oduu-55667788"))
        self.assertFalse(is_article_url("https://www.bbc.com/afaanoromoo/topics/c06gq6440j8t"))
        self.assertTrue(is_listing_url("https://www.bbc.com/afaanoromoo"))
        self.assertTrue(is_listing_url("https://www.bbc.com/afaanoromoo/topics/c06gq6440j8t"))
        self.assertFalse(is_listing_url("https://www.bbc.com/afaanoromoo/manifest.json"))

    def test_extract_links_dedupes_and_classifies(self):
        articles, listings = extract_links(LISTING_HTML)
        self.assertEqual(articles, [
            ARTICLE_URL,
            "https://www.bbc.com/afaanoromoo/articles/c1721w5enz8o",
            "https://www.bbc.com/afaanoromoo/oduu-12345678",
        ])
        self.assertEqual(listings, ["https://www.bbc.com/afaanoromoo/topics/c06gq6440j8t"])


class ParseArticleTests(unittest.TestCase):
    def setUp(self):
        self.article = parse_article(ARTICLE_HTML, ARTICLE_URL)

    def test_metadata_from_json_ld(self):
        self.assertEqual(self.article.title, "Kitaabni 'Ida'amuu' arfaffaa maal irratti xiyyeeffata?")
        self.assertEqual(self.article.published, "2025-08-21T04:20:28.519Z")
        self.assertIn("maxxansiisaniiru", self.article.description)

    def test_body_paragraphs_skip_captions_short_lines_and_duplicates(self):
        self.assertEqual(len(self.article.paragraphs), 2)
        self.assertNotIn("Madda suuraa, FBC", self.article.paragraphs)

    def test_text_is_qubee_normalized(self):
        self.assertIn("'Mootummaa Ida'amuu'", self.article.text)
        self.assertNotIn("https://", self.article.text)
        self.assertNotIn("​", self.article.text)
        self.assertNotIn("’", self.article.text)

    def test_media_detection(self):
        self.assertEqual(self.article.media_types, ["aresMedia", "video"])
        self.assertTrue(self.article.has_media)

    def test_page_without_body_returns_none(self):
        self.assertIsNone(parse_article("<html><body><h1>x</h1></body></html>", ARTICLE_URL))

    def test_latin_ratio(self):
        self.assertEqual(latin_ratio("nagaa jirtaa"), 1.0)
        self.assertEqual(latin_ratio("nagaa ሰላም"), 0.5)
        self.assertEqual(latin_ratio("123 ..."), 1.0)


class CrawlAndOutputTests(unittest.TestCase):
    def test_crawl_with_fake_fetcher(self):
        amharic = ARTICLE_HTML.replace("Paragraph_paragraph__7b6wa\">MM", "Paragraph_paragraph__7b6wa\">ሰላም ሰላም ሰላም ሰላም ሰላም MM")
        pages = {
            "https://www.bbc.com/afaanoromoo": LISTING_HTML,
            ARTICLE_URL: ARTICLE_HTML,
            "https://www.bbc.com/afaanoromoo/articles/c1721w5enz8o": amharic,
            "https://www.bbc.com/afaanoromoo/topics/c06gq6440j8t": "<a href='/afaanoromoo/articles/new1'>n</a>",
            "https://www.bbc.com/afaanoromoo/articles/new1": ARTICLE_HTML,
        }
        fetched: list[str] = []

        def fetch(url):
            fetched.append(url)
            return pages.get(url)

        results = list(crawl(fetch, max_articles=5, min_latin_ratio=0.9))
        urls = [a.url for a in results]
        self.assertEqual(urls, [ARTICLE_URL, "https://www.bbc.com/afaanoromoo/articles/new1"])
        self.assertEqual(len(fetched), len(set(fetched)), "no page fetched twice")

    def test_crawl_respects_max_articles(self):
        pages = {"https://www.bbc.com/afaanoromoo": LISTING_HTML, ARTICLE_URL: ARTICLE_HTML}
        self.assertEqual(len(list(crawl(pages.get, max_articles=1))), 1)

    def test_write_outputs(self):
        article = parse_article(ARTICLE_HTML, ARTICLE_URL)
        with tempfile.TemporaryDirectory() as tmp:
            stats = write_outputs([article], tmp)
            self.assertEqual(stats["articles"], 1)
            self.assertEqual(stats["with_media"], 1)
            records = [json.loads(line) for line in Path(tmp, "articles.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(records[0]["url"], ARTICLE_URL)
            self.assertTrue(records[0]["has_media"])
            corpus = Path(tmp, "corpus.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(corpus), stats["paragraphs"])
            with Path(tmp, "broadcast_candidates.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["url"], ARTICLE_URL)
            self.assertEqual(list(rows[0])[:4], ["audio_file", "source", "reference_transcript", "reference_summary"])


if __name__ == "__main__":
    unittest.main()
