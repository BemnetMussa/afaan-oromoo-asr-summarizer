"""Scrape BBC News Afaan Oromoo into a Qubee-normalized corpus (assignment stage 1).

Usage:
    python scripts/scrape_bbc_afaanoromoo.py --max-articles 200 --out data/scraped/bbc_afaanoromoo

Writes articles.jsonl, corpus.txt, broadcast_candidates.csv and stats.json to --out.
data/ is git-ignored, so scraped text is never committed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.scraper import HOME_URL, crawl, make_fetcher, write_outputs  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/scraped/bbc_afaanoromoo", help="Output directory")
    parser.add_argument("--max-articles", type=int, default=200)
    parser.add_argument("--max-listing-pages", type=int, default=30, help="Home/topic pages to expand")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds between requests")
    parser.add_argument("--min-latin-ratio", type=float, default=0.9, help="Skip mostly non-Qubee pages")
    parser.add_argument("--seed", action="append", help="Extra start URL (repeatable); default is the home page")
    args = parser.parse_args()

    fetch = make_fetcher(delay=args.delay)
    articles = crawl(
        fetch,
        seeds=args.seed or [HOME_URL],
        max_articles=args.max_articles,
        max_listing_pages=args.max_listing_pages,
        min_latin_ratio=args.min_latin_ratio,
        log=lambda msg: print(msg, file=sys.stderr),
    )
    stats = write_outputs(articles, args.out)
    print(json.dumps(stats, indent=2))
    print(f"Wrote {args.out}/{{articles.jsonl,corpus.txt,broadcast_candidates.csv,stats.json}}")


if __name__ == "__main__":
    main()
