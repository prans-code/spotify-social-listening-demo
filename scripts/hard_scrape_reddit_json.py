"""Collect public Reddit posts through Reddit's public search JSON (no login).

Writes data/raw/<Brand>.csv with: id, platform, subreddit, created_utc, text,
query. No usernames are collected. Run src/prepare_data.py afterwards.

Example:
    python -I scripts/hard_scrape_reddit_json.py --brand Spotify \
        --subreddits "spotify,truespotify,music" --queries "spotify,spotify app,spotify ads"

Check Reddit's current terms and rate limits before running; Reddit may
block or throttle unauthenticated requests.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
USER_AGENT = "social-listening-dashboard/1.0 (research script)"


def fetch_posts(subreddit: str, query: str, limit: int, window: str) -> list[dict]:
    url = f"https://www.reddit.com/r/{subreddit}/search.json"
    params = {"q": query, "restrict_sr": 1, "sort": "new", "t": window, "limit": min(limit, 100)}
    for attempt in range(6):
        r = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=30)
        if r.status_code == 200:
            return [c.get("data", {}) for c in r.json().get("data", {}).get("children", [])]
        time.sleep(2 + attempt * 2)   # back off on 429/403 and transient errors
    return []


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--brand", required=True)
    ap.add_argument("--subreddits", required=True, help="Comma-separated list")
    ap.add_argument("--queries", required=True, help="Comma-separated list")
    ap.add_argument("--limit", type=int, default=100, help="Posts per subreddit and query (max 100)")
    ap.add_argument("--time", default="year", choices=["hour", "day", "week", "month", "year", "all"])
    ap.add_argument("--sleep", type=float, default=1.5, help="Seconds between requests")
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()

    subreddits = [s.strip() for s in args.subreddits.split(",") if s.strip()]
    queries = [q.strip() for q in args.queries.split(",") if q.strip()]

    rows, seen = [], set()
    for sr in subreddits:
        for q in queries:
            for p in fetch_posts(sr, q, args.limit, args.time):
                pid = p.get("id")
                if not pid or pid in seen:
                    continue
                seen.add(pid)
                title = (p.get("title") or "").strip()
                body = (p.get("selftext") or "").strip()
                text = f"{title}\n\n{body}".strip() if body else title
                if not text:
                    continue
                rows.append({
                    "id": pid,
                    "platform": "reddit",
                    "subreddit": p.get("subreddit") or sr,
                    "created_utc": pd.to_datetime(p.get("created_utc"), unit="s", utc=True),
                    "text": text,
                    "query": q,
                })
            time.sleep(args.sleep)

    new = pd.DataFrame(rows)
    if new.empty:
        raise SystemExit("No posts collected. Try broader queries or a longer --time window.")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / f"{args.brand}.csv"
    if args.append and out_path.exists():
        new = pd.concat([pd.read_csv(out_path, dtype={"id": str}), new], ignore_index=True)
        new = new.drop_duplicates(subset=["platform", "id"], keep="first")
    new.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Wrote {len(rows):,} posts; {len(new):,} rows in {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
