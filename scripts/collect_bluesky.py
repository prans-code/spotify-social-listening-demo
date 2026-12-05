"""Collect recent public Bluesky posts for each brand in config/brands.json.

Uses Bluesky's public search (app.bsky.feed.searchPosts on api.bsky.app), which
needs no login. Logged-out search refuses page cursors, so the script walks
back in time with the `until` filter instead: each request asks for the newest
posts older than the oldest one already seen, until it reaches `--days` ago.

Writes (appends, without duplicates) data/raw/live/<Brand>.csv with:
id, platform, subreddit, created_utc, text, query.

Privacy: no handles, display names or author IDs are stored. The post ID is a
one-way hash of the post's address, enough to drop duplicates on later runs.

Examples:
    python -I scripts/collect_bluesky.py                 # last 2 days, all brands
    python -I scripts/collect_bluesky.py --days 30       # first backfill
    python -I scripts/collect_bluesky.py --brand Nike
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "brands.json"
OUT_DIR = ROOT / "data" / "raw" / "live"
URL = "https://api.bsky.app/xrpc/app.bsky.feed.searchPosts"
USER_AGENT = "social-listening-dashboard/1.0 (research project)"
COLUMNS = ["id", "platform", "subreddit", "created_utc", "text", "query"]


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def parse_time(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def search(query: str, until: datetime, since: datetime, session: requests.Session) -> list[dict]:
    params = {"q": query, "limit": 100, "sort": "latest", "lang": "en",
              "since": iso(since), "until": iso(until)}
    for attempt in range(5):
        r = session.get(URL, params=params, timeout=30)
        if r.status_code == 200:
            return r.json().get("posts", [])
        if r.status_code in (429, 500, 502, 503):
            time.sleep(5 * (attempt + 1))
            continue
        raise RuntimeError(f"Bluesky search returned HTTP {r.status_code} for '{query}'")
    raise RuntimeError(f"Bluesky search kept failing for '{query}'")


def collect_query(query: str, days: float, max_pages: int, pause: float,
                  session: requests.Session) -> list[dict]:
    since = datetime.now(timezone.utc) - timedelta(days=days)
    now = until = datetime.now(timezone.utc)
    rows: list[dict] = []
    for _ in range(max_pages):
        posts = search(query, until, since, session)
        if not posts:
            break
        oldest = until
        for p in posts:
            rec = p.get("record", {})
            created = parse_time(rec.get("createdAt"))
            indexed = parse_time(p.get("indexedAt"))
            # Some posts carry a made-up date (imported old tweets say 2010, a few
            # say next year). Only dates inside the searched window move it back;
            # posts dated outside the collection period are not kept.
            stamps = [t for t in (created, indexed) if t and since <= t <= until]
            if stamps:
                oldest = min(oldest, min(stamps))
            text = (rec.get("text") or "").strip()
            if not text or not created or not (since <= created <= now):
                continue
            rows.append({
                "id": "bsky_" + hashlib.sha256(p["uri"].encode()).hexdigest()[:16],
                "platform": "bluesky",
                "subreddit": "bluesky",
                "created_utc": iso(created),
                "text": text,
                "query": query,
            })
        # Pages can hold slightly fewer than 100 posts even when more exist,
        # so stop only when the window stops moving back in time.
        if oldest >= until:
            # A page with no usable date: step back an hour rather than stop.
            oldest = until - timedelta(hours=1)
            if oldest <= since:
                break
        until = oldest
        time.sleep(pause)
    return rows


def excluded(text: str, terms: list[str]) -> bool:
    low = text.lower()
    return any(t.lower() in low for t in terms)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--brand", help="Only this brand (default: all in config/brands.json)")
    ap.add_argument("--days", type=float, default=2, help="How far back to collect (default 2)")
    ap.add_argument("--max-pages", type=int, default=80,
                    help="Requests per query, 100 posts each (busy brands reach about 2,000 posts a day)")
    ap.add_argument("--sleep", type=float, default=1.0, help="Seconds between requests")
    args = ap.parse_args()

    brands = json.loads(CONFIG.read_text(encoding="utf-8"))["brands"]
    if args.brand:
        brands = [b for b in brands if b["name"].lower() == args.brand.lower()]
        if not brands:
            raise SystemExit(f"Brand '{args.brand}' is not in {CONFIG}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    for brand in brands:
        rows: list[dict] = []
        for q in brand.get("bluesky_queries", []):
            got = collect_query(q, args.days, args.max_pages, args.sleep, session)
            print(f"{brand['name']}: '{q}' -> {len(got)} posts")
            rows += got
        new = pd.DataFrame(rows, columns=COLUMNS)
        new = new[~new["text"].map(lambda t: excluded(t, brand.get("exclude_terms", [])))]
        path = OUT_DIR / f"{brand['name']}.csv"
        old = pd.read_csv(path, dtype={"id": str}) if path.exists() else pd.DataFrame(columns=COLUMNS)
        merged = pd.concat([old, new], ignore_index=True).drop_duplicates("id", keep="first")
        merged.to_csv(path, index=False)
        print(f"{brand['name']}: {len(merged) - len(old)} new, {len(merged)} in {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
