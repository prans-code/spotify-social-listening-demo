"""Collect recent public YouTube comments for each brand in config/brands.json.

Uses Google's official YouTube Data API v3, which needs a free API key in the
YOUTUBE_API_KEY environment variable (on Windows, a user environment variable
also works). For each brand query it finds videos published in the last
`--video-days` days (search.list, 100 quota units per query) and reads their
newest comments (commentThreads.list, 1 unit per page), keeping those from the
last `--days` days. The default daily run uses well under 1,000 of the free
10,000 units a day.

Writes (appends, without duplicates) data/raw/live/<Brand>.csv with:
id, platform, subreddit, created_utc, text, query.

Privacy: no channel names, commenter names or author IDs are stored. The
comment ID is a one-way hash of YouTube's comment ID.

Examples:
    python -I scripts/collect_youtube.py
    python -I scripts/collect_youtube.py --brand "Apple Music" --days 30 --video-days 30
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "brands.json"
OUT_DIR = ROOT / "data" / "raw" / "live"
API = "https://www.googleapis.com/youtube/v3"
COLUMNS = ["id", "platform", "subreddit", "created_utc", "text", "query"]


def get_api_key() -> str | None:
    key = os.environ.get("YOUTUBE_API_KEY")
    if not key and sys.platform == "win32":
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "[Environment]::GetEnvironmentVariable('YOUTUBE_API_KEY','User')"],
                capture_output=True, text=True, timeout=30)
            key = out.stdout.strip()
        except Exception:
            key = ""
    return key or None


def call(endpoint: str, params: dict, key: str) -> dict:
    r = requests.get(f"{API}/{endpoint}", params={**params, "key": key}, timeout=30)
    if r.status_code == 403 and "commentsDisabled" in r.text:
        return {}
    if r.status_code != 200:
        reason = r.json().get("error", {}).get("message", r.text[:200]) if r.text else ""
        raise RuntimeError(f"YouTube {endpoint} returned HTTP {r.status_code}: {reason}")
    return r.json()


def find_videos(query: str, video_days: float, max_videos: int, key: str) -> list[str]:
    after = (datetime.now(timezone.utc) - timedelta(days=video_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    data = call("search", {"part": "id", "q": query, "type": "video", "order": "relevance",
                           "publishedAfter": after, "relevanceLanguage": "en",
                           "maxResults": max_videos}, key)
    return [it["id"]["videoId"] for it in data.get("items", []) if it.get("id", {}).get("videoId")]


def video_comments(video_id: str, since: datetime, max_pages: int, key: str) -> list[dict]:
    rows, token = [], None
    for _ in range(max_pages):
        params = {"part": "snippet", "videoId": video_id, "order": "time",
                  "maxResults": 100, "textFormat": "plainText"}
        if token:
            params["pageToken"] = token
        data = call("commentThreads", params, key)
        reached_old = False
        for it in data.get("items", []):
            sn = it["snippet"]["topLevelComment"]["snippet"]
            created = datetime.fromisoformat(sn["publishedAt"].replace("Z", "+00:00"))
            if created < since:
                reached_old = True
                continue
            text = (sn.get("textOriginal") or sn.get("textDisplay") or "").strip()
            if text:
                rows.append({"id": "yt_" + hashlib.sha256(it["id"].encode()).hexdigest()[:16],
                             "created_utc": created.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                             "text": text})
        token = data.get("nextPageToken")
        if reached_old or not token:
            break
    return rows


def excluded(text: str, terms: list[str]) -> bool:
    low = text.lower()
    return any(t.lower() in low for t in terms)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--brand", help="Only this brand (default: all in config/brands.json)")
    ap.add_argument("--days", type=float, default=2, help="Keep comments from the last N days (default 2)")
    ap.add_argument("--video-days", type=float, default=14, help="Search videos from the last N days (default 14)")
    ap.add_argument("--videos", type=int, default=8, help="Videos per query (default 8)")
    ap.add_argument("--pages", type=int, default=3, help="Comment pages per video, 100 each (default 3)")
    args = ap.parse_args()

    key = get_api_key()
    if not key:
        raise SystemExit("YOUTUBE_API_KEY is not set. See the README section 'API keys'.")

    brands = json.loads(CONFIG.read_text(encoding="utf-8"))["brands"]
    if args.brand:
        brands = [b for b in brands if b["name"].lower() == args.brand.lower()]
        if not brands:
            raise SystemExit(f"Brand '{args.brand}' is not in {CONFIG}")

    since = datetime.now(timezone.utc) - timedelta(days=args.days)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for brand in brands:
        rows: list[dict] = []
        for q in brand.get("youtube_queries", []):
            vids = find_videos(q, args.video_days, args.videos, key)
            got = []
            for v in vids:
                got += video_comments(v, since, args.pages, key)
            for r in got:
                r.update(platform="youtube", subreddit="youtube", query=q)
            print(f"{brand['name']}: '{q}' -> {len(vids)} videos, {len(got)} comments")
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
