"""Collect public YouTube comments for a search query (no API key).

Uses yt-dlp to find videos and youtube-comment-downloader to read comments.
Appends to data/raw/<Brand>.csv with: id, platform, subreddit ("youtube"),
created_utc, text, query. Commenter names are not collected. Run
src/prepare_data.py afterwards.

Example:
    python -I scripts/hard_scrape_youtube_posts.py --brand Spotify --query "spotify app" --videos 5

YouTube's terms restrict automated access; check them before running.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from youtube_comment_downloader import SORT_BY_RECENT, YoutubeCommentDownloader

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"


def search_video_ids(query: str, max_videos: int) -> list[str]:
    out = subprocess.check_output(
        ["yt-dlp", f"ytsearch{max_videos}:{query}", "--dump-single-json", "--skip-download",
         "--flat-playlist", "--no-warnings"],
        text=True, encoding="utf-8",
    )
    return [e["id"] for e in json.loads(out).get("entries", []) if e.get("id")][:max_videos]


def fetch_comments(video_id: str, max_comments: int) -> list[dict]:
    rows = []
    gen = YoutubeCommentDownloader().get_comments_from_url(
        f"https://www.youtube.com/watch?v={video_id}", sort_by=SORT_BY_RECENT)
    for c in gen:
        text = (c.get("text") or "").strip()
        if not text:
            continue
        ts = c.get("time_parsed")
        rows.append({
            "id": f"yt_{c.get('cid')}" if c.get("cid") else None,
            "text": text,
            "created_utc": pd.to_datetime(ts, unit="s", utc=True) if ts else None,
        })
        if len(rows) >= max_comments:
            break
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--brand", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--videos", type=int, default=5)
    ap.add_argument("--comments", type=int, default=150, help="Comments per video")
    args = ap.parse_args()

    rows = []
    for vid in tqdm(search_video_ids(args.query, args.videos), desc="videos"):
        try:
            comments = fetch_comments(vid, args.comments)
        except Exception as e:  # one failing video should not stop the run
            print(f"skipped {vid}: {type(e).__name__}")
            continue
        for c in comments:
            rows.append({**c, "platform": "youtube", "subreddit": "youtube", "query": args.query})

    new = pd.DataFrame(rows)
    if new.empty:
        raise SystemExit("No comments collected.")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / f"{args.brand}.csv"
    if out_path.exists():
        new = pd.concat([pd.read_csv(out_path, dtype={"id": str}), new], ignore_index=True)
        new = new.drop_duplicates(subset=["platform", "text"], keep="first")
    new.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Collected {len(rows):,} comments; {len(new):,} rows in {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
