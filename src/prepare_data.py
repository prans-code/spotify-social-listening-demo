"""Turn raw scraper output into the per-brand files the dashboard reads.

Input:  data/raw/<Brand>.csv  (output of scripts/hard_scrape_reddit_json.py)
Output: data/archive/reddit/<Brand>/posts.csv  (the Reddit archive; live data comes from src/live_update.py)
Next:   src/sentiment_hybrid.py apply (adds the final sentiment label), then
        src/export_dashboard.py

What it does
- keeps only the columns the analysis needs (no author, like count or URL columns)
- masks usernames, @handles and e-mail addresses inside post text
- removes duplicate posts
- scores every post with VADER
- estimates a post date from the Reddit post ID when the raw file has no
  timestamp (see estimate_reddit_date)

Usage:
    python -I src/prepare_data.py                     # all brands in data/raw
    python -I src/prepare_data.py --raw-dir path/to/raw --estimate-dates
"""
from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
BRANDS_DIR = ROOT / "data" / "archive" / "reddit"

COLUMNS = [
    "id", "brand", "platform", "community", "query", "created_date",
    "date_is_estimated", "text", "vader_compound", "vader_label",
]

# Reddit post IDs are base-36 counters that increase over time, so a post's
# ID can be mapped to an approximate creation date by interpolating between
# reference points with known dates. The anchors below come from this
# dataset's collection window (searches limited to the past year, collected
# on 16 February 2026) and one post whose exact timestamp is known.
# Accuracy is roughly +/- 2 weeks, so the dashboard only shows monthly trends.
DATE_ANCHORS = [
    ("1iqq86z", "2025-02-16 12:00"),   # oldest post returned by the one-year search window
    ("1pstqwe", "2025-12-22 07:40"),   # post with a known timestamp
    ("1r6jd2d", "2026-02-16 12:00"),   # newest post on the collection day
]

_USER_RE = re.compile(r"(?<![\w/])/?u/[A-Za-z0-9_-]{2,}", re.IGNORECASE)
_HANDLE_RE = re.compile(r"(?<![\w.])@[A-Za-z0-9_.-]{2,}")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_SOCIAL_LABEL_RE = re.compile(r"\b(IG|Insta|Instagram|TikTok|Twitter|Twitch|Snapchat|Snap)\s*:\s*@?[A-Za-z0-9_.]{2,}", re.IGNORECASE)
_PROFILE_URL_RE = re.compile(r"\b(instagram\.com|tiktok\.com|twitter\.com|x\.com|twitch\.tv)/@?[A-Za-z0-9_.]+", re.IGNORECASE)
# International (+880 1712 345678), local starting with 0 (01712-345678) or North American (555-123-4567)
_PHONE_RE = re.compile(r"(?<![\w.,/=-])(?:\+\d[\d ().-]{7,14}\d|0\d{2,4}[ -]?\d{3}[ -]?\d{3,4}|\(?[2-9]\d{2}\)?[ .-]\d{3}[ .-]\d{4})(?![\w-])")
_INVITE_RE = re.compile(r"[^\s]+ (has invited you)")   # Spotify Blend invitations name the sender


def mask_identifiers(text: str) -> str:
    text = _EMAIL_RE.sub("[email]", text)
    text = _PHONE_RE.sub("[phone]", text)
    text = _PROFILE_URL_RE.sub(r"\1/[user]", text)
    text = _SOCIAL_LABEL_RE.sub(r"\1: [user]", text)
    text = _INVITE_RE.sub(r"[user] \1", text)
    text = _USER_RE.sub("u/[user]", text)
    text = _HANDLE_RE.sub("@[user]", text)
    return text


def tidy_text(text: str) -> str:
    text = html.unescape(str(text)).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def estimate_reddit_date(post_ids: pd.Series) -> pd.Series:
    xs = np.array([int(i, 36) for i, _ in DATE_ANCHORS], dtype=float)
    ys = np.array([pd.Timestamp(d).value for _, d in DATE_ANCHORS], dtype=float)
    slope_lo = (ys[1] - ys[0]) / (xs[1] - xs[0])
    slope_hi = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
    n = post_ids.astype(str).apply(lambda s: int(s, 36)).astype(float).to_numpy()
    est = np.interp(n, xs, ys)
    est = np.where(n < xs[0], ys[0] + (n - xs[0]) * slope_lo, est)
    est = np.where(n > xs[-1], ys[-1] + (n - xs[-1]) * slope_hi, est)
    return pd.Series(pd.to_datetime(est.astype("int64")).normalize(), index=post_ids.index)


def vader_label(compound: float) -> str:
    if compound >= 0.05:
        return "positive"
    if compound <= -0.05:
        return "negative"
    return "neutral"


def prepare_brand(raw_path: Path, brand: str, estimate_dates: bool) -> pd.DataFrame:
    df = pd.read_csv(raw_path, dtype={"id": str})
    df["platform"] = df.get("platform", "reddit").fillna("reddit").astype(str).str.lower()

    # Use the recorded timestamp where there is one. Otherwise estimate the
    # date from the Reddit post ID; rows with neither are dropped rather than
    # given an invented date.
    recorded = (
        pd.to_datetime(df["created_utc"], errors="coerce", utc=True).dt.tz_localize(None)
        if "created_utc" in df.columns and not estimate_dates
        else pd.Series(pd.NaT, index=df.index)
    )
    is_reddit_id = df["platform"].eq("reddit") & df.get("id", pd.Series(index=df.index)).notna()
    estimated = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    if is_reddit_id.any():
        estimated[is_reddit_id] = estimate_reddit_date(df.loc[is_reddit_id, "id"])
    df["created_date"] = recorded.dt.normalize().fillna(estimated)
    df["date_is_estimated"] = recorded.isna() & estimated.notna()
    df = df.dropna(subset=["created_date"]).copy()

    df["text"] = df["text"].fillna("").map(tidy_text).map(mask_identifiers)
    df = df[df["text"].str.len() > 0]
    if "id" not in df.columns:
        df["id"] = ""
    df["id"] = df["id"].fillna("").astype(str)
    no_id = df["id"].eq("")
    df.loc[no_id, "id"] = "yt_" + pd.util.hash_pandas_object(df.loc[no_id, "text"], index=False).astype(str).str[:12]
    df = df.drop_duplicates(subset=["id"]).drop_duplicates(subset=["text"])

    df["brand"] = brand
    df["community"] = df.get("subreddit", "").fillna("").astype(str).str.replace(r"^r/", "", regex=True).str.lower()
    df["query"] = df.get("query", "").fillna("").astype(str).str.lower()

    analyzer = SentimentIntensityAnalyzer()
    df["vader_compound"] = df["text"].map(lambda t: round(analyzer.polarity_scores(t)["compound"], 4))
    df["vader_label"] = df["vader_compound"].map(vader_label)

    df["created_date"] = df["created_date"].dt.strftime("%Y-%m-%d")
    return df[COLUMNS].sort_values(["created_date", "id"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--out-dir", type=Path, default=BRANDS_DIR)
    ap.add_argument("--estimate-dates", action="store_true",
                    help="Ignore any created_utc column and estimate dates from Reddit post IDs")
    args = ap.parse_args()

    raw_files = sorted(args.raw_dir.glob("*.csv"))
    if not raw_files:
        raise SystemExit(f"No raw CSV files found in {args.raw_dir}")

    for path in raw_files:
        brand = path.stem
        out = prepare_brand(path, brand, args.estimate_dates)
        out_dir = args.out_dir / brand
        out_dir.mkdir(parents=True, exist_ok=True)
        out.to_csv(out_dir / "posts.csv", index=False, encoding="utf-8")
        print(f"{brand}: {len(out):,} posts, {out['created_date'].min()} to {out['created_date'].max()}")


if __name__ == "__main__":
    main()
