"""Find days when talk about a topic jumped, explain them, and match news.

Reads data/live/counts.csv and data/live/<Brand>/posts.csv (after live_update.py)
and writes data/live/events.json, which export_dashboard.py puts on the page.

    python -I src/events.py              # detect, explain with Gemini, match news
    python -I src/events.py --no-ai      # detect and match news only

1. Detect. Only Bluesky is used, because it is the one source collected the same
   way for every day (YouTube comments arrive weeks after a video, so YouTube
   only covers recent days). Each day is compared with the 14 days before it
   (at least 7 needed):
   - volume spike: the day's post count is unusually high. A robust z-score on
     log counts (median and MAD of the earlier days) of at least 3, and at least
     1.5 times the usual count.
   - negativity or positivity jump: the share of negative (or positive) opinion
     posts is higher than the earlier days. A two-proportion z-test of at least
     3, a rise of at least 10 percentage points, and at least 30 opinion posts.
   The current, unfinished day is never flagged.
2. Match news. Headlines from the day before to the day after come from GDELT
   (free, worldwide, no key). If GDELT refuses or finds nothing, the Guardian's
   Open Platform is tried (free non-commercial key in GUARDIAN_API_KEY).
3. Explain. Gemini reads that day's opinion posts and the headlines, writes a
   short explanation and says which headlines, if any, relate. Results are
   cached, so a day is explained once.

The explanations are written from samples of posts and can be wrong. They
point to likely causes; they are not proof.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sentiment_hybrid import MODEL, get_api_key  # noqa: E402

CONFIG = ROOT / "config" / "brands.json"
LIVE_DIR = ROOT / "data" / "live"
COUNTS = LIVE_DIR / "counts.csv"
OUT = LIVE_DIR / "events.json"
CACHE = LIVE_DIR / "events_cache.json"

BASELINE_DAYS = 14
MIN_BASELINE_DAYS = 7
VOLUME_Z = 3.0
VOLUME_RATIO = 1.5
SHARE_Z = 3.0
SHARE_RISE = 0.10
MIN_OPINIONS = 30
MAX_EXPLAIN_PER_BRAND = 8
POSTS_PER_PROMPT = 60
PROMPT_VERSION = "events-v1"
USER_AGENT = "social-listening-dashboard/1.0 (research project)"

SIGNAL_TEXT = {
    "volume": "many more posts than usual",
    "negative": "a larger share of negative opinions than usual",
    "positive": "a larger share of positive opinions than usual",
}

PROMPT = """You explain a jump in public discussion about {brand} on {date}.
What the numbers show: {signals}.
Below are opinion posts from that day (usernames are masked) and news headlines
from {news_from} to {news_to}.

Write:
- headline: what happened, at most 12 words, plain English.
- summary: two short sentences on what people were saying and why it stood out.
- trigger: the most likely cause in a few words, or "unclear" if the posts and
  headlines do not show one.
- news_match: the numbers of the headlines that are clearly about the same thing
  people were discussing (an empty list if none are).
- confidence: high if posts and a headline point to the same clear cause,
  medium if the posts show a clear cause but no headline confirms it,
  low otherwise.
Base everything on the posts and headlines given. Do not name individual users.

Headlines:
{headlines}

Posts:
{posts}"""

SCHEMA = {"type": "OBJECT", "properties": {
    "headline": {"type": "STRING"},
    "summary": {"type": "STRING"},
    "trigger": {"type": "STRING"},
    "news_match": {"type": "ARRAY", "items": {"type": "INTEGER"}},
    "confidence": {"type": "STRING", "enum": ["high", "medium", "low"]}},
    "required": ["headline", "summary", "trigger", "news_match", "confidence"]}


# ---------------------------------------------------------------- detection
def daily_series(brand: str, counts: pd.DataFrame) -> pd.DataFrame:
    """One row per day: Bluesky volume and opinion sentiment counts."""
    vol = (counts[(counts["brand"] == brand) & (counts["platform"] == "bluesky")]
           .groupby("created_date")["posts"].sum().rename("volume"))
    path = LIVE_DIR / brand / "posts.csv"
    p = pd.read_csv(path, dtype={"id": str}) if path.exists() else pd.DataFrame(
        columns=["created_date", "platform", "is_opinion", "sentiment_label"])
    p = p[(p["platform"] == "bluesky") & (p["sentiment_label"] != "pending")]
    p = p[p["is_opinion"].astype(str).str.lower() == "true"]
    s = p.pivot_table(index="created_date", columns="sentiment_label", values="platform",
                      aggfunc="size", fill_value=0)
    for lab in ("positive", "neutral", "negative"):
        if lab not in s:
            s[lab] = 0
    s["opinions"] = s[["positive", "neutral", "negative"]].sum(axis=1)
    d = pd.concat([vol, s[["opinions", "positive", "neutral", "negative"]]], axis=1).fillna(0)
    d = d.astype(int).sort_index()
    return d


def detect(d: pd.DataFrame, today: str) -> list[dict]:
    events = []
    dates = list(d.index)
    for i, day in enumerate(dates):
        if day >= today:
            continue
        base = d.iloc[max(0, i - BASELINE_DAYS):i]
        if len(base) < MIN_BASELINE_DAYS:
            continue
        row = d.loc[day]
        signals = []

        # volume spike, on log counts with median and MAD
        logs = base["volume"].map(math.log1p)
        med = logs.median()
        mad = (logs - med).abs().median()
        z = (math.log1p(row["volume"]) - med) / (1.4826 * mad + 0.05)
        usual = math.expm1(med)
        if z >= VOLUME_Z and row["volume"] >= VOLUME_RATIO * usual:
            signals.append({"type": "volume", "z": round(z, 1), "value": int(row["volume"]),
                            "usual": round(usual)})

        # sentiment share jumps, two-proportion z-test against the pooled baseline
        n, N = row["opinions"], base["opinions"].sum()
        if n >= MIN_OPINIONS and N >= MIN_OPINIONS:
            for lab in ("negative", "positive"):
                k, K = row[lab], base[lab].sum()
                p1, p0 = k / n, K / N
                pool = (k + K) / (n + N)
                se = math.sqrt(pool * (1 - pool) * (1 / n + 1 / N)) if 0 < pool < 1 else 0
                zz = (p1 - p0) / se if se else 0
                if zz >= SHARE_Z and p1 - p0 >= SHARE_RISE:
                    signals.append({"type": lab, "z": round(zz, 1), "value": round(p1, 3),
                                    "usual": round(p0, 3), "n": int(n)})
        if signals:
            events.append({"date": day, "signals": signals,
                           "score": round(max(s["z"] for s in signals), 1)})
    return events


def describe(signals: list[dict]) -> str:
    parts = []
    for s in signals:
        if s["type"] == "volume":
            parts.append(f"{s['value']:,} Bluesky posts against a usual {s['usual']:,} a day")
        else:
            parts.append(f"{100 * s['value']:.0f}% of opinions were {s['type']} against a usual "
                         f"{100 * s['usual']:.0f}%")
    return "; ".join(parts)


# ---------------------------------------------------------------- news
def env_key(name: str) -> str:
    v = os.environ.get(name, "")
    if not v and os.name == "nt":
        try:
            v = subprocess.run(["powershell", "-NoProfile", "-Command",
                                f"[Environment]::GetEnvironmentVariable('{name}','User')"],
                               capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            v = ""
    return v


def gdelt(query: str, start: datetime, end: datetime) -> list[dict] | None:
    """Headlines from GDELT, or None if GDELT kept refusing."""
    params = {"query": f'"{query}" sourcelang:english', "mode": "artlist", "format": "json",
              "maxrecords": 15, "sort": "hybridrel",
              "startdatetime": start.strftime("%Y%m%d%H%M%S"), "enddatetime": end.strftime("%Y%m%d%H%M%S")}
    for wait in (0, 15, 45):
        time.sleep(wait or 6)               # GDELT asks for one request every 5 seconds
        try:
            r = requests.get("https://api.gdeltproject.org/api/v2/doc/doc", params=params,
                             headers={"User-Agent": USER_AGENT}, timeout=60)
        except requests.RequestException:
            continue
        if r.status_code == 200 and r.text.strip().startswith("{"):
            return [{"title": a.get("title", "").strip(), "url": a.get("url", ""),
                     "source": a.get("domain") or urlparse(a.get("url", "")).netloc,
                     "date": a.get("seendate", "")[:8], "image": a.get("socialimage", "")}
                    for a in r.json().get("articles", []) if a.get("title")]
        if r.status_code == 200:            # empty answer means no articles
            return []
    return None


def guardian(query: str, start: datetime, end: datetime, key: str) -> list[dict] | None:
    if not key:
        return None
    try:
        r = requests.get("https://content.guardianapis.com/search", timeout=30, params={
            "q": f'"{query}"', "from-date": start.strftime("%Y-%m-%d"), "to-date": end.strftime("%Y-%m-%d"),
            "order-by": "relevance", "page-size": 10, "show-fields": "thumbnail", "api-key": key})
    except requests.RequestException:
        return None
    if r.status_code != 200:
        return None
    return [{"title": x.get("webTitle", ""), "url": x.get("webUrl", ""), "source": "theguardian.com",
             "date": x.get("webPublicationDate", "")[:10].replace("-", ""),
             "image": (x.get("fields") or {}).get("thumbnail", "")}
            for x in r.json().get("response", {}).get("results", [])]


def find_news(query: str, day: str, guardian_key: str) -> tuple[list[dict], str]:
    d = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    start, end = d - timedelta(days=1), d + timedelta(days=2)
    items = gdelt(query, start, end)
    source = "GDELT"
    if not items:
        g = guardian(query, start, end - timedelta(days=1), guardian_key)
        if g is not None and (g or items is None):
            items, source = g, "The Guardian"
    if items is None:
        return [], "news search failed"
    seen, out = set(), []
    for a in items:                          # drop repeated headlines
        t = a["title"].lower()
        if t and t not in seen:
            seen.add(t)
            out.append(a)
    return out[:12], source


# ---------------------------------------------------------------- explanation
class Explainer:
    def __init__(self) -> None:
        from google import genai
        from google.genai import types
        key = get_api_key()
        if not key:
            raise SystemExit("GEMINI_API_KEY is not set.")
        self.types, self.client, self.last = types, genai.Client(api_key=key), 0.0

    def explain(self, prompt: str) -> dict | None:
        cfg = self.types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=SCHEMA, temperature=0,
            thinking_config=self.types.ThinkingConfig(thinking_level="minimal"))
        for attempt in range(3):
            time.sleep(max(0.0, 4.5 - (time.time() - self.last)))
            self.last = time.time()
            try:
                r = self.client.models.generate_content(model=MODEL, contents=prompt, config=cfg)
                return json.loads(r.text)
            except Exception as e:
                msg = str(e).lower()
                if "per day" in msg or "perday" in msg:
                    return None
                time.sleep(10 * (attempt + 1))
        return None


def day_posts(brand: str, day: str) -> pd.DataFrame:
    p = pd.read_csv(LIVE_DIR / brand / "posts.csv", dtype={"id": str})
    p = p[(p["created_date"] == day) & (p["platform"] == "bluesky")
          & (p["is_opinion"].astype(str).str.lower() == "true")]
    p = p.assign(_r=p["id"].map(lambda i: hashlib.sha256(i.encode()).hexdigest()))
    return p.sort_values("_r").head(POSTS_PER_PROMPT)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-ai", action="store_true", help="Skip Gemini explanations")
    ap.add_argument("--no-news", action="store_true", help="Skip news matching")
    args = ap.parse_args()

    brands = json.loads(CONFIG.read_text(encoding="utf-8"))["brands"]
    counts = pd.read_csv(COUNTS)
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    gkey = "" if args.no_news else env_key("GUARDIAN_API_KEY")
    ai = None if args.no_ai else Explainer()

    out = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "method": {"baseline_days": BASELINE_DAYS, "volume_z": VOLUME_Z, "volume_ratio": VOLUME_RATIO,
                      "share_z": SHARE_Z, "share_rise": SHARE_RISE, "min_opinions": MIN_OPINIONS},
           "brands": {}}
    for b in brands:
        name = b["name"]
        series = daily_series(name, counts)
        found = detect(series, today)
        found.sort(key=lambda e: e["score"], reverse=True)
        for e in found[:MAX_EXPLAIN_PER_BRAND]:
            key = f"{name}|{e['date']}"
            c = cache.get(key, {})
            if not args.no_news and "news" not in c:
                c["news"], c["news_source"] = find_news(name, e["date"], gkey)
                if c["news_source"] == "news search failed":
                    c.pop("news")             # try again next run
            e["news"] = c.get("news", [])
            e["news_source"] = c.get("news_source", "")
            posts = day_posts(name, e["date"])
            fp = hashlib.sha256((PROMPT_VERSION + describe(e["signals"]) + ",".join(posts["id"])
                                 + "|".join(a["title"] for a in e["news"])).encode()).hexdigest()[:16]
            if ai and c.get("fp") != fp and len(posts):
                d = datetime.strptime(e["date"], "%Y-%m-%d")
                prompt = PROMPT.format(
                    brand=name, date=f"{d.day} {d:%B %Y}", signals=describe(e["signals"]),
                    news_from=f"{(d - timedelta(days=1)).day} {(d - timedelta(days=1)):%B}",
                    news_to=f"{(d + timedelta(days=1)).day} {(d + timedelta(days=1)):%B %Y}",
                    headlines="\n".join(f"{i + 1}. {a['title']} ({a['source']})" for i, a in enumerate(e["news"]))
                              or "(none found)",
                    posts="\n".join(f"- [{r.sentiment_label}] {str(r.text)[:300]}" for r in posts.itertuples()))
                res = ai.explain(prompt)
                if res:
                    c.update(fp=fp, explanation=res)
            exp = c.get("explanation")
            if exp and c.get("fp") == fp:
                e["explanation"] = {k: exp[k] for k in ("headline", "summary", "trigger", "confidence")}
                e["news_match"] = [i - 1 for i in exp.get("news_match", []) if 1 <= i <= len(e["news"])]
            cache[key] = c
            CACHE.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
        found.sort(key=lambda e: e["date"])
        out["brands"][name] = {
            "series": [{"date": i, **{k: int(v) for k, v in r.items()}} for i, r in series.iterrows()],
            "events": found,
        }
        print(f"{name}: {len(series)} days, {len(found)} events "
              f"({sum('explanation' in e for e in found)} explained, {sum(bool(e.get('news')) for e in found)} with news)")
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
