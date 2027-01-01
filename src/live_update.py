"""Daily live update: raw Bluesky/YouTube posts -> sampled, labelled live data.

Run after the collectors (scripts/collect_bluesky.py, scripts/collect_youtube.py):

    python -I src/live_update.py              # prepare, count, sample, label
    python -I src/live_update.py --no-label   # everything except Gemini

What it does, per brand in config/brands.json:
1. Prepares data/raw/live/<Brand>.csv with src/prepare_data.py (tidy text,
   mask usernames, drop duplicates, VADER score). Exact timestamps, no estimates.
2. Counts every collected post per day and platform into data/live/counts.csv.
   The raw files are not kept between runs, so a day's count keeps the highest
   figure seen across runs.
3. Keeps a random sample of up to SAMPLE_PER_DAY posts per brand per day in
   data/live/<Brand>/posts.csv. The sample is chosen by a hash of the post ID,
   so it stays the same when the day is collected again.
4. Labels sampled posts with Gemini (free tier): sentiment, subject, and
   whether the post is an opinion at all (adverts, song shares and bots are
   not). Labels are cached in data/live/gemini_labels.csv. When the daily
   request budget or the free quota runs out, the rest stay "pending" and are
   labelled on the next run.
5. Drops posts older than KEEP_DAYS, and YouTube rows older than YOUTUBE_KEEP_DAYS.
6. Never saves the wording of YouTube comments. YouTube allows comment text to
   be stored for 30 days, and everything saved here stays in the public git
   history for good. The text is used for labelling, then left out of the file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prepare_data import prepare_brand  # noqa: E402
from sentiment_hybrid import ASPECTS, LABELS, MODEL, get_api_key  # noqa: E402

CONFIG = ROOT / "config" / "brands.json"
RAW_DIR = ROOT / "data" / "raw" / "live"
LIVE_DIR = ROOT / "data" / "live"
COUNTS_PATH = LIVE_DIR / "counts.csv"
CACHE_PATH = LIVE_DIR / "gemini_labels.csv"
STATUS_PATH = LIVE_DIR / "status.json"

SAMPLE_PER_DAY = 200
KEEP_DAYS = 90
YOUTUBE_KEEP_DAYS = 30
BATCH_SIZE = 20
MAX_REQUESTS_PER_RUN = 300        # stays well inside the free tier's daily limit
MIN_SECONDS_BETWEEN_CALLS = 4.5   # free tier allows about 15 requests a minute
MAX_CHARS = 1200
PROMPT_VERSION = "live-v2"
EMOTIONS = ["joy", "excitement", "gratitude", "surprise", "none",
            "disappointment", "frustration", "anger", "sadness", "fear"]
STANCES = ["favour", "against", "neutral", "not_applicable"]
INTENTS = ["none", "cancel", "switch", "buy_or_try", "recommend"]
EXTRA = ["emotion", "stance", "intent", "competitor", "sarcasm", "aspects_detail"]

PROMPT = """You label public social media posts for a public-sentiment dashboard.
The topic is: {brand}.
For each post, return:
- is_opinion: true if the author expresses a view, experience, question or complaint
  that relates to {brand}. false for adverts, deals, shop listings, automatic
  "now playing" or song-share posts, news headlines with no comment, spam and bot posts,
  and posts where "{brand}" means something unrelated.
- sentiment: the overall tone the author expresses (positive, neutral or negative).
  Use neutral for questions, announcements, factual posts or mixed posts with no clear lean.
- aspect: the main subject of the post, one of: {aspects}.
- aspects_detail: every subject the post gives a view on (at most 3), each with its own
  sentiment. "Love the app, hate the price" gives features_ux positive and pricing negative.
- emotion: the strongest emotion the author shows, one of: {emotions}.
- stance: is the author for or against {brand} itself (for a company or product: do they
  favour using it; for an issue or policy: do they support it)? One of: {stances}.
  Use not_applicable when the post takes no position.
- intent: does the author say they will act? cancel (stop using or leave), switch (move to
  a named alternative), buy_or_try (start, buy or try), recommend (tell others to use it),
  or none.
- competitor: the alternative they mention switching to or comparing with, as a short
  name, or an empty string.
- sarcasm: true if the literal words mean the opposite of what the author means.
Return one JSON object per post, using the same id.

Posts:
{posts}"""

POST_COLUMNS = [
    "id", "brand", "platform", "community", "query", "created_date", "date_is_estimated",
    "text", "vader_compound", "vader_label", "aspect", "is_opinion",
    "sentiment_label", "sentiment_source",
] + EXTRA


def stable_rank(post_id: str) -> int:
    return int(hashlib.sha256(post_id.encode()).hexdigest()[:12], 16)


# ---------------------------------------------------------------- counts
def update_counts(prepared: dict[str, pd.DataFrame]) -> pd.DataFrame:
    new = pd.concat(
        [d.groupby(["created_date", "platform"]).size().rename("posts").reset_index().assign(brand=b)
         for b, d in prepared.items() if len(d)],
        ignore_index=True,
    ) if prepared else pd.DataFrame(columns=["created_date", "platform", "posts", "brand"])
    old = pd.read_csv(COUNTS_PATH) if COUNTS_PATH.exists() else new.iloc[0:0]
    counts = (pd.concat([old, new], ignore_index=True)
              .groupby(["brand", "created_date", "platform"], as_index=False)["posts"].max())
    return counts


# ---------------------------------------------------------------- sampling
def merge_sample(brand: str, fresh: pd.DataFrame) -> pd.DataFrame:
    path = LIVE_DIR / brand / "posts.csv"
    old = pd.read_csv(path, dtype={"id": str}) if path.exists() else pd.DataFrame(columns=POST_COLUMNS)
    # A YouTube comment that was never labelled has no saved text: take it again if it was collected again.
    old = old[~((old["platform"] == "youtube") & (old["sentiment_label"] == "pending"))]
    both = pd.concat([old, fresh.reindex(columns=POST_COLUMNS)], ignore_index=True)
    both = both.drop_duplicates("id", keep="first")       # keep existing labels
    both["_rank"] = both["id"].map(stable_rank)
    both = (both.sort_values("_rank")
                .groupby("created_date", group_keys=False).head(SAMPLE_PER_DAY)
                .drop(columns="_rank"))
    cutoff = (datetime.now(timezone.utc) - timedelta(days=KEEP_DAYS)).strftime("%Y-%m-%d")
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    both = both[(both["created_date"] >= cutoff) & (both["created_date"] <= today)]   # no made-up future dates
    yt_cutoff = (datetime.now(timezone.utc) - timedelta(days=YOUTUBE_KEEP_DAYS)).strftime("%Y-%m-%d")
    both = both[(both["platform"] != "youtube") | (both["created_date"] >= yt_cutoff)]
    both["sentiment_label"] = both["sentiment_label"].fillna("pending")
    both["sentiment_source"] = both["sentiment_source"].fillna("pending")
    return both.sort_values(["created_date", "id"]).reset_index(drop=True)


# ---------------------------------------------------------------- Gemini
class QuotaExhausted(Exception):
    pass


class GeminiBusy(Exception):
    """Gemini is overloaded for now (503 "high demand"): skip this batch, try the next."""


MAX_BUSY_IN_A_ROW = 6   # give up for this run only after this many batches in a row are refused


class Labeller:
    def __init__(self, max_requests: int) -> None:
        from google import genai
        from google.genai import types
        key = get_api_key()
        if not key:
            raise SystemExit("GEMINI_API_KEY is not set.")
        self.types = types
        self.client = genai.Client(api_key=key)
        self.last_call = 0.0
        self.requests = 0
        self.max_requests = max_requests
        self.schema = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
            "id": {"type": "STRING"},
            "is_opinion": {"type": "BOOLEAN"},
            "sentiment": {"type": "STRING", "enum": LABELS},
            "aspect": {"type": "STRING", "enum": ASPECTS},
            "aspects_detail": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
                "aspect": {"type": "STRING", "enum": ASPECTS},
                "sentiment": {"type": "STRING", "enum": LABELS}},
                "required": ["aspect", "sentiment"]}},
            "emotion": {"type": "STRING", "enum": EMOTIONS},
            "stance": {"type": "STRING", "enum": STANCES},
            "intent": {"type": "STRING", "enum": INTENTS},
            "competitor": {"type": "STRING"},
            "sarcasm": {"type": "BOOLEAN"}},
            "required": ["id", "is_opinion", "sentiment", "aspect", "aspects_detail", "emotion",
                         "stance", "intent", "competitor", "sarcasm"]}}

    def call(self, prompt: str):
        if self.requests >= self.max_requests:
            raise QuotaExhausted("request budget for this run used up")
        wait = MIN_SECONDS_BETWEEN_CALLS - (time.time() - self.last_call)
        if wait > 0:
            time.sleep(wait)
        cfg = self.types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=self.schema, temperature=0,
            thinking_config=self.types.ThinkingConfig(thinking_level="minimal"))
        for attempt in range(4):
            self.last_call = time.time()
            self.requests += 1
            try:
                return self.client.models.generate_content(model=MODEL, contents=prompt, config=cfg)
            except Exception as e:
                msg = str(e).lower()
                if "per day" in msg or "perday" in msg or ("quota" in msg and attempt >= 2):
                    raise QuotaExhausted("free daily quota reached") from e
                if any(s in msg for s in ("429", "resource_exhausted", "quota", "503", "500", "unavailable")):
                    time.sleep(min(60, 10 * 2 ** attempt))
                    continue
                raise
        raise GeminiBusy("Gemini kept refusing requests")


def load_cache() -> pd.DataFrame:
    if CACHE_PATH.exists():
        c = pd.read_csv(CACHE_PATH, dtype={"id": str})
        return c[(c["model"] == MODEL) & (c["prompt_version"] == PROMPT_VERSION)]
    return pd.DataFrame(columns=["id", "gemini_label", "aspect", "is_opinion", *EXTRA, "model", "prompt_version"])


def label_pending(samples: dict[str, pd.DataFrame], max_requests: int,
                  batch_size: int = BATCH_SIZE) -> tuple[int, str]:
    cache = load_cache()
    todo = {b: d[~d["id"].isin(cache["id"]) & d["text"].notna()] for b, d in samples.items()}
    if sum(len(d) for d in todo.values()) == 0:
        return 0, "nothing to label"
    # Newest day first, taking brands in turn, so that if the quota runs out
    # every brand has its most recent days labelled.
    jobs = []
    for brand, d in todo.items():
        for day, g in d.groupby("created_date"):
            for start in range(0, len(g), batch_size):
                jobs.append((day, brand, g.iloc[start:start + batch_size]))
    jobs.sort(key=lambda j: j[0], reverse=True)
    lab = Labeller(max_requests)
    done, note, busy_in_a_row, skipped = 0, "all labelled", 0, 0
    try:
        for _day, brand, batch in jobs:
            payload = json.dumps([{"id": r.id, "text": str(r.text)[:MAX_CHARS]} for r in batch.itertuples()],
                                 ensure_ascii=False)
            try:
                resp = lab.call(PROMPT.format(brand=brand, aspects=", ".join(ASPECTS), emotions=", ".join(EMOTIONS),
                                              stances=", ".join(STANCES), posts=payload))
            except GeminiBusy:
                busy_in_a_row += 1
                skipped += 1
                if busy_in_a_row >= MAX_BUSY_IN_A_ROW:
                    raise QuotaExhausted(f"Gemini was overloaded for {busy_in_a_row} batches in a row")
                continue
            busy_in_a_row = 0
            try:
                items = json.loads(resp.text)
            except (json.JSONDecodeError, TypeError):
                continue
            ids = set(batch["id"])
            rows = {str(it["id"]): {"id": str(it["id"]), "gemini_label": it["sentiment"],
                                    "aspect": it["aspect"], "is_opinion": bool(it["is_opinion"]),
                                    "emotion": it.get("emotion", "none"), "stance": it.get("stance", "not_applicable"),
                                    "intent": it.get("intent", "none"),
                                    "competitor": str(it.get("competitor") or "").strip()[:40],
                                    "sarcasm": bool(it.get("sarcasm", False)),
                                    "aspects_detail": ";".join(f"{a['aspect']}:{a['sentiment']}"
                                                               for a in (it.get("aspects_detail") or [])[:3]
                                                               if a.get("aspect") in ASPECTS and a.get("sentiment") in LABELS),
                                    "model": MODEL, "prompt_version": PROMPT_VERSION}
                    for it in items if str(it.get("id")) in ids
                    and it.get("sentiment") in LABELS and it.get("aspect") in ASPECTS}
            if rows:
                out = pd.DataFrame(rows.values())
                CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
                out.to_csv(CACHE_PATH, mode="a", header=not CACHE_PATH.exists(), index=False)
                done += len(out)
        if skipped:
            note = f"{skipped} batches skipped because Gemini was busy; they wait for the next run"
        print(f"  labelling done: {lab.requests} requests, {skipped} batches skipped because Gemini was busy")
    except QuotaExhausted as e:
        note = f"stopped early: {e}; the rest wait for the next run"
        print(f"  {note}")
    return done, note


def apply_labels(samples: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    cache = load_cache()[["id", "gemini_label", "aspect", "is_opinion", *EXTRA]].drop_duplicates("id", keep="last")
    out = {}
    for brand, d in samples.items():
        d = d.drop(columns=["aspect", "is_opinion", *EXTRA], errors="ignore").merge(cache, on="id", how="left")
        has = d["gemini_label"].notna()
        d["sentiment_label"] = d["gemini_label"].where(has, "pending")
        d["sentiment_source"] = has.map({True: "gemini", False: "pending"})
        out[brand] = d.drop(columns="gemini_label")[POST_COLUMNS]
    return out


def without_youtube_text(d: pd.DataFrame) -> pd.DataFrame:
    return d.assign(text=d["text"].mask(d["platform"] == "youtube"))


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-label", action="store_true", help="Skip Gemini labelling")
    ap.add_argument("--max-requests", type=int, default=MAX_REQUESTS_PER_RUN)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                    help="Posts per Gemini request (a larger batch is useful for a backfill)")
    args = ap.parse_args()

    brands = [b["name"] for b in json.loads(CONFIG.read_text(encoding="utf-8"))["brands"]]
    prepared = {}
    for b in brands:
        raw = RAW_DIR / f"{b}.csv"
        prepared[b] = prepare_brand(raw, b, estimate_dates=False) if raw.exists() else pd.DataFrame()
        print(f"{b}: {len(prepared[b]):,} collected posts after cleaning")

    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    counts = update_counts(prepared)
    cutoff = (datetime.now(timezone.utc) - timedelta(days=KEEP_DAYS)).strftime("%Y-%m-%d")
    counts = counts[counts["created_date"] >= cutoff].sort_values(["brand", "created_date", "platform"])
    counts.to_csv(COUNTS_PATH, index=False)

    samples = {b: merge_sample(b, prepared[b]) for b in brands}
    labelled, note = (0, "labelling skipped") if args.no_label else label_pending(samples, args.max_requests, args.batch_size)
    samples = apply_labels(samples)

    status = {"updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "labelled_this_run": labelled, "labelling_note": note, "brands": {}}
    for b, d in samples.items():
        (LIVE_DIR / b).mkdir(parents=True, exist_ok=True)
        without_youtube_text(d).to_csv(LIVE_DIR / b / "posts.csv", index=False, encoding="utf-8")
        pending = int((d["sentiment_label"] == "pending").sum())
        opinions = int((d["is_opinion"] == True).sum())  # noqa: E712
        status["brands"][b] = {"sampled": len(d), "pending": pending, "opinions": opinions,
                               "collected": int(counts.loc[counts["brand"] == b, "posts"].sum())}
        print(f"{b}: {len(d):,} sampled, {opinions:,} opinions, {pending:,} pending")
    STATUS_PATH.write_text(json.dumps(status, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
