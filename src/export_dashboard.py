"""Build a static dashboard page from src/dashboard_template.html.

Two pages share one template:
  --mode live     data/live/<Brand>/posts.csv (Bluesky and YouTube, refreshed
                  daily)              -> docs/index.html
  --mode archive  data/archive/reddit/<Brand>/posts.csv (Reddit, Feb 2025 to
                  Feb 2026)           -> docs/archive.html

The data is embedded as one JSON block in the page, so it works opened from
disk (file://) and on GitHub Pages. Live posts still waiting for an AI label
are left out; posts the AI marked as not an opinion are included but hidden
by default on the page.

What goes into the page, per brand:
  - every post: estimated date, subreddit, platform, AI label, VADER label and
    compound score, main subject (aspect), and text cut to TEXT_CHARS characters
    (no IDs, no usernames, no links);
  - a keyword index of the full post text, so TF-IDF keywords and keyword
    filters can be computed in the browser for any filter combination;
  - topic clusterings (TF-IDF + k-means) for every k from 2 to 10;
  - precomputed AI text: summaries for several focus areas, answers to fixed
    questions, and a label and summary for every topic.

AI text is generated with Gemini when GEMINI_API_KEY is available and cached in
data/sentiment/ai_cache.json; re-runs only call the API for missing entries.
The key is never printed or saved.

Usage:
    python -I src/export_dashboard.py                    # live page
    python -I src/export_dashboard.py --mode archive     # Reddit archive page
    python -I src/export_dashboard.py --no-ai            # do not call Gemini; cached AI text only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sentiment_hybrid import EVAL_PATH, MODEL, get_api_key  # noqa: E402
from live_update import EMOTIONS, INTENTS, STANCES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "src" / "dashboard_template.html"          # Reddit archive page
TECH_TEMPLATE = ROOT / "src" / "technical_template.html"     # live technical view
AI_CACHE = ROOT / "data" / "sentiment" / "ai_cache.json"
STATUS = ROOT / "data" / "live" / "status.json"
REPO_URL = "https://github.com/prans-code/spotify-social-listening-demo"
LIVE_DAYS = 30      # days of live posts shown on the page
MODES = {
    "live": {"dir": ROOT / "data" / "live", "page": ROOT / "docs" / "technical.html",
             "where": "public Bluesky posts and YouTube comments"},
    "archive": {"dir": ROOT / "data" / "archive" / "reddit", "page": ROOT / "docs" / "archive.html",
                "where": "public Reddit discussion"},
}
DATA_RE = re.compile(r'(<script type="application/json" id="data">)(.*?)(</script>)', re.S)

TEXT_CHARS = 600
K_RANGE = range(2, 11)
AI_PROMPT_VERSION = "v1"
MIN_SECONDS_BETWEEN_CALLS = 4.0
LABELS = ["positive", "neutral", "negative"]
ASPECTS = {
    "pricing": "Pricing", "ads": "Ads", "product_quality": "Product quality",
    "features_ux": "Features and app", "content_catalogue": "Content and catalogue",
    "reliability_bugs": "Reliability and bugs", "customer_service": "Customer service",
    "community_culture": "Community and culture", "policy_regulation": "Policy and regulation",
    "ethics_safety": "Ethics and safety", "people_leadership": "People and leadership",
    "news_events": "News and events", "other": "Other",
}
FOCUS = {   # AI summary focus areas: name and the aspects they cover (None = all posts)
    "overall": ("Overall", None),
    "pricing": ("Pricing and ads", ["pricing", "ads"]),
    "product": ("Product, features and content", ["product_quality", "features_ux", "content_catalogue"]),
    "reliability": ("Reliability and service", ["reliability_bugs", "customer_service"]),
}
QUESTIONS = [
    "What are the most common complaints?",
    "What do people praise most?",
    "How do people feel about price and value for money?",
    "Which technical or reliability problems come up?",
    "Which competitors or alternatives do people mention, and how does {brand} compare?",
    "What should the brand team look at first?",
]
EXTRA_STOP = {
    "just", "like", "don", "ve", "im", "really", "know", "think", "get", "got", "would",
    "https", "http", "com", "www", "amp", "x200b", "reddit", "post", "anyone", "does", "did",
    "want", "make", "use", "using", "used", "thanks", "lol", "yeah", "thing", "things", "going",
    "way", "say", "said", "need", "good", "bad", "new", "time", "people", "doesn", "didn",
    "isn", "can", "ll", "re", "one", "also", "even", "still", "much", "back", "see", "look",
    "user", "email",
}


# ---------------------------------------------------------------- data
def load_brand(path: Path, live: bool) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"id": str})
    df["created_date"] = pd.to_datetime(df["created_date"])
    if live:
        # This page shows and groups wording, so it leaves out YouTube comments, whose text is not saved.
        df = df[(df["sentiment_label"] != "pending") & df["text"].notna()].copy()
        df = df[df["created_date"] > df["created_date"].max() - pd.Timedelta(days=LIVE_DAYS)].copy()
        df["is_opinion"] = df["is_opinion"].astype(str).str.lower().eq("true")
    else:
        df["is_opinion"] = True
    if "sentiment_label" not in df:
        df["sentiment_label"] = df["vader_label"]
    df["aspect"] = df["aspect"].fillna("other") if "aspect" in df else "other"
    df["platform"] = df["platform"].fillna("unknown").str.lower()
    df["clean"] = (
        df["text"].str.lower()
        .str.replace(r"http\S+", " ", regex=True)
        .str.replace(r"\[(user|email)\]", " ", regex=True)
        .str.replace(r"[^a-z0-9\s]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
    )
    return df.sort_values("created_date", kind="stable").reset_index(drop=True)


def trim(text: str, n: int = TEXT_CHARS) -> str:
    t = re.sub(r"[ \t]+", " ", str(text)).strip()
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t if len(t) <= n else t[:n - 1].rsplit(" ", 1)[0] + "…"


def vectoriser(brand: str) -> TfidfVectorizer:
    words = re.findall(r"[a-z0-9]+", brand.lower())    # "Apple Music" -> apple, music
    stop = sorted(ENGLISH_STOP_WORDS | EXTRA_STOP | set(words) | {w + "s" for w in words})
    return TfidfVectorizer(stop_words=stop, ngram_range=(1, 2), min_df=3, max_df=0.4,
                           max_features=4000, token_pattern=r"(?u)\b[a-z][a-z0-9]{2,}\b")


def b36(n: int) -> str:
    chars = "0123456789abcdefghijklmnopqrstuvwxyz"
    s = ""
    while True:
        n, r = divmod(n, 36)
        s = chars[r] + s
        if n == 0:
            return s


def token_index(df: pd.DataFrame, vec: TfidfVectorizer) -> tuple[list[str], list[str], object]:
    """Vocabulary plus, per post, the vocabulary terms it contains with their counts."""
    X = vec.fit_transform(df["clean"])
    vocab = list(vec.get_feature_names_out())
    analyse = vec.build_analyzer()
    index = {t: i for i, t in enumerate(vocab)}
    rows = []
    for text in df["clean"]:
        c: dict[int, int] = {}
        for tok in analyse(text):
            i = index.get(tok)
            if i is not None:
                c[i] = c.get(i, 0) + 1
        # "idx" or "idx.count", base 36, space separated
        rows.append(" ".join(b36(i) if n == 1 else f"{b36(i)}.{b36(n)}" for i, n in sorted(c.items())))
    return vocab, rows, X


def clusterings(X, vocab: list[str]) -> dict[str, list[dict]]:
    terms = np.array(vocab)
    out = {}
    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        topics = []
        for c in range(k):
            idx = np.where(labels == c)[0]
            if len(idx) == 0:
                continue
            centre = km.cluster_centers_[c]
            top = [t for t in terms[np.argsort(centre)[::-1]] if " " not in t][:6]
            dist = ((X[idx].toarray() - centre) ** 2).sum(axis=1)
            topics.append({"terms": top, "order": [int(i) for i in idx[np.argsort(dist)]]})
        out[str(k)] = sorted(topics, key=lambda t: -len(t["order"]))
    return out


# ---------------------------------------------------------------- AI text
class Gemini:
    def __init__(self, enabled: bool, prefix: str = "", where: str = "public Reddit discussion") -> None:
        self.cache = json.loads(AI_CACHE.read_text(encoding="utf-8")) if AI_CACHE.exists() else {}
        self.prefix = prefix      # "live|" keeps live entries apart so stale ones can be pruned
        self.where = where
        self.used: set[str] = set()
        self.client = None
        self.last = 0.0
        self.calls = 0
        if enabled:
            key = get_api_key()
            if key:
                from google import genai
                from google.genai import types
                self.types = types
                self.client = genai.Client(api_key=key)
            else:
                print("GEMINI_API_KEY is not set: using cached AI text only")

    def get(self, key: str, prompt: str, schema: dict):
        key = self.prefix + key
        self.used.add(key)
        if key in self.cache:
            return self.cache[key]
        if self.client is None:
            return self.fallback(key)
        cfg =self.types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=schema, temperature=0.2,
            thinking_config=self.types.ThinkingConfig(thinking_level="low"),
        )
        data = None
        for attempt in range(6):
            wait = MIN_SECONDS_BETWEEN_CALLS - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            try:
                resp = self.client.models.generate_content(model=MODEL, contents=prompt, config=cfg)
                data = json.loads(resp.text)
                break
            except (json.JSONDecodeError, TypeError):
                continue
            except Exception as e:  # AI text is optional: never let it stop the build
                msg = str(e).lower()
                if "per day" in msg or "perday" in msg:
                    print("  Gemini daily limit reached: cached AI text only for the rest of this run")
                    self.client = None
                    break
                if any(s in msg for s in ("429", "resource_exhausted", "quota", "rate", "503", "500", "unavailable")):
                    time.sleep(min(60, 5 * 2 ** attempt))
                    continue
                if attempt < 2:   # network blips (for example "server disconnected"): try once or twice more
                    time.sleep(10)
                    continue
                print(f"  Gemini error ({type(e).__name__}): skipping this AI text")
                break
        if data is None:
            old = self.fallback(key)
            if old is not None:
                return old
            print(f"  no AI text for {key.split('|')[1:3]}")
            return None
        self.calls += 1
        self.cache[key] = data
        self.save()
        return data

    def fallback(self, key: str):
        """When no fresh AI text can be made (daily limit reached), keep the newest earlier
        summary or answer set for the same topic instead of showing nothing. The key's last
        part fingerprints the post sample, which changes whenever new posts arrive.
        Topic names are not reused: they describe one particular clustering."""
        if key[len(self.prefix):].split("|")[0] not in ("summary", "qa"):
            return None
        stem = key.rsplit("|", 1)[0] + "|"
        older = [k for k in self.cache if k.startswith(stem)]
        if not older:
            return None
        self.used.add(older[-1])      # keep it through pruning until fresh text replaces it
        return self.cache[older[-1]]

    def save(self, prune: bool = False) -> None:
        if prune and self.prefix:
            self.cache = {k: v for k, v in self.cache.items() if not k.startswith(self.prefix) or k in self.used}
        AI_CACHE.parent.mkdir(parents=True, exist_ok=True)
        AI_CACHE.write_text(json.dumps(self.cache, indent=1, ensure_ascii=False), encoding="utf-8")


def fingerprint(ids) -> str:
    return hashlib.sha1(",".join(sorted(map(str, ids))).encode()).hexdigest()[:10]


def posts_block(d: pd.DataFrame, chars: int = 500) -> str:
    return "\n---\n".join(f"[{r.sentiment_label}] {str(r.text)[:chars]}" for r in d.itertuples())


STYLE = ("Write in plain UK English, neutral tone, no hype. Use only the posts given. "
         "Do not quote usernames or name individuals.")
SUMMARY_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "headline": {"type": "STRING"},
        "points": {"type": "ARRAY", "items": {"type": "STRING"}},
        "praise": {"type": "ARRAY", "items": {"type": "STRING"}},
        "complaints": {"type": "ARRAY", "items": {"type": "STRING"}},
    },
    "required": ["headline", "points", "praise", "complaints"],
}
QA_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "answer": {"type": "STRING"},
            "evidence": {"type": "ARRAY", "items": {"type": "STRING"}},
        },
        "required": ["answer", "evidence"],
    },
}
TOPIC_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {"label": {"type": "STRING"}, "summary": {"type": "STRING"}},
        "required": ["label", "summary"],
    },
}


def focus_summaries(ai: Gemini, df: pd.DataFrame, brand: str) -> dict:
    out = {}
    for key, (name, aspects) in FOCUS.items():
        d = df if aspects is None else df[df["aspect"].isin(aspects)]
        if len(d) < 15:
            continue
        sample = d.sample(n=min(150, len(d)), random_state=42)
        focus = "all topics" if aspects is None else name.lower()
        prompt = (
            f"You summarise {ai.where} about {brand} for a brand team. Focus: {focus}. "
            f"{STYLE} Each post starts with its sentiment label. Return: headline (one sentence, max 20 words); "
            "points (4 short observations, max 25 words each); praise (3 short phrases); "
            "complaints (3 short phrases).\n\nPosts:\n" + posts_block(sample)
        )
        res = ai.get(f"summary|{brand}|{key}|{AI_PROMPT_VERSION}|{fingerprint(sample['id'])}", prompt, SUMMARY_SCHEMA)
        if res:
            out[key] = {"name": name, "posts": int(len(sample)), **{k: res[k] for k in SUMMARY_SCHEMA["required"]}}
    return out


def answers(ai: Gemini, df: pd.DataFrame, brand: str) -> list[dict]:
    sample = df.sample(n=min(200, len(df)), random_state=7)
    qs = [q.format(brand=brand) for q in QUESTIONS]
    prompt = (
        f"You answer questions about {ai.where} on {brand} for a brand team. {STYLE} "
        "Answer each question in at most 80 words. If the posts do not answer a question, say so. "
        "For each answer give 2 or 3 short quotes (max 15 words each, copied from the posts) as evidence. "
        "Return one object per question, in the same order.\n\nQuestions:\n"
        + "\n".join(f"{i + 1}. {q}" for i, q in enumerate(qs))
        + "\n\nPosts (each starts with its sentiment label):\n" + posts_block(sample, 400)
    )
    res = ai.get(f"qa|{brand}|all|{AI_PROMPT_VERSION}|{fingerprint(sample['id'])}", prompt, QA_SCHEMA)
    if not res or len(res) != len(qs):
        return []
    return [{"q": q, "a": r["answer"], "evidence": r["evidence"][:3], "posts": int(len(sample))}
            for q, r in zip(qs, res)]


def topic_text(ai: Gemini, df: pd.DataFrame, brand: str, topics: dict[str, list[dict]]) -> None:
    for k, tlist in topics.items():
        blocks = []
        for i, t in enumerate(tlist):
            ex = "\n".join(f"- {str(df.iloc[j]['text'])[:300]}" for j in t["order"][:8])
            blocks.append(f"Topic {i + 1} (top words: {', '.join(t['terms'])}; {len(t['order'])} posts):\n{ex}")
        prompt = (
            f"These are topic clusters from {ai.where} about {brand}, found by k-means on word counts. "
            f"{STYLE} For each topic, in the same order, return a label (2 to 4 words, sentence case) and a "
            "summary (one sentence, max 30 words) of what the posts discuss.\n\n" + "\n\n".join(blocks)
        )
        ids = [df.iloc[j]["id"] for t in tlist for j in t["order"][:8]]
        res = ai.get(f"topics|{brand}|k{k}|{AI_PROMPT_VERSION}|{fingerprint(ids)}", prompt, TOPIC_SCHEMA)
        if res and len(res) == len(tlist):
            for t, r in zip(tlist, res):
                t["label"], t["summary"] = r["label"], r["summary"]


# ---------------------------------------------------------------- export
def method_block() -> dict | None:
    if not EVAL_PATH.exists():
        return None
    e = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    keep = ["model", "sample_size", "vader_vs_gemini_agreement_all", "best_vader_agreement_at_any_threshold",
            "target_agreement", "chosen_threshold", "vader_coverage", "gemini_share",
            "cost_usd_per_1000_posts_gemini_only"]
    return {k: e.get(k) for k in keep}


def export_brand(ai: Gemini, df: pd.DataFrame, brand: str) -> dict:
    vocab, tokens, X = token_index(df, vectoriser(brand))
    opinions = df[df["is_opinion"]]
    topics = clusterings(X, vocab)
    topic_text(ai, df, brand, topics)
    communities = sorted(df["community"].unique())
    platforms = sorted(df["platform"].unique())
    ci = {c: i for i, c in enumerate(communities)}
    pi = {p: i for i, p in enumerate(platforms)}
    ai_ = {a: i for i, a in enumerate(ASPECTS)}
    li = {lab: i for i, lab in enumerate(LABELS)}
    v2 = "emotion" in df.columns       # live posts carry the richer v2 labels
    if v2:
        ei, ni, si = ({v: i for i, v in enumerate(x)} for x in (EMOTIONS, INTENTS, STANCES))
        emo = df["emotion"].fillna("none").map(lambda v: ei.get(v, ei["none"]))
        itn = df["intent"].fillna("none").map(lambda v: ni.get(v, ni["none"]))
        stn = df["stance"].fillna("not_applicable").map(lambda v: si.get(v, si["not_applicable"]))
        sar = df["sarcasm"].astype(str).str.lower().eq("true").astype(int)
    posts = []
    for j, (r, tok) in enumerate(zip(df.itertuples(), tokens)):
        row = [r.created_date.strftime("%Y-%m-%d"), ci[r.community], pi[r.platform], li.get(r.sentiment_label, 1),
               li.get(r.vader_label, 1), round(float(r.vader_compound), 3), ai_.get(r.aspect, ai_["other"]),
               trim(r.text), tok, int(r.is_opinion)]
        if v2:
            row += [int(emo.iat[j]), int(itn.iat[j]), int(stn.iat[j]), int(sar.iat[j])]
        posts.append(row)
    return {
        "communities": communities,
        "platforms": platforms,
        "vocab": vocab,
        "posts": posts,
        "topics": topics,
        "summaries": focus_summaries(ai, opinions, brand),
        "qa": answers(ai, opinions, brand),
    }


def page_info(mode: str, brands: list[str]) -> dict:
    names = ", ".join(brands[:-1]) + " and " + brands[-1] if len(brands) > 1 else brands[0]
    if mode == "live":
        return {
            "mode": "live",
            "title": "Technical view: Public Sentiment Monitor",
            "lede": f"Every labelled post about {names} from Bluesky and YouTube, with filters, a post explorer, "
                    "topic clusters, period comparison and the AI versus VADER comparison. Every filter updates every view.",
            "source_note": "Public Bluesky posts and YouTube comments only: a random sample of up to 200 posts "
                           f"per brand per day, last {LIVE_DAYS} days.",
            "posts_noun": "sampled public posts",
            "links": [
                {"text": "Back to the main page", "href": "index.html", "primary": True},
                {"text": "About the method", "href": "method.html"},
                {"text": "Reddit archive, 2025 to 2026", "href": "archive.html"},
            ],
        }
    return {
        "mode": "archive",
        "title": "Reddit archive: Public Sentiment Monitor",
        "lede": f"Archived public Reddit discussion about {names}, February 2025 to February 2026. "
                "Reddit no longer allows this kind of collection, so this archive is not updated.",
        "source_note": "Public Reddit posts only.",
        "posts_noun": "archived public Reddit posts",
        "links": [{"text": "Back to the main page", "href": "index.html", "primary": True},
                  {"text": "About the method", "href": "method.html"}],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=list(MODES), default="live")
    ap.add_argument("--no-ai", action="store_true", help="Do not call Gemini; use cached AI text only")
    args = ap.parse_args()

    m = MODES[args.mode]
    live = args.mode == "live"
    ai = Gemini(enabled=not args.no_ai, prefix="live|" if live else "", where=m["where"])
    frames = {p.parent.name: load_brand(p, live) for p in sorted(m["dir"].glob("*/posts.csv"))}
    frames = {b: d for b, d in frames.items() if len(d)}
    order = [b["name"] for b in json.loads((ROOT / "config" / "brands.json").read_text(encoding="utf-8"))["brands"]]
    rank = {b: i for i, b in enumerate(order)}
    # live: the order of config/brands.json; archive: largest brand first
    frames = dict(sorted(frames.items(), key=lambda kv: (rank.get(kv[0], 99), -len(kv[1])) if live else -len(kv[1])))
    events, events_method = {}, None
    ev_path = ROOT / "data" / "live" / "events.json"
    if live and ev_path.exists():
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
        events, events_method = ev.get("brands", {}), ev.get("method")
    brands = {}
    for brand, df in frames.items():
        brands[brand] = export_brand(ai, df, brand)
        if brand in events:
            first = df["created_date"].min().strftime("%Y-%m-%d")
            e = events[brand]
            brands[brand]["events"] = {"series": [r for r in e["series"] if r["date"] >= first],
                                       "events": [x for x in e["events"] if x["date"] >= first]}
        b = brands[brand]
        print(f"{brand}: {len(df)} posts, {len(b['vocab'])} terms, {len(b['summaries'])} summaries, "
              f"{len(b['qa'])} answers")

    data = {
        "generated": date.today().isoformat(),
        "post_columns": ["date", "community", "platform", "label", "vader_label", "vader_compound",
                         "aspect", "text", "terms", "is_opinion", "emotion", "intent", "stance", "sarcasm"],
        "emotions": EMOTIONS, "intents": INTENTS, "stances": STANCES,
        "labels": LABELS,
        "aspects": ASPECTS,
        "text_chars": TEXT_CHARS,
        "ai_model": MODEL,
        "dates_estimated": bool(pd.concat(frames.values())["date_is_estimated"].any()),
        "method": method_block(),
        "page": page_info(args.mode, list(brands)),
        "events_method": events_method,
        "status": json.loads(STATUS.read_text(encoding="utf-8")) if live and STATUS.exists() else None,
        "brands": brands,
    }
    media = ROOT / "data" / "live" / "media.json"     # logos for the topic buttons (Wikimedia Commons)
    if live and media.exists():
        data["media"] = {k: {"logo": v.get("logo")} for k, v in json.loads(media.read_text(encoding="utf-8")).items()
                         if k in brands and v.get("logo")}
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = m["page"]
    template = TECH_TEMPLATE if live and TECH_TEMPLATE.exists() else TEMPLATE
    html = template.read_text(encoding="utf-8")
    if not DATA_RE.search(html):
        raise SystemExit(f'{template.relative_to(ROOT)} has no <script type="application/json" id="data"> block')
    html = DATA_RE.sub(lambda mm: mm.group(1) + payload + mm.group(3), html, count=1)
    page.write_text(html, encoding="utf-8", newline="\n")
    ai.save(prune=True)
    print(f"Gemini calls this run: {ai.calls}")
    print(f"Embedded data in {page.relative_to(ROOT)}: {len(payload.encode()) / 1024:.0f} KB "
          f"(page {page.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
