"""Build docs/index.html: the Public Sentiment Monitor main page.

Reads the labelled live data and writes small daily totals into
src/monitor_template.html, so the page stays light enough for phones.
Detailed, post-level views live on docs/technical.html (export_dashboard.py).

    python -I src/build_monitor.py            # with the AI weekly brief
    python -I src/build_monitor.py --no-ai    # cached brief only

Per topic the page gets:
- daily totals: posts collected, opinions, sentiment, emotion, stance, intent,
  praise and complaints per subject (from each post's per-subject labels);
- a pool of short, clean example quotes per day;
- events from data/live/events.json (with news headlines and preview images);
- a picture and logo from Wikidata / Wikimedia Commons (free licences only,
  credited), cached in data/live/media.json;
- an AI weekly brief with emerging themes (one Gemini request per topic per
  week), cached in data/live/brief_cache.json.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sentiment_hybrid import ASPECTS, MODEL, get_api_key  # noqa: E402
from live_update import EMOTIONS, INTENTS, STANCES  # noqa: E402

CONFIG = ROOT / "config" / "brands.json"
LIVE_DIR = ROOT / "data" / "live"
COUNTS = LIVE_DIR / "counts.csv"
EVENTS = LIVE_DIR / "events.json"
STATUS = LIVE_DIR / "status.json"
MEDIA = LIVE_DIR / "media.json"
BRIEF_CACHE = LIVE_DIR / "brief_cache.json"
TEMPLATE = ROOT / "src" / "monitor_template.html"
OUT = ROOT / "docs" / "index.html"
LIVE_BRANDS = ROOT / "docs" / "api" / "_brands.json"   # topics the live-posts function may search
DATA_RE = re.compile(r'(<script type="application/json" id="data">)(.*?)(</script>)', re.S)
REPO_URL = "https://github.com/prans-code/spotify-social-listening-demo"
USER_AGENT = "public-sentiment-monitor/1.0 (student research project)"
SHOW_DAYS = 30
QUOTES_PER_DAY = 6
LABELS = ["positive", "neutral", "negative"]
ASPECT_NAMES = {
    "pricing": "Price", "ads": "Ads", "product_quality": "Quality", "features_ux": "Features and app",
    "content_catalogue": "Content and catalogue", "reliability_bugs": "Bugs and outages",
    "customer_service": "Customer service", "community_culture": "Community and culture",
    "policy_regulation": "Policy and regulation", "ethics_safety": "Ethics and safety",
    "people_leadership": "People and leadership", "news_events": "News and events", "other": "Other",
}
PROFANITY = re.compile(r"\b(fuck\w*|shit\w*|cunt\w*|bitch\w*|dick\w*|cock\w*|pussy|whore\w*|slut\w*|"
                       r"nigg\w*|fag\w*|retard\w*|rape\w*|porn\w*|nsfw)\b", re.I)
LINKISH = re.compile(r"www\.|\b[\w-]+\.(com|org|net|co|uk|io|be|ly|tv|app|me)\b", re.I)   # bare links without "http"
MASKED = re.compile(r"\w[*#@$]+\w")                                                       # masked swear words, e.g. b*tch


# ---------------------------------------------------------------- data
def truthy(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().eq("true")


def load_posts(name: str) -> pd.DataFrame:
    p = pd.read_csv(LIVE_DIR / name / "posts.csv", dtype={"id": str})
    p = p[p["sentiment_label"] != "pending"].copy()
    p["op"] = truthy(p["is_opinion"])
    for c, default in (("emotion", "none"), ("stance", "not_applicable"), ("intent", "none"),
                       ("competitor", ""), ("aspects_detail", "")):
        p[c] = p[c].fillna(default) if c in p else default
    p["sarcasm"] = truthy(p["sarcasm"]) if "sarcasm" in p else False
    return p


def day_rows(p: pd.DataFrame, vol: pd.Series) -> list[dict]:
    """One compact record per day. Lists follow the orders given in the page data."""
    o = p[p["op"]]
    rows = []
    for day in sorted(set(vol.index) | set(p["created_date"])):
        d = o[o["created_date"] == day]
        asp = {a: [0, 0, 0] for a in ASPECTS}
        for cell in d["aspects_detail"].astype(str):
            for part in filter(None, cell.split(";")):
                a, _, s = part.partition(":")
                if a in asp and s in LABELS:
                    asp[a][LABELS.index(s)] += 1
        comp = Counter(c.strip().title() for c in d["competitor"].astype(str) if c.strip() and c.strip().lower() != "nan")
        rows.append({
            "d": day,
            "v": int(vol.get(day, 0)),                                   # posts collected (all sources)
            "s": int((p["created_date"] == day).sum()),                  # posts sampled and labelled
            "o": len(d),                                                 # opinions
            "sent": [int((d["sentiment_label"] == l).sum()) for l in LABELS],
            "emo": [int((d["emotion"] == e).sum()) for e in EMOTIONS],
            "st": [int((d["stance"] == s).sum()) for s in STANCES],
            "in": [int((d["intent"] == i).sum()) for i in INTENTS],
            "sar": int(d["sarcasm"].sum()),
            "asp": {a: v for a, v in asp.items() if sum(v)},
            "comp": dict(comp.most_common(5)),
        })
    return rows


def clean_quote(t: str) -> str | None:
    t = re.sub(r"\s+", " ", str(t)).strip()
    if not 40 <= len(t) <= 240 or "http" in t or "[user]" in t or "[email]" in t or PROFANITY.search(t) \
            or LINKISH.search(t) or MASKED.search(t):
        return None
    if sum(ch.isalpha() for ch in t) < 0.6 * len(t):        # mostly emoji, numbers or symbols
        return None
    return t


def quotes(p: pd.DataFrame) -> list[list]:
    """Per day up to QUOTES_PER_DAY clean opinion posts: [date, sentiment index, emotion, text]."""
    o = p[p["op"] & ~p["sarcasm"]].copy()
    o["q"] = o["text"].map(clean_quote)
    o = o[o["q"].notna()]
    o["r"] = o["id"].map(lambda i: hashlib.sha256(i.encode()).hexdigest())
    o["strong"] = (o["emotion"] != "none").astype(int)
    out = []
    for day, g in o.sort_values(["strong", "r"], ascending=[False, True]).groupby("created_date"):
        picks = pd.concat([g[g["sentiment_label"] == "negative"].head(2), g[g["sentiment_label"] == "positive"].head(2),
                           g[g["sentiment_label"] == "neutral"].head(1)])
        picks = pd.concat([picks, g.drop(picks.index).head(QUOTES_PER_DAY - len(picks))])
        out += [[day, LABELS.index(r.sentiment_label), r.emotion, r.q] for r in picks.itertuples()]
    return out


# ---------------------------------------------------------------- pictures
def strip_tags(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def commons_file(filename: str, session: requests.Session) -> dict | None:
    r = session.get("https://commons.wikimedia.org/w/api.php", timeout=30, params={
        "action": "query", "format": "json", "titles": "File:" + filename, "prop": "imageinfo",
        "iiprop": "url|extmetadata", "iiurlwidth": 640})
    pages = r.json().get("query", {}).get("pages", {})
    for pg in pages.values():
        ii = (pg.get("imageinfo") or [None])[0]
        if not ii:
            return None
        meta = ii.get("extmetadata", {})
        return {"src": ii.get("thumburl") or ii.get("url"), "page": ii.get("descriptionurl"),
                "licence": strip_tags(meta.get("LicenseShortName", {}).get("value", "")),
                "author": strip_tags(meta.get("Artist", {}).get("value", ""))[:80]}
    return None


def find_media(name: str, session: requests.Session) -> dict:
    """Logo (Wikidata P154) and picture (P18), both hosted on Commons, so freely licensed."""
    r = session.get("https://www.wikidata.org/w/api.php", timeout=30, params={
        "action": "wbsearchentities", "search": name, "language": "en", "format": "json", "limit": 1, "type": "item"})
    hits = r.json().get("search", [])
    if not hits:
        return {}
    qid = hits[0]["id"]
    e = session.get("https://www.wikidata.org/w/api.php", timeout=30, params={
        "action": "wbgetentities", "ids": qid, "props": "claims|descriptions|sitelinks", "languages": "en",
        "format": "json"}).json()["entities"][qid]
    out = {"wikidata": qid, "description": e.get("descriptions", {}).get("en", {}).get("value", "")}
    wiki = e.get("sitelinks", {}).get("enwiki", {}).get("title")
    if wiki:
        out["wikipedia"] = "https://en.wikipedia.org/wiki/" + wiki.replace(" ", "_")
    for prop, key in (("P154", "logo"), ("P18", "image")):
        claims = e.get("claims", {}).get(prop, [])
        if claims:
            fn = claims[0].get("mainsnak", {}).get("datavalue", {}).get("value")
            if fn:
                f = commons_file(fn, session)
                if f and f.get("src"):
                    out[key] = f
        time.sleep(0.5)
    return out


def media_for(names: list[str]) -> dict:
    cache = json.loads(MEDIA.read_text(encoding="utf-8")) if MEDIA.exists() else {}
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    for n in names:
        if n not in cache:
            try:
                cache[n] = find_media(n, s)
            except (requests.RequestException, KeyError, ValueError) as e:
                print(f"  {n}: no picture ({type(e).__name__})")
                continue
    MEDIA.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
    return cache


# ---------------------------------------------------------------- AI brief
BRIEF_PROMPT = """You write a short weekly brief for a public-sentiment dashboard about {topic}.
Below: counts of what opinion posts were about this week and in the three weeks before,
then a sample of this week's opinion posts (usernames masked).

Write:
- headline: the single most important point about how people feel this week, at most 14 words.
- bullets: three short bullet points, plain English, each under 25 words, grounded in the posts.
- emerging: up to three themes that are new or growing this week compared with before
  (empty list if none), each with a short name (at most 5 words) and one sentence.
Do not name individual users. Do not invent numbers.

Subjects this week (subject: positive/neutral/negative): {this_week}
Subjects in the three weeks before: {before}

Posts:
{posts}"""
BRIEF_SCHEMA = {"type": "OBJECT", "properties": {
    "headline": {"type": "STRING"},
    "bullets": {"type": "ARRAY", "items": {"type": "STRING"}},
    "emerging": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
        "name": {"type": "STRING"}, "why": {"type": "STRING"}}, "required": ["name", "why"]}}},
    "required": ["headline", "bullets", "emerging"]}


def aspect_counts(p: pd.DataFrame) -> str:
    c: dict[str, list[int]] = {}
    for cell in p["aspects_detail"].astype(str):
        for part in filter(None, cell.split(";")):
            a, _, s = part.partition(":")
            if a in ASPECTS and s in LABELS:
                c.setdefault(a, [0, 0, 0])[LABELS.index(s)] += 1
    return "; ".join(f"{a}: {v[0]}/{v[1]}/{v[2]}" for a, v in sorted(c.items(), key=lambda kv: -sum(kv[1]))) or "none"


def briefs(frames: dict[str, pd.DataFrame], use_ai: bool) -> dict:
    cache = json.loads(BRIEF_CACHE.read_text(encoding="utf-8")) if BRIEF_CACHE.exists() else {}
    client = None
    out = {}
    for name, p in frames.items():
        o = p[p["op"]]
        if o.empty:
            continue
        last = pd.Timestamp(o["created_date"].max())
        week_start = (last - timedelta(days=last.weekday())).strftime("%Y-%m-%d")   # Monday of the latest week
        key = f"{name}|{week_start}"
        if key not in cache and use_ai:
            cut = (last - timedelta(days=6)).strftime("%Y-%m-%d")
            before_cut = (last - timedelta(days=27)).strftime("%Y-%m-%d")
            wk, bf = o[o["created_date"] >= cut], o[(o["created_date"] < cut) & (o["created_date"] >= before_cut)]
            if len(wk) < 20:
                continue
            worded = wk[wk["text"].notna()]           # the text of YouTube comments is not saved
            sample = worded.assign(r=worded["id"].map(lambda i: hashlib.sha256(i.encode()).hexdigest())).sort_values("r").head(80)
            prompt = BRIEF_PROMPT.format(topic=name, this_week=aspect_counts(wk), before=aspect_counts(bf),
                                         posts="\n".join(f"- [{r.sentiment_label}] {str(r.text)[:280]}" for r in sample.itertuples()))
            try:
                if client is None:
                    from google import genai
                    from google.genai import types
                    client, T = genai.Client(api_key=get_api_key()), types
                cfg = T.GenerateContentConfig(response_mime_type="application/json", response_schema=BRIEF_SCHEMA,
                                              temperature=0.2, thinking_config=T.ThinkingConfig(thinking_level="minimal"))
                r = client.models.generate_content(model=MODEL, contents=prompt, config=cfg)
                res = json.loads(r.text)
                res["bullets"], res["emerging"] = res["bullets"][:3], res["emerging"][:3]
                cache[key] = {**res, "week_start": week_start, "until": last.strftime("%Y-%m-%d")}
                time.sleep(4.5)
            except Exception as e:   # the brief is optional; the page works without it
                print(f"  {name}: no brief this run ({type(e).__name__})")
        mine = sorted((k for k in cache if k.startswith(name + "|")), reverse=True)
        if mine:
            out[name] = cache[mine[0]]
    BRIEF_CACHE.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-ai", action="store_true", help="Use the cached weekly brief only")
    ap.add_argument("--no-media", action="store_true", help="Do not look up pictures")
    args = ap.parse_args()

    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))["brands"]
    names = [b["name"] for b in cfg if (LIVE_DIR / b["name"] / "posts.csv").exists()]
    counts = pd.read_csv(COUNTS)
    events = json.loads(EVENTS.read_text(encoding="utf-8"))["brands"] if EVENTS.exists() else {}
    frames = {n: load_posts(n) for n in names}
    last = max(f["created_date"].max() for f in frames.values() if len(f))
    first = (pd.Timestamp(last) - timedelta(days=SHOW_DAYS - 1)).strftime("%Y-%m-%d")
    if args.no_media:   # cached pictures only
        media = json.loads(MEDIA.read_text(encoding="utf-8")) if MEDIA.exists() else {}
    else:
        media = media_for(names)

    topics = []
    for b in cfg:
        n = b["name"]
        if n not in frames:
            continue
        p = frames[n][frames[n]["created_date"] >= first]
        vol = counts[(counts["brand"] == n) & (counts["created_date"] >= first)].groupby("created_date")["posts"].sum()
        ev = [e for e in events.get(n, {}).get("events", []) if e["date"] >= first]
        topics.append({
            "name": n, "kind": b.get("kind", "brand"),
            "days": day_rows(p, vol),
            "quotes": quotes(p),
            "events": ev,
            "media": media.get(n, {}),
        })
        print(f"{n}: {len(topics[-1]['days'])} days, {int(p['op'].sum()):,} opinions, "
              f"{len(topics[-1]['quotes'])} quotes, {len(ev)} events")

    data = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "labels": LABELS, "emotions": EMOTIONS, "stances": STANCES, "intents": INTENTS,
        "aspects": ASPECT_NAMES,
        "status": json.loads(STATUS.read_text(encoding="utf-8")) if STATUS.exists() else None,
        "briefs": briefs({n: frames[n][frames[n]["created_date"] >= first] for n in frames}, not args.no_ai),
        "links": {"suggest": f"{REPO_URL}/issues/new?template=add-company.yml", "technical": "technical.html",
                  "method": "method.html", "archive": "archive.html", "repo": REPO_URL},
        "topics": topics,
    }
    LIVE_BRANDS.parent.mkdir(parents=True, exist_ok=True)
    LIVE_BRANDS.write_text(json.dumps({b["name"]: {"q": b.get("bluesky_queries", []), "x": b.get("exclude_terms", [])}
                                       for b in cfg}, indent=2) + "\n", encoding="utf-8", newline="\n")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = TEMPLATE.read_text(encoding="utf-8")
    if not DATA_RE.search(page):
        raise SystemExit("monitor_template.html has no data block")
    OUT.write_text(DATA_RE.sub(lambda m: m.group(1) + payload + m.group(3), page, count=1), encoding="utf-8", newline="\n")
    print(f"Wrote {OUT.relative_to(ROOT)}: {len(payload.encode()) / 1024:.0f} KB of data")


if __name__ == "__main__":
    main()
