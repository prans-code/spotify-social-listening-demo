"""Write docs/method.html: how the data is collected and labelled, with figures.

Reads data/live/<Brand>/posts.csv, data/live/status.json and
data/sentiment/evaluation.json (the Reddit archive evaluation). No API calls.

    python -I src/build_method_page.py
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LIVE_DIR = ROOT / "data" / "live"
EVAL = ROOT / "data" / "sentiment" / "evaluation.json"
STATUS = LIVE_DIR / "status.json"
OUT = ROOT / "docs" / "method.html"
LABELS = ["positive", "neutral", "negative"]


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def kappa(a: pd.Series, b: pd.Series) -> float:
    po = (a == b).mean()
    pe = sum((a == l).mean() * (b == l).mean() for l in LABELS)
    return (po - pe) / (1 - pe) if pe < 1 else 0.0


def live_stats() -> tuple[list[dict], dict]:
    rows, allp = [], []
    for path in sorted(LIVE_DIR.glob("*/posts.csv")):
        d = pd.read_csv(path, dtype={"id": str})
        d = d[d["sentiment_label"] != "pending"]
        d["op"] = d["is_opinion"].astype(str).str.lower().eq("true")
        o = d[d["op"]]
        allp.append(o)
        rows.append({
            "brand": path.parent.name, "labelled": len(d), "opinions": len(o),
            "noise_share": 1 - len(o) / len(d) if len(d) else 0,
            "agree": (o["sentiment_label"] == o["vader_label"]).mean() if len(o) else float("nan"),
            "ai_pos": (o["sentiment_label"] == "positive").mean() if len(o) else float("nan"),
            "vader_pos": (o["vader_label"] == "positive").mean() if len(o) else float("nan"),
        })
    o = pd.concat(allp) if allp else pd.DataFrame(columns=["sentiment_label", "vader_label"])
    total = {"n": len(o), "agree": (o["sentiment_label"] == o["vader_label"]).mean() if len(o) else float("nan"),
             "kappa": kappa(o["sentiment_label"], o["vader_label"]) if len(o) else float("nan")}
    return rows, total


def main() -> None:
    e = json.loads(EVAL.read_text(encoding="utf-8")) if EVAL.exists() else None
    status = json.loads(STATUS.read_text(encoding="utf-8")) if STATUS.exists() else {}
    rows, tot = live_stats()
    u = status.get("updated_utc", "")[:10]
    updated = (lambda t: f"{t.day} {t:%B %Y}")(pd.Timestamp(u)) if u else "today"
    trs = "".join(
        f"<tr><th scope='row'>{html.escape(r['brand'])}</th><td>{r['labelled']:,}</td><td>{pct(r['noise_share'])}</td>"
        f"<td>{pct(r['agree'])}</td><td>{pct(r['ai_pos'])}</td><td>{pct(r['vader_pos'])}</td></tr>" for r in rows)
    arch = ""
    if e:
        arch = f"""
<h2>6. The earlier test on Reddit posts</h2>
<p>Before the live version, the same comparison was run on {e['sample_size']} archived Reddit posts, sampled so that
every level of VADER confidence was represented. The plan was a hybrid: keep VADER's label where VADER is confident and
send only the rest to the AI. VADER agreed with the AI on {pct(e['vader_vs_gemini_agreement_all'])} of posts, and at best
{pct(e['best_vader_agreement_at_any_threshold'])} even among its most confident posts, far below the 85% target. VADER called
{pct(e['vader_label_share'].get('positive', 0))} of posts positive; the AI called {pct(e['gemini_label_share'].get('positive', 0))}
positive. So the hybrid was dropped and every post is labelled by the AI. Measured at paid prices, labelling cost about
US${e['cost_usd_per_1000_posts_gemini_only']:.2f} per 1,000 posts; the live version uses the free tier.</p>"""

    page = f"""<!doctype html>
<html lang="en-GB">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>About the method: Public Sentiment Monitor</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap" rel="stylesheet">
<style>
:root {{ --bg:#f6f6f4; --surface:#fcfcfb; --border:#e2e1dc; --text:#0b0b0b; --text-2:#52514e; --accent:#2a78d6; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#111110; --surface:#1a1a19; --border:#2f2f2c; --text:#f0efec; --text-2:#c3c2b7; --accent:#3987e5; }} }}
body {{ margin:0; background:var(--bg); color:var(--text); font:16px/1.6 Inter, system-ui, sans-serif; }}
.wrap {{ max-width:820px; margin:0 auto; padding:32px 20px 64px; }}
h1 {{ font-size:1.9rem; margin:0 0 6px; }} h2 {{ font-size:1.25rem; margin:36px 0 8px; }}
p, li {{ color:var(--text-2); }} a {{ color:var(--accent); }}
.card {{ background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:18px 20px; margin:16px 0; }}
.big {{ display:flex; gap:28px; flex-wrap:wrap; }} .big div {{ min-width:150px; }}
.big b {{ display:block; font-size:2rem; color:var(--text); }}
table {{ border-collapse:collapse; width:100%; font-size:.92rem; }}
th, td {{ border-bottom:1px solid var(--border); padding:8px 6px; text-align:right; }}
th:first-child, td:first-child {{ text-align:left; }}
nav a {{ margin-right:14px; }}
</style>
</head>
<body><div class="wrap">
<nav><a href="index.html">Main page</a><a href="technical.html">Technical view</a><a href="archive.html">Reddit archive</a></nav>
<h1>About the method</h1>
<p>How posts are collected, which ones are kept, and how each one gets a sentiment label. Figures below were
computed from the live data on {html.escape(updated)}.</p>

<h2>1. Collecting posts</h2>
<ul>
<li><b>Bluesky:</b> public posts found by Bluesky's own search, in English, using the search terms set for each brand.</li>
<li><b>YouTube:</b> public comments on recent videos found with Google's official YouTube Data API.</li>
<li>Collection runs once a day on GitHub's free automation. No usernames, handles or author IDs are stored, and
handles that appear inside post text are masked.</li>
<li><b>Why not Reddit any more:</b> Reddit blocked the logged-out access this project used in 2026, and its
official route now needs Reddit's approval. The Reddit data collected earlier is kept as a separate
<a href="archive.html">archive</a>.</li>
</ul>

<h2>2. Sampling</h2>
<p>Every collected post is counted, but at most 200 posts per brand per day are picked at random to be labelled and
shown. A sample of 200 is enough to estimate a day's sentiment shares within about 7 percentage points, and it keeps
the project inside free usage limits. The sample is chosen by a fixed hash of each post's ID, so it does not change
when a day is collected again.</p>

<p>Net mood figures come with a <b>margin of error</b>: if the same day were sampled again and again, the result would
fall inside it about 95 times in 100. It covers the luck of the sample only. It does not cover mistakes by the AI, or
the fact that Bluesky and YouTube users are not typical customers.</p>

<h2>3. Labelling with AI</h2>
<p>Google's Gemini (gemini-3.5-flash-lite, free tier) reads each sampled post and returns three things: whether the
post is an <b>opinion</b> at all, its <b>sentiment</b> (positive, neutral or negative) and its main <b>subject</b>
(price, ads, features, reliability and so on). Posts that are not opinions, such as adverts, automatic
"now playing" song shares, bots and unrelated uses of a brand name, are hidden on the dashboard unless you choose to
include them. If the free daily limit runs out, the remaining posts wait and are labelled the next day.</p>

<h2>4. Finding events</h2>
<p>The <b>Events</b> tab looks for days when talk about a topic changed sharply, and asks why. Only Bluesky is used
here, because it is the one source collected the same way every day (YouTube comments keep arriving for weeks after
a video is posted). Each day is compared with the 14 days before it:</p>
<ul>
<li><b>Volume spike:</b> far more posts than usual. The day's count must be at least 1.5 times the usual level and
stand out by a robust z-score of 3 or more (computed on log counts, using the median and median absolute deviation,
so one earlier spike does not hide the next).</li>
<li><b>Negativity or positivity jump:</b> a larger share of negative (or positive) opinions than usual. A
two-proportion z-test of 3 or more, a rise of at least 10 percentage points and at least 30 opinion posts that day.</li>
</ul>
<p>On the main page, unusual days in a row are shown as one moment, led by the strongest day.</p>
<p>For each event, news headlines from the day before to the day after are fetched from
<a href="https://www.gdeltproject.org/">GDELT</a>, a free worldwide news index, with
<a href="https://open-platform.theguardian.com/">the Guardian's Open Platform</a> as a backup. Gemini then reads
that day's opinion posts and the headlines, writes a short explanation, names the likely trigger and says which
headlines, if any, are about the same thing. These are likely causes, not proof: the AI can be wrong, and a
matching headline shows timing, not cause.</p>

<h2>5. AI versus VADER</h2>
<p>VADER is a fast, rule-based sentiment scorer that counts positive and negative words. It is free and needs no AI,
but it misreads much of social media: it counts words such as "love" or "best" even in a complaint or a question.
The dashboard's <b>Sentiment labels from</b> switch redraws every chart with VADER's labels so you can see the
difference yourself.</p>
<div class="card big">
<div><b>{pct(tot['agree'])}</b>of live opinion posts get the same label from both methods</div>
<div><b>{tot['kappa']:.2f}</b>Cohen's kappa: agreement beyond chance (1 = perfect, 0 = chance)</div>
<div><b>{tot['n']:,}</b>live opinion posts compared</div>
</div>
<div class="card"><table>
<thead><tr><th>Brand</th><th>Labelled posts</th><th>Not opinions</th><th>Same label</th><th>Positive: AI</th><th>Positive: VADER</th></tr></thead>
<tbody>{trs}</tbody></table></div>
{arch}

<h2>Limits</h2>
<ul>
<li>Both methods are models. Neither has been checked against a large set of human-labelled posts, so these figures
show how much the methods disagree, not which one is right. A spot check of 20 archived posts judged the AI label
reasonable for 18 and VADER's for 10.</li>
<li>Bluesky and YouTube users are not a representative sample of any brand's customers.</li>
<li>Search terms decide what is collected. A brand name with other meanings can pull in unrelated posts; the AI's
opinion flag removes most of them.</li>
<li>AI summaries and answers on the dashboard are written from samples of posts and can miss or overstate themes.</li>
</ul>
</div></body></html>
"""
    OUT.write_text(page, encoding="utf-8", newline="\n")
    print(f"Wrote {OUT.relative_to(ROOT)}: {tot['n']:,} opinion posts, agreement {pct(tot['agree'])}, kappa {tot['kappa']:.2f}")


if __name__ == "__main__":
    main()
