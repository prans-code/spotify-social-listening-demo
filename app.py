from __future__ import annotations

from pathlib import Path
import re
import os
import time

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

from google import genai


# ---------------------------
# Streamlit config (MUST be first Streamlit call)
# ---------------------------
st.set_page_config(page_title="Archived: Social Listening Dashboard", layout="wide")

# Hide Streamlit pages nav (if any)
st.markdown(
    "<style>[data-testid='stSidebarNav'] {display:none;}</style>",
    unsafe_allow_html=True
)

# ---------------------------
# Paths / constants
# ---------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
BRANDS_DIR = DATA_DIR / "live"            # Bluesky and YouTube, refreshed daily by GitHub Actions
GEMINI_MODEL = "gemini-3.5-flash-lite"


# ---------------------------
# Gemini helpers (env + secrets)
# ---------------------------
def get_gemini_key() -> str | None:
    # Environment variable first, then Streamlit secrets (.streamlit/secrets.toml or the cloud settings).
    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("GEMINI_API_KEY")
    except Exception:  # no secrets file configured
        return None


def gemini_client() -> genai.Client | None:
    key = get_gemini_key()
    if not key:
        return None
    return genai.Client(api_key=key)


def safe_sample_posts(df: pd.DataFrame, max_posts: int = 120) -> list[str]:
    texts = df["text"].astype(str).tolist()
    if len(texts) <= max_posts:
        return texts
    # deterministic for repeatable demos
    return list(pd.Series(texts).sample(n=max_posts, random_state=42))


def _gemini_call_with_retry(fn, retries: int = 2):
    """
    Retry only on rate-limit/quota errors.
    """
    last_err = None
    for i in range(retries + 1):
        try:
            return fn()
        except Exception as e:
            last_err = e
            msg = str(e).lower()
            if "resource_exhausted" in msg or "429" in msg or "quota" in msg or "rate" in msg:
                time.sleep(2 * (i + 1))  # simple backoff: 2s, 4s, 6s
                continue
            raise  # non-quota error: surface it
    raise last_err


@st.cache_data(show_spinner=False)
def gemini_summary_cached(brand_name: str, focus: str, posts: tuple[str, ...]) -> str:
    c = gemini_client()
    if c is None:
        return "AI is not configured (missing `GEMINI_API_KEY`)."

    joined = "\n---\n".join(posts)
    prompt = f"""
You are a product insights analyst.
Brand: {brand_name}
Focus: {focus}

Using ONLY the posts below, produce:
1) 5-bullet executive summary
2) Top 5 complaint themes (short phrases)
3) 3 recommended product actions
4) 3 short quotes (<= 15 words) as evidence

Posts:
{joined}
""".strip()

    def _do():
        return c.models.generate_content(model=GEMINI_MODEL, contents=prompt)

    try:
        resp = _gemini_call_with_retry(_do, retries=2)
        return getattr(resp, "text", str(resp))
    except Exception as e:
        return (
            "**The Gemini request failed (often a quota or rate limit).**\n\n"
            "Try again later.\n\n"
            f"Details: `{type(e).__name__}`"
        )


@st.cache_data(show_spinner=False)
def gemini_qa_cached(brand_name: str, question: str, posts: tuple[str, ...]) -> str:
    c = gemini_client()
    if c is None:
        return "AI is not configured (missing `GEMINI_API_KEY`)."

    joined = "\n---\n".join(posts)
    prompt = f"""
You are answering questions about user feedback for a product team.
Brand: {brand_name}

Answer using ONLY the posts below.
Cite 2–3 short quotes (<= 15 words) as evidence.

Question: {question}

Posts:
{joined}
""".strip()

    def _do():
        return c.models.generate_content(model=GEMINI_MODEL, contents=prompt)

    try:
        resp = _gemini_call_with_retry(_do, retries=2)
        return getattr(resp, "text", str(resp))
    except Exception as e:
        return (
            "**The Gemini request failed (often a quota or rate limit).**\n\n"
            "Try again later.\n\n"
            f"Details: `{type(e).__name__}`"
        )


# ---------------------------
# Data utilities
# ---------------------------
@st.cache_data(show_spinner=False)
def list_brands() -> list[str]:
    if not BRANDS_DIR.exists():
        return []
    out: list[str] = []
    for p in BRANDS_DIR.glob("*"):
        if p.is_dir() and (p / "posts.csv").exists():
            out.append(p.name)
    return sorted(out)


@st.cache_data(show_spinner=False)
def read_csv_any(path: Path) -> pd.DataFrame:
    # cache by mtime so edits refresh properly
    mtime = path.stat().st_mtime
    return _read_csv_cached(str(path), mtime)


@st.cache_data(show_spinner=False)
def _read_csv_cached(path_str: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path_str)


def parse_datetime_series(s: pd.Series) -> pd.Series:
    # Handles unix seconds, unix ms, or ISO strings
    if pd.api.types.is_numeric_dtype(s):
        vals = s.dropna().astype(float)
        if len(vals) == 0:
            return pd.to_datetime(s, errors="coerce")
        med = float(np.median(vals))
        if med > 1e12:  # likely ms
            return pd.to_datetime(s, unit="ms", errors="coerce")
        if med > 1e9:   # likely seconds
            return pd.to_datetime(s, unit="s", errors="coerce")
    return pd.to_datetime(s, errors="coerce")


def normalize_posts_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Minimal requirements
    if "created_utc" not in df.columns:
        for alt in ["created_date", "created", "date", "timestamp", "time", "created_at", "datetime"]:
            if alt in df.columns:
                df = df.rename(columns={alt: "created_utc"})
                break
    if "text" not in df.columns:
        for alt in ["post", "content", "body", "comment", "selftext", "message", "title"]:
            if alt in df.columns:
                df = df.rename(columns={alt: "text"})
                break

    missing = [c for c in ["created_utc", "text"] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Need at least created_utc + text")

    # If duplicate columns exist, keep first occurrence
    df = df.loc[:, ~df.columns.duplicated()].copy()

    df["created_utc"] = parse_datetime_series(df["created_utc"])
    df = df.dropna(subset=["created_utc"])
    df["text"] = df["text"].astype(str)

    if "clean_text" not in df.columns:
        df["clean_text"] = (
            df["text"]
            .str.lower()
            .str.replace(r"http\S+", " ", regex=True)
            .str.replace(r"[^a-z0-9\s]", " ", regex=True)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

    if "platform" not in df.columns:
        df["platform"] = "unknown"
    if "subreddit" not in df.columns and "community" in df.columns:
        df = df.rename(columns={"community": "subreddit"})
    if "subreddit" not in df.columns:
        df["subreddit"] = "unknown"

    df["platform"] = df["platform"].astype(str).str.strip().str.lower()
    df["subreddit"] = (
        df["subreddit"].astype(str)
        .fillna("unknown")
        .str.strip()
        .str.replace(r"^r/", "", regex=True)
        .str.lower()
    )

    if "sentiment_label" not in df.columns:
        df["sentiment_label"] = "unlabeled"
    df["sentiment_label"] = df["sentiment_label"].astype(str).str.lower()

    if "sentiment_score" not in df.columns:
        df["sentiment_score"] = np.nan
    if "sentiment_confidence" not in df.columns:
        df["sentiment_confidence"] = np.nan

    return df


def compute_kpis(df: pd.DataFrame) -> dict[str, float]:
    total = float(len(df))
    if total == 0:
        return {"mentions": 0, "pos_pct": 0, "neg_pct": 0, "net_sent": 0}

    pos = float((df["sentiment_label"] == "positive").sum())
    neg = float((df["sentiment_label"] == "negative").sum())

    return {
        "mentions": total,
        "pos_pct": 100 * pos / total,
        "neg_pct": 100 * neg / total,
        "net_sent": (pos - neg) / total,
    }


def time_series(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    return (
        df.groupby([pd.Grouper(key="created_utc", freq=freq), "sentiment_label"])
        .size()
        .reset_index(name="count")
        .rename(columns={"created_utc": "date"})
    )


@st.cache_data(show_spinner=False)
def top_keywords_cached(texts: tuple[str, ...], n: int = 15) -> pd.DataFrame:
    if len(texts) == 0:
        return pd.DataFrame(columns=["term", "score"])

    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)
    X = vec.fit_transform(list(texts))
    scores = np.asarray(X.mean(axis=0)).ravel()
    terms = np.array(vec.get_feature_names_out())
    top_idx = np.argsort(scores)[::-1][:n]
    return pd.DataFrame({"term": terms[top_idx], "score": scores[top_idx]})


@st.cache_data(show_spinner=False)
def topic_clusters_cached(texts: tuple[str, ...], k: int) -> pd.DataFrame:
    if len(texts) < max(10, k * 5):
        return pd.DataFrame(columns=["cluster_id", "top_terms"])

    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=8000, min_df=2)
    X = vec.fit_transform(list(texts))

    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)

    terms = np.array(vec.get_feature_names_out())
    out = []
    for cid in range(k):
        idx = np.where(labels == cid)[0]
        if len(idx) == 0:
            out.append((cid, ""))
            continue
        centroid = X[idx].mean(axis=0)
        scores = np.asarray(centroid).ravel()
        top = terms[np.argsort(scores)[::-1][:8]]
        out.append((cid, ", ".join(top)))

    return pd.DataFrame(out, columns=["cluster_id", "top_terms"])


def monthly_net_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) == 0:
        return pd.DataFrame(columns=["date", "mentions", "net_sent"])
    d = df.assign(date=df["created_utc"].dt.strftime("%Y-%m"))
    g = d.groupby("date")["sentiment_label"]
    out = pd.DataFrame({
        "mentions": g.size(),
        "pos": g.apply(lambda x: int((x == "positive").sum())),
        "neg": g.apply(lambda x: int((x == "negative").sum())),
    }).reset_index()
    out["net_sent"] = (out["pos"] - out["neg"]) / out["mentions"]
    return out[["date", "mentions", "net_sent"]]


def apply_keyword_filter(df: pd.DataFrame, keywords: list[str]) -> pd.DataFrame:
    if not keywords:
        return df
    pat = "|".join([re.escape(k.lower()) for k in keywords])
    return df[df["clean_text"].str.contains(pat, na=False)]


# ---------------------------
# UI header
# ---------------------------
MONITOR_URL = "https://prans-code.github.io/spotify-social-listening-demo/"
st.markdown(
    f"""
<div style="border:3px solid #d97706;background:#fef3c7;color:#111;border-radius:10px;
            padding:18px 22px;margin-bottom:18px">
  <div style="font-size:1.35rem;font-weight:800;margin-bottom:6px">
    Archive: this is an earlier version, no longer updated
  </div>
  <div style="font-size:1rem;margin-bottom:12px">
    This app was the first version of the project. The current, daily-updated
    <b>Public Sentiment Monitor</b> lives on its own site.
  </div>
  <a href="{MONITOR_URL}" target="_blank" rel="noopener"
     style="display:inline-block;background:#111;color:#fff;text-decoration:none;
            font-weight:700;font-size:1.1rem;padding:10px 18px;border-radius:8px">
    Go to the Public Sentiment Monitor &rarr;
  </a>
</div>
""",
    unsafe_allow_html=True,
)
st.title("Social Listening Dashboard (archived)")
st.caption("Earlier version of the project, kept for reference. Sentiment, trends, drivers, topics and AI summaries.")


# ---------------------------
# Sidebar: data source + filters
# ---------------------------
if "driver_keywords" not in st.session_state:
    st.session_state["driver_keywords"] = []

with st.sidebar:
    st.header("Data source")

    mode = st.radio("Choose dataset", ["Example brands", "Upload CSV"], index=0)
    df_raw = None
    brand_name = None

    if mode == "Example brands":
        brands = list_brands()
        if not brands:
            st.error("No data found in data/live/. Upload a CSV instead.")
            st.stop()
        brand_name = st.selectbox("Brand", brands)
        df_raw = read_csv_any(BRANDS_DIR / brand_name / "posts.csv")
        # Same defaults as the static dashboard: labelled opinion posts only
        if "sentiment_label" in df_raw.columns:
            df_raw = df_raw[df_raw["sentiment_label"].astype(str) != "pending"]
        if "is_opinion" in df_raw.columns:
            df_raw = df_raw[df_raw["is_opinion"].astype(str).str.lower() == "true"]

    if mode == "Upload CSV":
        up = st.file_uploader("Upload posts CSV", type=["csv"])
        if up is None:
            st.stop()

        df_raw = pd.read_csv(up)

        # Remove duplicate columns early
        df_raw = df_raw.loc[:, ~df_raw.columns.duplicated()].copy()

        brand_name = "Uploaded dataset"

        st.caption("Tip: Choose a datetime column (created_utc/timestamp) and a text column (text/body/title).")
        cols = list(df_raw.columns)

        def pick_guess(defaults: list[str]) -> str:
            low = [c.lower() for c in cols]
            for d in defaults:
                if d in low:
                    return cols[low.index(d)]
            # fuzzy contains
            for c in cols:
                cl = c.lower()
                if any(d in cl for d in defaults):
                    return c
            return cols[0]

        dt_guess = pick_guess(["created_utc", "created", "timestamp", "datetime", "date", "time", "created_at"])
        text_guess = pick_guess(["text", "body", "content", "comment", "selftext", "title", "message"])

        dt_col = st.selectbox("Datetime column", cols, index=cols.index(dt_guess) if dt_guess in cols else 0)
        text_col = st.selectbox(
            "Text column", cols,
            index=cols.index(text_guess) if text_guess in cols else min(1, len(cols)-1)
        )

        if dt_col == text_col:
            st.error("Datetime column and Text column must be different.")
            st.stop()

        # Avoid rename collisions: assign/overwrite instead
        df_raw["created_utc"] = df_raw[dt_col]
        df_raw["text"] = df_raw[text_col]

        parsed = parse_datetime_series(df_raw["created_utc"])
        ok_ratio = float(parsed.notna().mean()) if len(parsed) else 0.0

        st.caption(f"Datetime parse success: {ok_ratio:.0%}")
        if ok_ratio < 0.6:
            st.warning("Most datetime values couldn't be parsed. Please choose a different datetime column.")
        else:
            df_raw["created_utc"] = parsed

        # Optional: combine title + selftext if present (nice for Reddit)
        if "title" in df_raw.columns and "selftext" in df_raw.columns:
            if st.checkbox("Combine title + selftext as text", value=True):
                df_raw["text"] = df_raw["title"].astype(str) + "\n\n" + df_raw["selftext"].astype(str)

    # Normalize
    df = normalize_posts_df(df_raw)

    st.divider()
    st.header("Filters")

    min_date = df["created_utc"].min().date()
    max_date = df["created_utc"].max().date()
    date_range = st.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)

    platforms = sorted(df["platform"].astype(str).unique())
    platform_filter = st.multiselect("Platform", platforms, default=platforms)

    sources = sorted(df["subreddit"].astype(str).unique())
    source_filter = st.multiselect("Source (subreddit/site)", sources, default=sources)

    labels = sorted(df["sentiment_label"].astype(str).unique())
    default_labels = [x for x in ["positive", "neutral", "negative"] if x in labels] or labels
    sentiment_filter = st.multiselect("Sentiment", labels, default=default_labels)

    if df["sentiment_confidence"].notna().any():
        conf_min = float(np.nanmin(df["sentiment_confidence"]))
        conf_max = float(np.nanmax(df["sentiment_confidence"]))
        conf_range = st.slider("Confidence", 0.0, 1.0, (max(0.0, conf_min), min(1.0, conf_max)))
    else:
        conf_range = None

    if df["sentiment_score"].notna().any():
        score_min = float(np.nanmin(df["sentiment_score"]))
        score_max = float(np.nanmax(df["sentiment_score"]))
        score_range = st.slider("Sentiment score", -1.0, 1.0, (max(-1.0, score_min), min(1.0, score_max)))
    else:
        score_range = None

    search_text = st.text_input("Search posts", value="")
    must_have = st.text_input("Must-have keywords (comma separated)", value="").strip()
    must_keywords = [k.strip() for k in must_have.split(",") if k.strip()]

    st.divider()
    st.header("Driver keyword filter")
    st.caption("Select keywords in Drivers tab to filter the whole dashboard.")
    st.write(st.session_state.get("driver_keywords", []))
    if st.button("Clear driver keyword filter"):
        st.session_state["driver_keywords"] = []

    st.divider()
    st.header("AI status")
    st.caption("Gemini key found: " + ("yes" if get_gemini_key() else "no"))


# ---------------------------
# Apply filters
# ---------------------------
f = df.copy()
f = f[(f["created_utc"].dt.date >= date_range[0]) & (f["created_utc"].dt.date <= date_range[1])]
f = f[f["platform"].isin(platform_filter)]
f = f[f["subreddit"].isin(source_filter)]
f = f[f["sentiment_label"].isin(sentiment_filter)]

if conf_range is not None:
    f = f[
        (f["sentiment_confidence"].isna())
        | ((f["sentiment_confidence"] >= conf_range[0]) & (f["sentiment_confidence"] <= conf_range[1]))
    ]

if score_range is not None:
    f = f[
        (f["sentiment_score"].isna())
        | ((f["sentiment_score"] >= score_range[0]) & (f["sentiment_score"] <= score_range[1]))
    ]

if search_text.strip():
    s = search_text.strip().lower()
    f = f[f["text"].str.lower().str.contains(re.escape(s), na=False)]

if must_keywords:
    pat = "|".join([re.escape(k.lower()) for k in must_keywords])
    f = f[f["clean_text"].str.contains(pat, na=False)]

f = apply_keyword_filter(f, st.session_state.get("driver_keywords", []))


# ---------------------------
# KPI header + highlights
# ---------------------------
st.subheader(f"Brand: **{brand_name}**")
if "date_is_estimated" in f.columns and f["date_is_estimated"].astype(str).str.lower().eq("true").any():
    st.caption("Post dates are estimated from Reddit post IDs (accurate to about two weeks), so trends are shown by week or month.")
k = compute_kpis(f)

a, b, c, d = st.columns(4)
a.metric("Mentions", f"{int(k['mentions']):,}")
b.metric("% Positive", f"{k['pos_pct']:.1f}%")
c.metric("% Negative", f"{k['neg_pct']:.1f}%")
d.metric("Net Sentiment", f"{k['net_sent']:+.2f}")

# Highlights
if len(f) > 0:
    dn = monthly_net_sentiment(f)
    dn = dn[dn["mentions"] >= 20]
    if len(dn) > 0:
        worst = dn.sort_values("net_sent").iloc[0]
        st.markdown("### Highlights")
        st.info(
            f"**Most negative month (20+ posts):** {worst['date']}: net sentiment {float(worst['net_sent']):+.2f} "
            f"across {int(worst['mentions']):,} posts."
        )


# ---------------------------
# Tabs
# ---------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Overview", "Trends", "Drivers", "Explorer", "Compare periods"])

with tab1:
    if len(f) == 0:
        st.warning("No data for the current filters.")
    else:
        left, right = st.columns(2)

        with left:
            dist = f["sentiment_label"].value_counts().reset_index()
            dist.columns = ["sentiment_label", "count"]
            st.markdown("### Sentiment mix")
            st.plotly_chart(px.pie(dist, names="sentiment_label", values="count", hole=0.45), width="stretch")

        with right:
            by_plat = f.groupby(["platform", "sentiment_label"]).size().reset_index(name="count")
            st.markdown("### Platform mix")
            st.plotly_chart(px.bar(by_plat, x="platform", y="count", color="sentiment_label", barmode="stack"), width="stretch")

            neg_sources = (
                f[f["sentiment_label"] == "negative"]
                .groupby("subreddit")
                .size()
                .sort_values(ascending=False)
                .head(10)
                .reset_index(name="negative_mentions")
            )
            st.markdown("### Top sources by negative mentions")
            if len(neg_sources) == 0:
                st.caption("No negative posts in this filter set.")
            else:
                st.plotly_chart(px.bar(neg_sources, x="negative_mentions", y="subreddit", orientation="h"), width="stretch")

        # AI Insights expander
        with st.expander("AI insights (Gemini, based on current filters)", expanded=False):
            focus = st.text_input("Focus", value="subscription / pricing / cancellation")
            colA, colB = st.columns([1, 1])
            with colA:
                if st.button("Generate AI summary"):
                    if len(f) == 0:
                        st.warning("No posts in the current filter set.")
                    else:
                        sample = safe_sample_posts(f, max_posts=120)
                        out = gemini_summary_cached(str(brand_name), focus, tuple(sample))
                        st.markdown(out)
            with colB:
                q = st.text_input("Ask the data (AI)", value="What are the biggest subscription pain points?")
                if st.button("Ask Gemini"):
                    if len(f) == 0:
                        st.warning("No posts in the current filter set.")
                    else:
                        sample = safe_sample_posts(f, max_posts=120)
                        out = gemini_qa_cached(str(brand_name), q, tuple(sample))
                        st.markdown(out)

with tab2:
    if len(f) == 0:
        st.warning("No data for the current filters.")
    else:
        freq_label = st.selectbox("Aggregation", ["Monthly", "Weekly"], index=0)
        freq = {"Weekly": "W", "Monthly": "MS"}[freq_label]

        st.markdown("### Volume over time (by sentiment)")
        ts = time_series(f, freq=freq)
        if len(ts) == 0:
            st.info("No data for this filter set.")
        else:
            st.plotly_chart(px.area(ts, x="date", y="count", color="sentiment_label"), width="stretch")

        st.markdown("### Net sentiment by month")
        dn = monthly_net_sentiment(f)
        if len(dn) > 0:
            st.plotly_chart(px.line(dn, x="date", y="net_sent"), width="stretch")

with tab3:
    if len(f) == 0:
        st.warning("No data for the current filters.")
    else:
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Negative drivers (TF-IDF)")
            neg_texts = tuple(f.loc[f["sentiment_label"] == "negative", "clean_text"].astype(str).tolist())
            neg_terms = top_keywords_cached(neg_texts, n=25)

            if len(neg_terms) == 0:
                st.caption("No negative posts in this filter set.")
            else:
                st.plotly_chart(px.bar(neg_terms, x="score", y="term", orientation="h"), width="stretch")

                picked = st.multiselect(
                    "Select keywords to filter the whole dashboard",
                    neg_terms["term"].tolist(),
                    default=st.session_state.get("driver_keywords", []),
                    key="neg_kw_pick",
                )
                st.session_state["driver_keywords"] = picked

        with col2:
            st.markdown("### Positive drivers (TF-IDF)")
            pos_texts = tuple(f.loc[f["sentiment_label"] == "positive", "clean_text"].astype(str).tolist())
            pos_terms = top_keywords_cached(pos_texts, n=25)

            if len(pos_terms) == 0:
                st.caption("No positive posts in this filter set.")
            else:
                st.plotly_chart(px.bar(pos_terms, x="score", y="term", orientation="h"), width="stretch")

        st.divider()
        st.markdown("### Topic clusters (themes)")
        st.caption("TF-IDF and k-means clustering; each row lists a cluster's most typical terms.")
        enable = st.checkbox("Enable topic clustering", value=False)
        if enable:
            k_topics = st.slider("Number of topics", 2, 10, 5)
            texts_all = tuple(f["clean_text"].astype(str).tolist())
            clusters = topic_clusters_cached(texts_all, k=k_topics)

            if len(clusters) == 0:
                st.warning("Not enough data for clustering with current filters.")
            else:
                st.dataframe(clusters, width="stretch")

with tab4:
    if len(f) == 0:
        st.warning("No data for the current filters.")
    else:
        st.download_button(
            "Download filtered posts (CSV)",
            data=f.to_csv(index=False).encode("utf-8"),
            file_name="filtered_posts.csv",
            mime="text/csv",
        )

        st.caption(f"Driver keyword filter active: {st.session_state.get('driver_keywords', [])}")

        show_cols = [c for c in ["created_utc", "platform", "subreddit", "sentiment_label",
                                "sentiment_source", "aspect", "vader_compound", "text"] if c in f.columns]
        f_show = f.sort_values("created_utc", ascending=False).reset_index(drop=True)

        sort_mode = st.selectbox("Sort by", ["Newest", "Oldest", "Most negative VADER score"], index=0)
        if sort_mode == "Oldest":
            f_show = f_show.sort_values("created_utc", ascending=True).reset_index(drop=True)
        elif sort_mode == "Most negative VADER score" and "vader_compound" in f_show.columns:
            f_show = f_show.sort_values("vader_compound", ascending=True).reset_index(drop=True)

        st.dataframe(f_show[show_cols], width="stretch", height=520)

        idx = st.number_input("Open full post (row #)", 0, len(f_show) - 1, 0, 1)
        st.markdown("#### Full text")
        st.write(f_show.loc[int(idx), "text"])

with tab5:
    if len(df) == 0:
        st.warning("No data loaded.")
    else:
        st.markdown("### Compare two time windows")
        st.caption("Pick two periods to show changes in sentiment mix + net sentiment.")

        full_min = df["created_utc"].min().date()
        full_max = df["created_utc"].max().date()

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Period A**")
            a_range = st.date_input(
                "A date range", value=(full_min, full_max),
                min_value=full_min, max_value=full_max, key="a_range"
            )
        with c2:
            st.markdown("**Period B**")
            b_range = st.date_input(
                "B date range", value=(full_min, full_max),
                min_value=full_min, max_value=full_max, key="b_range"
            )

        def slice_period(dfr: pd.DataFrame, dr):
            out = dfr[(dfr["created_utc"].dt.date >= dr[0]) & (dfr["created_utc"].dt.date <= dr[1])]
            out = out[out["platform"].isin(platform_filter)]
            out = out[out["subreddit"].isin(source_filter)]
            out = out[out["sentiment_label"].isin(sentiment_filter)]
            return out

        A = slice_period(df, a_range)
        B = slice_period(df, b_range)

        kA = compute_kpis(A)
        kB = compute_kpis(B)

        x1, x2, x3, x4 = st.columns(4)
        x1.metric("Mentions (A)", f"{int(kA['mentions']):,}")
        x2.metric("Mentions (B)", f"{int(kB['mentions']):,}")
        x3.metric("Net Sent (A)", f"{kA['net_sent']:+.2f}")
        x4.metric("Net Sent (B)", f"{kB['net_sent']:+.2f}", delta=f"{(kB['net_sent']-kA['net_sent']):+.2f}")

        distA = A["sentiment_label"].value_counts(normalize=True).reset_index()
        distA.columns = ["sentiment_label", "pct"]
        distA["period"] = "A"

        distB = B["sentiment_label"].value_counts(normalize=True).reset_index()
        distB.columns = ["sentiment_label", "pct"]
        distB["period"] = "B"

        dist = pd.concat([distA, distB], ignore_index=True)
        dist["pct"] = dist["pct"] * 100

        st.markdown("### Sentiment mix comparison")
        st.plotly_chart(px.bar(dist, x="sentiment_label", y="pct", color="period", barmode="group"), width="stretch")
