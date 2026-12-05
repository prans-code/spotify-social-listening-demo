"""Hybrid sentiment: VADER where it is confident, Gemini where it is not.

Steps (run all with `python -I src/sentiment_hybrid.py all`):

  sample    Draw a 200-post evaluation sample, stratified by brand and by
            VADER confidence band (|compound|), with population weights.
  label     Label the sample with Gemini (strict JSON: sentiment + aspect).
  evaluate  Compare VADER with Gemini on the sample, choose the VADER
            confidence threshold, and estimate coverage, agreement and cost.
  apply     Label every post below the threshold with Gemini and write the
            final hybrid label into data/archive/reddit/<Brand>/posts.csv.

The Gemini key is read from the GEMINI_API_KEY environment variable or, on
Windows, from the user-level environment. It is never printed or saved.
Gemini responses are cached in data/sentiment/gemini_labels.csv, so re-runs
only call the API for posts that have no cached label.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BRANDS_DIR = ROOT / "data" / "archive" / "reddit"
OUT_DIR = ROOT / "data" / "sentiment"
SAMPLE_PATH = OUT_DIR / "eval_sample.csv"
CACHE_PATH = OUT_DIR / "gemini_labels.csv"
USAGE_PATH = OUT_DIR / "gemini_usage.csv"
EVAL_PATH = OUT_DIR / "evaluation.json"

MODEL = "gemini-3.5-flash-lite"
PROMPT_VERSION = "v1"
# Paid-tier list prices, USD per 1M tokens (output includes thinking tokens).
# Source: https://aistudio.google.com/docs/pricing, checked 1 December 2026.
PRICE_IN_PER_M = 0.30
PRICE_OUT_PER_M = 2.50

SAMPLE_SIZE = 200
BANDS = [0.0, 0.25, 0.5, 0.75, 1.0001]
BAND_NAMES = ["0.00-0.25", "0.25-0.50", "0.50-0.75", "0.75-1.00"]
TARGET_AGREEMENT = 0.85      # VADER must match Gemini this often above the threshold
THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 2)
BATCH_SIZE = 20
MIN_SECONDS_BETWEEN_CALLS = 4.0   # about 15 requests a minute
MAX_CHARS = 1200

LABELS = ["positive", "neutral", "negative"]
ASPECTS = [
    "pricing", "ads", "product_quality", "features_ux", "content_catalogue",
    "reliability_bugs", "customer_service", "community_culture",
    # added for public issues and news-driven topics (live data, December 2026)
    "policy_regulation", "ethics_safety", "people_leadership", "news_events", "other",
]

PROMPT = """You label public social media posts for a brand-monitoring dashboard.
For each post, return:
- sentiment: the overall tone the author expresses in the post (positive, neutral or negative).
  Use neutral for questions, announcements, factual posts or mixed posts with no clear lean.
- aspect: the main subject of the post, one of: {aspects}.
Return one JSON object per post, using the same id. Brand: {brand}.

Posts:
{posts}"""


# ---------------------------------------------------------------- helpers
def get_api_key() -> str | None:
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key
    if sys.platform == "win32":
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "[Environment]::GetEnvironmentVariable('GEMINI_API_KEY','User')"],
                capture_output=True, text=True, timeout=30,
            )
            key = out.stdout.strip()
        except Exception:
            key = ""
    return key or None


def load_posts() -> pd.DataFrame:
    frames = [pd.read_csv(p, dtype={"id": str}) for p in sorted(BRANDS_DIR.glob("*/posts.csv"))]
    if not frames:
        raise SystemExit("No data/archive/reddit/<Brand>/posts.csv files found. Run src/prepare_data.py first.")
    df = pd.concat(frames, ignore_index=True)
    df["abs_compound"] = df["vader_compound"].abs()
    df["band"] = pd.cut(df["abs_compound"], BANDS, labels=BAND_NAMES, right=False).astype(str)
    return df


def load_cache() -> pd.DataFrame:
    if CACHE_PATH.exists():
        c = pd.read_csv(CACHE_PATH, dtype={"id": str})
        return c[(c["model"] == MODEL) & (c["prompt_version"] == PROMPT_VERSION)]
    return pd.DataFrame(columns=["id", "gemini_label", "aspect", "model", "prompt_version"])


# ---------------------------------------------------------------- sample
def cmd_sample(_: argparse.Namespace) -> None:
    df = load_posts()
    strata = df.groupby(["brand", "band"]).size()
    per = SAMPLE_SIZE // len(strata)
    extra = SAMPLE_SIZE - per * len(strata)
    parts = []
    for i, ((brand, band), n_pop) in enumerate(strata.items()):
        n = min(n_pop, per + (1 if i < extra else 0))
        g = df[(df["brand"] == brand) & (df["band"] == band)].sample(n=n, random_state=42)
        g = g.assign(weight=n_pop / n)
        parts.append(g)
    sample = pd.concat(parts, ignore_index=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sample[["id", "brand", "community", "band", "vader_compound", "vader_label", "weight"]].to_csv(
        SAMPLE_PATH, index=False)
    print(f"Sample: {len(sample)} posts in {len(strata)} strata -> {SAMPLE_PATH.relative_to(ROOT)}")


# ---------------------------------------------------------------- Gemini
class GeminiLabeller:
    def __init__(self) -> None:
        key = get_api_key()
        if not key:
            raise SystemExit("GEMINI_API_KEY is not set. Set it, then run this step again.")
        from google import genai
        from google.genai import types
        self.types = types
        self.client = genai.Client(api_key=key)
        self.last_call = 0.0
        self.schema = {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "id": {"type": "STRING"},
                    "sentiment": {"type": "STRING", "enum": LABELS},
                    "aspect": {"type": "STRING", "enum": ASPECTS},
                },
                "required": ["id", "sentiment", "aspect"],
            },
        }

    def _call(self, prompt: str):
        wait = MIN_SECONDS_BETWEEN_CALLS - (time.time() - self.last_call)
        if wait > 0:
            time.sleep(wait)
        cfg = self.types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=self.schema,
            temperature=0,
            thinking_config=self.types.ThinkingConfig(thinking_level="minimal"),
        )
        for attempt in range(6):
            self.last_call = time.time()
            try:
                return self.client.models.generate_content(model=MODEL, contents=prompt, config=cfg)
            except Exception as e:  # retry on quota, rate and server errors
                msg = str(e).lower()
                if any(s in msg for s in ("429", "resource_exhausted", "quota", "rate", "503", "500", "unavailable")):
                    time.sleep(min(60, 5 * 2 ** attempt))
                    continue
                raise
        raise RuntimeError("Gemini call failed after retries")

    def label(self, posts: pd.DataFrame) -> pd.DataFrame:
        """Label posts not already cached; append results to the cache."""
        cache = load_cache()
        todo = posts[~posts["id"].isin(cache["id"])]
        print(f"Gemini: {len(posts) - len(todo)} cached, {len(todo)} to label")
        for brand, group in todo.groupby("brand"):
            for start in range(0, len(group), BATCH_SIZE):
                batch = group.iloc[start:start + BATCH_SIZE]
                payload = json.dumps(
                    [{"id": r.id, "text": str(r.text)[:MAX_CHARS]} for r in batch.itertuples()],
                    ensure_ascii=False,
                )
                prompt = PROMPT.format(aspects=", ".join(ASPECTS), brand=brand, posts=payload)
                resp = self._call(prompt)
                try:
                    items = json.loads(resp.text)
                except (json.JSONDecodeError, TypeError):
                    print("  skipped a batch with invalid JSON; it will be retried on the next run")
                    continue
                ids = set(batch["id"])
                rows = [
                    {"id": str(it["id"]), "gemini_label": it["sentiment"], "aspect": it["aspect"],
                     "model": MODEL, "prompt_version": PROMPT_VERSION}
                    for it in items
                    if str(it.get("id")) in ids and it.get("sentiment") in LABELS and it.get("aspect") in ASPECTS
                ]
                rows = list({r["id"]: r for r in rows}.values())
                self._append(CACHE_PATH, pd.DataFrame(rows))
                u = resp.usage_metadata
                self._append(USAGE_PATH, pd.DataFrame([{
                    "model": MODEL, "posts": len(rows),
                    "input_tokens": u.prompt_token_count or 0,
                    "output_tokens": (u.candidates_token_count or 0) + (u.thoughts_token_count or 0),
                }]))
                print(f"  {brand}: labelled {len(rows)}/{len(batch)}")
        cache = load_cache()
        return posts.merge(cache[["id", "gemini_label", "aspect"]], on="id", how="left")

    @staticmethod
    def _append(path: Path, rows: pd.DataFrame) -> None:
        if rows.empty:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        rows.to_csv(path, mode="a", header=not path.exists(), index=False)


def cmd_label(_: argparse.Namespace) -> None:
    if not SAMPLE_PATH.exists():
        raise SystemExit("Run the 'sample' step first.")
    sample = pd.read_csv(SAMPLE_PATH, dtype={"id": str})
    posts = load_posts()[["id", "brand", "text"]]
    GeminiLabeller().label(sample[["id"]].merge(posts, on="id"))


# ---------------------------------------------------------------- evaluate
def cost_per_post() -> float | None:
    if not USAGE_PATH.exists():
        return None
    u = pd.read_csv(USAGE_PATH)
    u = u[u["model"] == MODEL]
    if u["posts"].sum() == 0:
        return None
    usd = (u["input_tokens"].sum() * PRICE_IN_PER_M + u["output_tokens"].sum() * PRICE_OUT_PER_M) / 1e6
    return usd / u["posts"].sum()


def cmd_evaluate(_: argparse.Namespace) -> dict:
    sample = pd.read_csv(SAMPLE_PATH, dtype={"id": str})
    s = sample.merge(load_cache()[["id", "gemini_label", "aspect"]], on="id", how="inner")
    if s.empty:
        raise SystemExit("No Gemini labels for the sample yet. Run the 'label' step first.")
    s["agree"] = (s["vader_label"] == s["gemini_label"]).astype(float)
    s["abs_compound"] = s["vader_compound"].abs()
    pop = load_posts()

    def wmean(d: pd.DataFrame) -> float:
        return float(np.average(d["agree"], weights=d["weight"])) if len(d) else float("nan")

    rows = []
    for t in THRESHOLDS:
        conf = s[s["abs_compound"] >= t]
        rows.append({
            "threshold": float(t),
            "coverage": float((pop["abs_compound"] >= t).mean()),   # share of all posts VADER keeps
            "vader_agreement_above": wmean(conf),
            "sample_n_above": int(len(conf)),
        })
    grid = pd.DataFrame(rows)
    ok = grid[(grid["vader_agreement_above"] >= TARGET_AGREEMENT) & (grid["sample_n_above"] >= 30)]
    # None means no threshold met the target, so every post goes to Gemini.
    chosen = float(ok["threshold"].min()) if len(ok) else None
    above = float(ok.loc[ok["threshold"] == chosen, "vader_agreement_above"].iloc[0]) if chosen else None

    labels = ["positive", "neutral", "negative"]
    confusion = (
        s.pivot_table(index="gemini_label", columns="vader_label", values="weight", aggfunc="sum", fill_value=0)
        .reindex(index=labels, columns=labels, fill_value=0)
    )
    confusion = (confusion / confusion.values.sum()).round(3)

    cpp = cost_per_post()
    coverage = float((pop["abs_compound"] >= chosen).mean()) if chosen else 0.0
    result = {
        "model": MODEL,
        "sample_size": int(len(s)),
        "target_agreement": TARGET_AGREEMENT,
        "vader_vs_gemini_agreement_all": round(wmean(s), 3),
        "vader_vs_gemini_agreement_unweighted": round(float(s["agree"].mean()), 3),
        "best_vader_agreement_at_any_threshold": round(float(grid["vader_agreement_above"].max()), 3),
        "agreement_by_band": {b: round(wmean(s[s["band"] == b]), 3) for b in BAND_NAMES},
        "agreement_by_brand": {b: round(wmean(g), 3) for b, g in s.groupby("brand")},
        "gemini_label_share": {k: round(float(v), 3) for k, v in
                               s.groupby("gemini_label")["weight"].sum().div(s["weight"].sum()).items()},
        "vader_label_share": {k: round(float(v), 3) for k, v in
                              s.groupby("vader_label")["weight"].sum().div(s["weight"].sum()).items()},
        "confusion_share_rows_gemini_cols_vader": confusion.to_dict(orient="index"),
        "chosen_threshold": chosen,
        "vader_coverage": round(coverage, 3),
        "gemini_share": round(1 - coverage, 3),
        "vader_agreement_above_threshold": round(above, 3) if above is not None else None,
        "estimated_hybrid_agreement_with_gemini": round(coverage * above + (1 - coverage), 3) if above else 1.0,
        "cost_usd_per_1000_posts_gemini_only": round(cpp * 1000, 4) if cpp else None,
        "cost_usd_per_1000_posts_hybrid": round(cpp * 1000 * (1 - coverage), 4) if cpp else None,
        "price_basis": f"{MODEL} paid tier, ${PRICE_IN_PER_M}/1M input, ${PRICE_OUT_PER_M}/1M output",
        "threshold_grid": grid.round(3).to_dict(orient="records"),
    }
    EVAL_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "threshold_grid"}, indent=2))
    return result


# ---------------------------------------------------------------- apply
def cmd_apply(_: argparse.Namespace) -> None:
    if not EVAL_PATH.exists():
        raise SystemExit("Run the 'evaluate' step first.")
    t = json.loads(EVAL_PATH.read_text(encoding="utf-8"))["chosen_threshold"]
    t = float("inf") if t is None else t   # no confident VADER band: Gemini labels every post
    posts = load_posts()
    uncertain = posts[posts["abs_compound"] < t][["id", "brand", "text"]]
    GeminiLabeller().label(uncertain)
    cache = load_cache()[["id", "gemini_label", "aspect"]]

    for path in sorted(BRANDS_DIR.glob("*/posts.csv")):
        df = pd.read_csv(path, dtype={"id": str})
        df = df.drop(columns=[c for c in ("sentiment_label", "sentiment_source", "aspect") if c in df], errors="ignore")
        df = df.merge(cache, on="id", how="left")
        use_vader = (df["vader_compound"].abs() >= t) | df["gemini_label"].isna()
        df["sentiment_label"] = np.where(use_vader, df["vader_label"], df["gemini_label"])
        df["sentiment_source"] = np.where(use_vader, "vader", "gemini")
        df = df.drop(columns=["gemini_label"])
        df.to_csv(path, index=False, encoding="utf-8")
        share = (df["sentiment_source"] == "gemini").mean()
        print(f"{path.parent.name}: {len(df):,} posts, {share:.0%} labelled by Gemini")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["sample", "label", "evaluate", "apply", "all"])
    args = ap.parse_args()
    steps = {"sample": cmd_sample, "label": cmd_label, "evaluate": cmd_evaluate, "apply": cmd_apply}
    if args.step == "all":
        for name in ("sample", "label", "evaluate", "apply"):
            print(f"== {name}")
            steps[name](args)
    else:
        steps[args.step](args)


if __name__ == "__main__":
    main()
