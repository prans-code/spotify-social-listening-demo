# Social Listening Dashboard

Sentiment, topics and trends in public Reddit discussion about three example brands: Spotify, Netflix and Nike.

**Dashboard:** https://prans-code.github.io/spotify-social-listening-demo/

**Streamlit app (with live AI questions):** https://spotify-social-listening-demo-n7nv2yqjzfxfc92cnqtk4n.streamlit.app

![Dashboard screenshot](docs/screenshot.png)

The three brands are examples chosen because they attract a lot of public discussion. This project has no connection with them.

## What it shows

For each brand, from 2,113 public Reddit posts dated February 2025 to February 2026. Every filter updates every view at once, in the browser.

**Filters:** brand, date range, platform, source (subreddit), sentiment, subject, VADER confidence, VADER sentiment score, free-text search and must-have keywords. The current view, including filters and the open tab, is kept in the page address, so a copied link reopens it exactly.

- **Overview:** number of posts, share positive, neutral and negative, net sentiment (positive share minus negative share, in percentage points), highlights, sentiment mix, sources and platforms by sentiment, and an AI summary with a choice of focus (overall, pricing and ads, product and content, reliability and service).
- **Trends:** posts and net sentiment over time, by day, week or month.
- **Drivers:** TF-IDF keywords in negative and positive posts (select one to filter by it), subjects by sentiment, and topic clusters with an adjustable number of topics (2 to 10), each with an AI-written name and summary and typical example posts.
- **Explorer:** a searchable, sortable, paged table of posts (newest, oldest, most negative, most positive, most confident), with CSV download of every filtered post.
- **Compare periods:** any two date ranges side by side: key figures with changes, sentiment mix and the terms whose share rose or fell most.
- **VADER vs AI:** agreement, Cohen's kappa, confusion matrix, label shares and agreement by VADER confidence, all for the filtered posts.
- **AI answers:** answers to six fixed questions per brand, with short quotes as evidence. A live question box would need an API key in the browser, which a public static page cannot keep secret, so these answers are generated in advance and labelled as such.

AI text (summaries, answers, topic names) is generated in advance from samples of posts and does not change with the filters; the page says so wherever it appears.

The page is a single static HTML file, `docs/index.html`, with the data embedded in it (about 1.6 MB), so it works opened straight from disk and on GitHub Pages without a server. Charts use Chart.js from a CDN; without an internet connection the figures, tables and lists still work. A Streamlit app (`app.py`) offers the same data with live AI questions when a Gemini API key is set.

| Brand | Posts | Subreddits |
|---|---|---|
| Spotify | 1,244 | r/truespotify, r/music, r/spotify, r/audiophile, r/headphones, r/technology |
| Netflix | 585 | r/netflix, r/movies, r/television, r/cordcutters |
| Nike | 284 | r/sneakers, r/running, r/streetwear |

## How sentiment works

Each post gets one label: positive, neutral or negative. The pipeline is a hybrid of two methods:

1. **VADER**, a fast rule-based scorer, gives every post a compound score from -1 to +1.
2. **Gemini** (`gemini-3.5-flash-lite`) labels a post with sentiment and its main subject, returning strict JSON.

The rule is: keep VADER's label where VADER is confident (|compound| at or above a threshold), otherwise use Gemini. The threshold is chosen on an evaluation sample as the lowest value at which VADER agrees with Gemini on at least 85% of posts.

**Evaluation sample.** 200 posts, stratified by brand and by VADER confidence band (four bands of |compound|), with weights so that results represent the full dataset.

**Results on this data:**

| Measure | Result |
|---|---|
| VADER agrees with Gemini (all posts, weighted) | 37% |
| Best VADER agreement above any threshold (0.05 to 0.95) | 44% (target 85%) |
| Threshold chosen | none: no threshold reached the target |
| Posts labelled by VADER / by Gemini | 0% / 100% |
| Share labelled positive: VADER / Gemini | 72% / 26% |
| Share labelled neutral: VADER / Gemini | 11% / 47% |
| Estimated Gemini cost per 1,000 posts | about US$0.14 |

Cost is measured from the token counts of the actual requests, at the `gemini-3.5-flash-lite` paid-tier list price of US$0.30 per million input tokens and US$2.50 per million output tokens (Google AI pricing page, checked 1 December 2026). Labelling all 2,113 posts cost about US$0.30. Full results, including agreement by confidence band and by brand and the confusion matrix, are in `data/sentiment/evaluation.json`.

In practice, VADER reads long Reddit posts as positive far more often than they are: it counts words such as "love", "best" and "thanks" even when the post is a question, a complaint or a neutral description. Its confidence does not help, because its strongest scores are no more reliable than its weakest. So on this dataset the hybrid rule sends every post to Gemini, and VADER is kept as the fallback when no API key is available. The code still applies the rule, so on other data where VADER is reliable above some threshold, it will keep those labels.

**These labels are model-generated, not a human gold standard.** The evaluation compares two models with each other. A spot check, reading 20 random posts from the sample, judged the Gemini label reasonable for 18 and the VADER label for 10. A human-labelled sample would be needed to report true accuracy.

Gemini labels are cached in `data/sentiment/gemini_labels.csv` and AI summaries, answers and topic names in `data/sentiment/ai_cache.json`; requests are rate-limited (about 15 a minute, 20 posts per request) and retried with back-off on quota errors.

## Data and ethics

- **Public posts only.** Posts were collected through Reddit's public search (`search.json`), using brand search terms in relevant subreddits. Searches were limited to the past year and returned the newest results, so the volume of recent months is higher by construction; the posts-per-month chart describes the sample, not total discussion.
- **No usernames stored.** Author names are never collected. Usernames, @handles and e-mail addresses that appear inside post text are replaced with `[user]` or `[email]`. Post IDs are kept so the data can be checked and refreshed; links and author fields are not stored.
- **Short text only.** The dashboard holds no post IDs, usernames or links, and each post's text is cut to its first 600 characters.
- **Dates are estimated.** The stored snapshot has no original timestamps. Reddit post IDs are sequential base-36 numbers, so each post's date is estimated by interpolating its ID between reference posts with known dates (see `src/prepare_data.py`). This is accurate to about two weeks, which is why trends are shown by month. A fresh scrape records exact timestamps.
- **Platform terms.** Reddit and YouTube restrict automated collection and reuse of their content. Check their current terms (Reddit's Developer and Data API terms, YouTube's Terms of Service) before collecting data, and use the official APIs for anything beyond small personal research. The YouTube comment scraper is included for completeness; the stored snapshot contains Reddit posts only.

## Limitations

- About 2,100 posts across three brands is a small sample, and early months contain few posts.
- Sentiment is the overall tone of a post, not necessarily its view of the brand. A post praising a film on Netflix counts as positive.
- Subreddit choice shapes the results: r/sneakers and r/music are enthusiast communities, r/cordcutters is cost-focused.
- Topics come from k-means on TF-IDF features; they group posts by shared words and need human interpretation.
- AI summaries (150 posts per focus), answers (200 posts per brand) and topic names (8 typical posts per topic) are written from samples and can miss or overstate themes.
- Trends by day or week are approximate, because post dates are estimated to about two weeks.

## Run locally

Requires Python 3.11 or later.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

AI features in the app need a Gemini API key in the `GEMINI_API_KEY` environment variable, or in `.streamlit/secrets.toml` as `GEMINI_API_KEY = "..."` (this file is git-ignored). Everything else works without a key.

To view the static dashboard, open `docs/index.html` in a browser. No server is needed.

### Rebuild the data

```bash
pip install -r requirements-scrape.txt
python -I scripts/hard_scrape_reddit_json.py --brand Spotify --subreddits "spotify,truespotify,music" --queries "spotify,spotify app,spotify ads"
python -I src/prepare_data.py                 # data/raw -> data/brands, masks usernames, scores with VADER
python -I src/sentiment_hybrid.py all         # evaluation sample, Gemini labels, threshold, final labels
python -I src/export_dashboard.py             # embeds the data in docs/index.html (--no-ai: cached AI text only)
```

### Project layout

```
app.py                          Streamlit app
data/brands/<Brand>/posts.csv   one row per post: text, estimated date, VADER score, final label, subject
data/sentiment/                 evaluation sample, Gemini label cache, token usage, evaluation results, AI text cache
docs/                           static dashboard (GitHub Pages), data embedded
scripts/                        Reddit and YouTube collectors
src/                            data preparation, hybrid sentiment, dashboard export
```

## Licence

MIT. See [LICENSE](LICENSE).
