# Public Sentiment Monitor

What people feel about any topic on Bluesky and YouTube, how it changes, and which events caused the jumps. Collected and labelled by AI every day, for free. Started with Spotify, Netflix and Apple Music.

**Research question:** does public sentiment on social media track real-world events, and can cheap sentiment tools be trusted to measure it?

**Main page:** https://spotify-social-listening-demo.vercel.app/ · **Technical view:** https://spotify-social-listening-demo.vercel.app/technical.html

The Vercel site adds a **Right now on Bluesky** panel with the newest posts, fetched when you open it. Mirror without the live panel: [GitHub Pages](https://prans-code.github.io/spotify-social-listening-demo/). The live panels run as small Vercel functions (in `docs/api/`), so they only appear on the Vercel site; on GitHub Pages or a local copy the rest of the page works and those panels stay hidden.

![Dashboard screenshot](docs/screenshot.png)

The brands are examples chosen because they attract a lot of public discussion. This project has no connection with them.

> **Archive only:** an earlier version of this project, a Streamlit app, is still online at https://spotify-social-listening-demo-n7nv2yqjzfxfc92cnqtk4n.streamlit.app. It is no longer updated. Use the main page above for current data.

## What it does

- **Collects** public Bluesky posts and YouTube comments about each brand once a day (GitHub Actions).
- **Samples** up to 200 posts per brand per day at random, while counting every post collected.
- **Labels** each sampled post with Gemini: is it an opinion at all, its sentiment, emotion, stance (for or against the topic), any plan to act (cancel, switch, buy, recommend, and which competitor), sarcasm, and a sentiment for each subject it mentions.
- **Finds events:** flags days when the number of Bluesky posts, or the share of negative or positive opinions, jumps far above the previous 14 days; Gemini explains each one from that day's posts and matches it to news headlines from GDELT (with the Guardian as a backup).
- **Publishes** a static dashboard on GitHub Pages: overview, trends, drivers, a post explorer, period comparison, AI summaries and answers.
- **Adds topics on request:** the "+ Suggest a topic" button opens a GitHub form; the owner approves with `/approve`. See [Adding a topic](#adding-a-topic).

Four pages:

| Page | What it shows |
|---|---|
| `docs/index.html` | Main page: headline, mood over time with events, praise and complaints by subject, emotions, plans to act, mood calendar, example posts, AI weekly brief |
| `docs/technical.html` | Technical view: every labelled Bluesky post with filters, explorer, topics, drivers, period comparison, AI versus VADER |
| `docs/archive.html` | Reddit archive: 2,113 posts about Spotify, Netflix and Nike, February 2025 to February 2026 (no longer updated) |
| `docs/method.html` | About the method: collection, sampling, labelling, AI versus VADER, limits |

## Adding a topic

1. **Suggest.** Anyone signed in to GitHub clicks **+ Suggest a topic** on the main page and fills in the form (name, optional notes). This opens an issue.
2. **The AI proposes search terms.** A GitHub Action asks Gemini for Bluesky and YouTube search terms plus words to exclude, tests them on the last 24 hours of Bluesky, and replies on the issue with the terms (as a JSON block), the number of posts found and a few example posts. Fewer than about 50 posts a day means the topic's pages will be thin. At most 5 suggestions a day get a proposal, to protect the free AI quota; later ones are closed with a note asking to try again tomorrow.
3. **The owner decides.** Only the repository owner's comment counts:
   - `/approve` adds the topic with the proposed terms.
   - To change the terms, copy the JSON block into a new comment, edit it (for example add referral links to `exclude_terms`), and include `/approve` in that comment.
   - Closing the issue cancels the request.
4. **The topic goes live.** The Action adds it to `config/brands.json`, collects the last 3 days of Bluesky posts and 7 days of YouTube comments, labels a sample, rebuilds the pages and closes the issue. It waits if the daily update is running (the two never run at once). The topic usually appears within 10 to 30 minutes, but if the free Gemini quota for the day is used up its posts show as "not labelled yet" until the next daily run. From then on the daily update collects it like every other topic, so its history builds up day by day. If adding fails, the Action says so on the issue and you can comment `/approve` again.

Every topic shares one free Gemini quota, so about 15 to 20 topics is the practical limit.

## Why the data comes from Bluesky and YouTube

The first version collected Reddit posts through Reddit's logged-out search. In 2026 Reddit started refusing those requests (HTTP 403, confirmed for this project on 5 December 2026), and its official API now needs approval. The Reddit data is kept as an archive. Bluesky's public search needs no login, and YouTube comments come through Google's official, free YouTube Data API.

## How sentiment works

Each sampled post is sent to Gemini (`gemini-3.5-flash-lite`, free tier), 20 posts per request, which returns strict JSON:

- `is_opinion`: false for adverts, deals, automatic "now playing" song shares, bots, headlines with no comment and unrelated uses of the brand name. On the first live run about 42% of sampled posts were not opinions. They are hidden on the dashboard by default and can be included with one tick.
- `sentiment`: positive, neutral or negative.
- `aspect`: pricing, ads, product quality, features, content, reliability, customer service, community or other.

**AI versus VADER.** VADER is a free rule-based scorer. On the live opinion posts it gives the same label as the AI only about half the time (Cohen's kappa about 0.26). On the archived Reddit posts it agreed on 37%, and it called 72% of posts positive against the AI's 26%, because it counts words such as "love" or "best" even in complaints and questions. A planned hybrid (VADER where confident, AI elsewhere) was dropped because VADER never reached the 85% agreement target at any confidence level. The dashboard's **Sentiment labels from** switch redraws every chart with VADER's labels so the difference is visible. Details and current figures are on the method page.

**These labels are model-generated, not a human gold standard.** A spot check of 20 archived posts judged the AI label reasonable for 18 and VADER's for 10. A human-labelled sample would be needed to report true accuracy.

**Cost: nothing.** With three brands the daily run uses roughly 70 Gemini requests (about 30 for labels, the rest for summaries and topic names) and under 1,000 of YouTube's 10,000 free daily quota units. If Gemini's free daily limit is reached, the remaining posts stay "pending" and are labelled the next day. At paid prices, labelling measured about US$0.14 per 1,000 posts.

## Data and ethics

- **Public posts only.** No usernames, handles, display names or author IDs are stored. Post IDs are one-way hashes. Handles, usernames and e-mail addresses inside post text are replaced with `[user]` or `[email]`.
- **YouTube comments are never shown or saved as text.** They are read once to label them, then only the labels are kept, for 30 days. The technical view therefore shows Bluesky posts only.
- **Short text only.** The dashboard holds no IDs, usernames or links, and each post's text is cut to its first 600 characters.
- **Free-tier AI.** Under Google's free tier, the text sent to Gemini (public posts, already masked) may be used by Google to improve its products.
- **Platform terms.** Check Bluesky's and YouTube's current terms before reusing this code to collect data, and keep collection small and polite.

## Limitations

- Bluesky and YouTube users are not a representative sample of any brand's customers.
- 200 posts per brand per day gives daily sentiment shares within about 7 percentage points; weekly views are steadier.
- Search terms decide what is collected. The AI's opinion flag removes most unrelated posts, not all.
- Sentiment is the overall tone of a post, not necessarily its view of the brand.
- Topics come from k-means on TF-IDF features; they group posts by shared words and need human interpretation.
- AI summaries, answers and topic names are written from samples and can miss or overstate themes.

## Run locally

Requires Python 3.12 or later.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py                         # the archived earlier version
```

To view the static dashboard, open `docs/index.html` in a browser. No server is needed.

### API keys

The daily pipeline needs two free keys, set as environment variables (on Windows, user environment variables also work):

- `GEMINI_API_KEY`: from Google AI Studio. Use a project without billing to stay on the free tier.
- `YOUTUBE_API_KEY`: from Google Cloud Console, with the YouTube Data API v3 enabled.
- `GUARDIAN_API_KEY` (optional): a free non-commercial developer key from the Guardian's Open Platform, used only when GDELT returns no news.

On GitHub, add both as repository secrets (Settings, Secrets and variables, Actions). The archived Streamlit app's AI questions also read `GEMINI_API_KEY`, or `.streamlit/secrets.toml` (git-ignored).

### Run the daily update by hand

```bash
pip install -r requirements-pipeline.txt
python -I scripts/collect_bluesky.py          # last 2 days of Bluesky posts -> data/raw/live/
python -I scripts/collect_youtube.py          # recent YouTube comments -> data/raw/live/
python -I src/live_update.py                  # count, sample, label -> data/live/
python -I src/events.py                       # detect, explain and match events -> data/live/events.json
python -I src/build_monitor.py                # main page -> docs/index.html
python -I src/export_dashboard.py             # technical view -> docs/technical.html
python -I src/build_method_page.py            # -> docs/method.html
```

`python -I src/export_dashboard.py --mode archive` rebuilds the Reddit archive page.

### Tests and the daily alarm

```
pip install pytest
python -m pytest -q
```

The tests need no keys and no internet. They check that personal details are masked, that no YouTube wording is saved, and that the alarm works. GitHub runs them on every pull request.

The last step of the daily job, `src/check_health.py`, turns the run red when Bluesky posts stop for more than 2 days, YouTube comments stop for more than 5, or more than 600 posts are waiting for a label.

### Project layout

```
config/brands.json                  brands and their search terms (the Add a company flow edits this)
scripts/collect_bluesky.py          Bluesky public search, walks back by date
scripts/collect_youtube.py          YouTube Data API v3 comments
src/live_update.py                  daily count, sample and Gemini labelling
src/build_monitor.py                builds docs/index.html (main page) from src/monitor_template.html
src/export_dashboard.py             builds docs/technical.html or docs/archive.html from src/dashboard_template.html
src/events.py                       event detection, AI explanations, news matching
src/build_method_page.py            builds docs/method.html
src/brand_requests.py               AI proposal and approval for new companies
data/live/                          sampled, labelled live posts, daily counts, label cache, status
data/archive/reddit/                the Reddit archive (2025 to 2026)
data/sentiment/                     Reddit evaluation sample and results, AI text cache
.github/workflows/daily-update.yml  daily run
.github/workflows/add-company.yml   Add a company: propose, then apply on /approve
app.py                              Streamlit app (archived earlier version, not updated)
```

The older Reddit scripts (`scripts/hard_scrape_*.py`, `src/prepare_data.py`, `src/sentiment_hybrid.py`) built the archive and are kept for reference.

## Licence

MIT. See [LICENSE](LICENSE).
