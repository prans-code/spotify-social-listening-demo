# Handover

What this project is, how it fits together and what to watch for. Last updated 29 December 2026.

## In one paragraph

The Public Sentiment Monitor collects public Bluesky posts and YouTube comments about a few topics, has Gemini label a daily sample, and rebuilds a set of static pages. It runs by itself twice a day on GitHub Actions, at no cost. The [README](README.md) holds the method, the limits and the commands.

## How a day's update flows

| Step | Script | Writes |
|---|---|---|
| Collect | `scripts/collect_bluesky.py`, `scripts/collect_youtube.py` | `data/raw/`, which is never committed |
| Count, sample, label | `src/live_update.py` | `data/live/` |
| Find and explain events | `src/events.py` | `data/live/events.json` |
| Build the technical view | `src/export_dashboard.py` | `docs/technical.html` |
| Build the main page | `src/build_monitor.py` | `docs/index.html` |
| Build the method page | `src/build_method_page.py` | `docs/method.html` |

The topics and their search terms are in `config/brands.json`. `docs/api/live.js` is a small Vercel function behind the "Right now on Bluesky" panel and works only on Vercel.

## What runs by itself

- **05:17 and 17:47 UTC every day:** `.github/workflows/daily-update.yml`. The second run labels what Gemini was too busy for in the first.
- **When someone suggests a topic:** `.github/workflows/add-company.yml` replies with proposed search terms. Nothing is added until the repository owner comments `/approve`.
- **Publishing:** Vercel and GitHub Pages both publish `docs/` from `main`, so anything merged goes live.

Both jobs commit to `main`, so pull before you push.

## Keys

`GEMINI_API_KEY`, `YOUTUBE_API_KEY` and the optional `GUARDIAN_API_KEY` are repository secrets. No key belongs in the code.

## Making a change

- **To a page:** edit the template or builder in `src/`, never the file in `docs/`. The next run overwrites `docs/`. The templates are `monitor_template.html` (main page), `technical_template.html` (technical view) and `dashboard_template.html` (Reddit archive).
- **To a topic's search terms:** edit `config/brands.json`.
- **To check a page without using Gemini:** run `build_monitor.py` or `export_dashboard.py` with `--no-ai`. The method page's builder uses no AI.

## Rules to keep

- No usernames, handles or author IDs are stored, and post text is masked before it is sent to Gemini.
- Labels are always described as made by AI, not as a human standard.
- Stay on the free tiers. All topics share one Gemini quota, so about 15 to 20 is the limit.

## Is it healthy?

Open `data/live/status.json`. `updated_utc` should be less than a day old. A few `pending` posts are normal, because they wait for the next run. A number that grows every day means the Gemini quota is too small. The collecting steps are allowed to fail without stopping the run, so a green run does not prove that new posts arrived.

## Known limits and open items

- Suggested topics wait as open issues until the owner approves or closes them. "Uber Bangladesh" ([#7](https://github.com/prans-code/spotify-social-listening-demo/issues/7)) is waiting; its test search found 0 posts.
- `data/live/` keeps about 90 days of posts. Older ones are dropped.
- `app.py` and `requirements.txt` belong to an earlier version and are not updated. The Reddit scripts are kept for reference only: Reddit now refuses those requests.
- There are no automatic tests.
