"""Handle "Add a company" requests (run by .github/workflows/add-company.yml).

    python -I src/brand_requests.py propose --name "Duolingo" --notes "the language app" --out proposal.md
    python -I src/brand_requests.py apply --proposal proposal.json

propose  Asks Gemini for search terms (Bluesky and YouTube) and words to exclude,
         tests the Bluesky terms on the last day of posts, and writes a GitHub
         comment (markdown) with the proposal as a JSON block, the number of
         posts found and a few example posts. Nothing is changed in the repo.
apply    Adds the approved proposal to config/brands.json (or updates the brand
         if it is already there).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from sentiment_hybrid import MODEL, get_api_key  # noqa: E402

CONFIG = ROOT / "config" / "brands.json"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 &+.'-]{0,39}$")

PROMPT = """You set up social listening for a brand-monitoring dashboard.
Company or product: {name}
Notes from the person asking: {notes}

Return:
- display_name: the usual short name of the company or product.
- bluesky_queries: 1 to 4 search phrases for Bluesky posts about it. Prefer the plain name;
  add a word only if the plain name is ambiguous (for example "nike shoes" rather than "nike").
- youtube_queries: 2 search phrases for recent YouTube videos where viewers would comment with
  opinions about it (for example "<name> review").
- exclude_terms: up to 5 lowercase words or phrases that mark posts about something else with
  the same name. Empty if the name is not ambiguous.
- reasoning: one sentence on the choices."""

SCHEMA = {"type": "OBJECT", "properties": {
    "display_name": {"type": "STRING"},
    "bluesky_queries": {"type": "ARRAY", "items": {"type": "STRING"}},
    "youtube_queries": {"type": "ARRAY", "items": {"type": "STRING"}},
    "exclude_terms": {"type": "ARRAY", "items": {"type": "STRING"}},
    "reasoning": {"type": "STRING"}},
    "required": ["display_name", "bluesky_queries", "youtube_queries", "exclude_terms", "reasoning"]}


def clean_name(name: str) -> str:
    name = re.sub(r"\s+", " ", name).strip()
    if not NAME_RE.match(name):
        raise SystemExit("The company name must be 1 to 40 letters, digits, spaces or & + . ' -")
    return name


def ask_gemini(name: str, notes: str) -> dict:
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=get_api_key())
    resp = client.models.generate_content(
        model=MODEL, contents=PROMPT.format(name=name, notes=notes or "none"),
        config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=SCHEMA,
                                           temperature=0))
    p = json.loads(resp.text)
    return {
        "name": clean_name(p["display_name"] or name),
        "bluesky_queries": [q.strip().lower() for q in p["bluesky_queries"] if q.strip()][:4],
        "youtube_queries": [q.strip().lower() for q in p["youtube_queries"] if q.strip()][:2],
        "exclude_terms": [t.strip().lower() for t in p["exclude_terms"] if t.strip()][:5],
        "_reasoning": p["reasoning"],
    }


def test_bluesky(prop: dict) -> tuple[int, list[str]]:
    import requests
    from collect_bluesky import collect_query, excluded
    s = requests.Session()
    s.headers["User-Agent"] = "social-listening-dashboard/1.0 (research project)"
    rows = []
    for q in prop["bluesky_queries"]:
        rows += collect_query(q, days=1, max_pages=10, pause=1.0, session=s)
    seen, texts = set(), []
    for r in rows:
        if r["id"] in seen or excluded(r["text"], prop["exclude_terms"]):
            continue
        seen.add(r["id"])
        texts.append(r["text"])
    return len(texts), texts


def cmd_propose(a: argparse.Namespace) -> None:
    name = clean_name(a.name)
    prop = ask_gemini(name, a.notes)
    n, texts = test_bluesky(prop)
    reasoning = prop.pop("_reasoning")
    examples = "\n".join(f"> {t[:200].replace(chr(10), ' ')}\n" for t in texts[:5]) or "> (none found)\n"
    existing = [b["name"].lower() for b in json.loads(CONFIG.read_text(encoding="utf-8"))["brands"]]
    note = "\n**Note:** this company is already on the dashboard; approving will replace its search terms.\n" \
        if prop["name"].lower() in existing else ""
    volume = ("Plenty for daily figures." if n >= 200 else
              "Enough, though daily figures will be noisy; weekly views will be steadier." if n >= 50 else
              "Very few. The dashboard will be thin for this company; consider other search terms.")
    md = f"""### Proposal for **{prop['name']}**

{reasoning}

```json
{json.dumps(prop, indent=2, ensure_ascii=False)}
```

**Test on Bluesky, last 24 hours:** {n:,} posts found. {volume}
{note}
Examples (before the AI's opinion filter):

{examples}
**For the dashboard owner:** comment `/approve` to add it. Approvals from anyone else are ignored.
**To change it:** copy the JSON block above into a new comment, edit it, and include `/approve` in that comment.
**To cancel:** close this issue.
"""
    Path(a.out).write_text(md, encoding="utf-8")
    print(f"Proposal for {prop['name']}: {n} Bluesky posts in 24 hours -> {a.out}")


def cmd_apply(a: argparse.Namespace) -> None:
    prop = json.loads(Path(a.proposal).read_text(encoding="utf-8"))
    entry = {
        "name": clean_name(prop["name"]),
        "bluesky_queries": [str(q).strip().lower() for q in prop.get("bluesky_queries", []) if str(q).strip()][:4],
        "youtube_queries": [str(q).strip().lower() for q in prop.get("youtube_queries", []) if str(q).strip()][:2],
        "exclude_terms": [str(t).strip().lower() for t in prop.get("exclude_terms", []) if str(t).strip()][:5],
    }
    if not entry["bluesky_queries"] and not entry["youtube_queries"]:
        raise SystemExit("The proposal has no search terms.")
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    cfg["brands"] = [b for b in cfg["brands"] if b["name"].lower() != entry["name"].lower()] + [entry]
    CONFIG.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(entry["name"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("propose")
    p.add_argument("--name", required=True)
    p.add_argument("--notes", default="")
    p.add_argument("--out", default="proposal.md")
    q = sub.add_parser("apply")
    q.add_argument("--proposal", required=True, help="JSON file with the approved proposal")
    a = ap.parse_args()
    {"propose": cmd_propose, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    main()
