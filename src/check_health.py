"""Fail loudly when collecting or labelling has quietly stopped.

The collecting steps of the daily job may fail without stopping it, so a green
run does not prove that new posts arrived. This runs last, after the pages are
saved. When it fails, GitHub marks the run red and emails the owner.

    python -I src/check_health.py
"""
from __future__ import annotations

import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAX_GAP_DAYS = {"bluesky": 2, "youtube": 5}   # YouTube comments depend on new videos, so they come less often
MAX_PENDING = 600                             # about one day of samples for three topics


def problems(counts: pd.DataFrame, pending: dict[str, int], names: list[str], today: date) -> list[str]:
    out = []
    for platform, gap in MAX_GAP_DAYS.items():
        rows = counts[counts["platform"] == platform]
        for name in names:
            last = rows.loc[rows["brand"] == name, "created_date"].max()
            if pd.isna(last):
                if platform == "bluesky":   # some topics have no YouTube comments at all
                    out.append(f"{name}: no Bluesky posts were ever collected")
            elif date.fromisoformat(last) < today - timedelta(days=gap):
                out.append(f"{name}: the newest {platform} posts are from {last}")
    if sum(pending.values()) > MAX_PENDING:
        out.append(f"{sum(pending.values())} posts are waiting for an AI label")
    return out


def main() -> None:
    names = [b["name"] for b in json.loads((ROOT / "config" / "brands.json").read_text(encoding="utf-8"))["brands"]]
    status = json.loads((ROOT / "data" / "live" / "status.json").read_text(encoding="utf-8"))
    found = problems(pd.read_csv(ROOT / "data" / "live" / "counts.csv"),
                     {n: b["pending"] for n, b in status["brands"].items()}, names, datetime.now(timezone.utc).date())
    for p in found:
        print("PROBLEM:", p)
    if found:
        sys.exit(1)
    print("Healthy: new posts are arriving and labels are up to date.")


if __name__ == "__main__":
    main()
