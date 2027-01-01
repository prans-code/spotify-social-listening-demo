"""Fast checks of the rules that matter most. No network and no AI.

    python -m pytest -q
"""
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from check_health import problems  # noqa: E402
from live_update import without_youtube_text  # noqa: E402
from prepare_data import mask_identifiers  # noqa: E402


@pytest.mark.parametrize("text, hidden", [
    ("write to sam@example.com", "sam@example.com"),
    ("thanks @sam.example", "sam.example"),
    ("call +880 1712-345678 now", "345678"),
    ("call 01712345678 now", "01712345678"),
    ("call (555) 123-4567 now", "4567"),
])
def test_personal_details_are_masked(text, hidden):
    assert hidden not in mask_identifiers(text)


@pytest.mark.parametrize("text", [
    "I listened for 123456 minutes in 2026", "on 2026-12-03 at 10:30", "from 2024-2025 and 2025-2026",
    "https://example.com/watch/0123456789", "$1,299.99 a year, up 10.5%",
])
def test_ordinary_numbers_are_kept(text):
    assert mask_identifiers(text) == text


def test_saved_files_hold_no_youtube_wording():
    files = list((ROOT / "data" / "live").glob("*/posts.csv"))
    assert files
    for f in files:
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        assert (d.loc[d["platform"] == "youtube", "text"] == "").all(), f
        assert (d.loc[d["platform"] == "bluesky", "text"] != "").any(), f


COUNTS = pd.DataFrame([("A", "2027-01-01", "bluesky", 9), ("A", "2026-12-30", "youtube", 2)],
                      columns=["brand", "created_date", "platform", "posts"])


def test_healthy_data_raises_no_alarm():
    assert problems(COUNTS, {"A": 5}, ["A"], date(2027, 1, 2)) == []


def test_alarm_when_collecting_or_labelling_stops():
    assert len(problems(COUNTS, {"A": 5}, ["A"], date(2027, 1, 20))) == 2
    assert "waiting" in problems(COUNTS, {"A": 5000}, ["A"], date(2027, 1, 2))[0]
    assert "ever" in problems(COUNTS, {}, ["B"], date(2027, 1, 2))[0]
