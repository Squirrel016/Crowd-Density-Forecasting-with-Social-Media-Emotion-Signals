"""
Batch-collect Japanese tweets for the 4 crowd-forecast stations via Apify.

Runs one Apify actor call per (station, day) so the time axis is evenly
covered — a single wide-range query clusters on the newest days and leaves
most of November empty.

Setup:
    pip install apify-client pandas
    set APIFY_TOKEN=<your token>        # PowerShell:  $env:APIFY_TOKEN="..."

Run:
    python collect_tweets.py

Output:
    raw/<station>_<YYYY-MM-DD>.json     one file per station-day (resumable)
    tweets_all.csv                      combined, deduplicated, JST timestamps
"""

from __future__ import annotations

import json
import os
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from apify_client import ApifyClient

# --------------------------------------------------------------------------- #
# Config — edit these
# --------------------------------------------------------------------------- #
APIFY_TOKEN = os.environ.get("APIFY_TOKEN", "")  # or hard-code your token here
ACTOR_ID = "apidojo/tweet-scraper"

# station_name (matches Baseline Model station ids) -> Japanese search keyword.
# Add synonyms with OR to raise recall, e.g. "渋谷 OR 渋谷駅 OR スクランブル交差点".
STATION_KEYWORDS: dict[str, str] = {
    "ikebukuro": "池袋",
    "nihonbashi": "日本橋",
    "shibuya": "渋谷",
    "shinjuku": "新宿",
}
# station_name -> id, must match preprocess.py's LabelEncoder (alphabetical).
STATION_IDS = {"ikebukuro": 0, "nihonbashi": 1, "shibuya": 2, "shinjuku": 3}

# One day of buffer on each side of the crowd data (2024-11-14 .. 2024-12-16).
START_DATE = date(2024, 11, 13)
END_DATE = date(2024, 12, 17)  # inclusive — a slice is collected for this day too

MAX_ITEMS_PER_DAY = 400  # per (station, day); ~ $0.40 / 1000 tweets

PROJECT_DIR = Path(__file__).parent
RAW_DIR = PROJECT_DIR / "raw"
COMBINED_CSV = PROJECT_DIR / "tweets_all.csv"

TWITTER_TS_FORMAT = "%a %b %d %H:%M:%S %z %Y"  # e.g. "Mon Dec 16 23:59:30 +0000 2024"


# --------------------------------------------------------------------------- #
# Collection
# --------------------------------------------------------------------------- #
def daterange(start: date, end: date):
    """Yield each date from start to end inclusive."""
    day = start
    while day <= end:
        yield day
        day += timedelta(days=1)


def build_input(keyword: str, day: date) -> dict:
    next_day = day + timedelta(days=1)  # until: is exclusive
    query = f"{keyword} lang:ja since:{day:%Y-%m-%d} until:{next_day:%Y-%m-%d}"
    return {
        "searchTerms": [query],
        "sort": "Latest",
        "tweetLanguage": "ja",
        "maxItems": MAX_ITEMS_PER_DAY,
        "includeSearchTerms": True,
    }


def collect(client: ApifyClient) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [(s, d) for s in STATION_KEYWORDS for d in daterange(START_DATE, END_DATE)]
    total = len(tasks)

    for i, (station, day) in enumerate(tasks, start=1):
        out_path = RAW_DIR / f"{station}_{day:%Y-%m-%d}.json"
        if out_path.exists():
            print(f"[{i}/{total}] skip {out_path.name} (already collected)")
            continue

        run_input = build_input(STATION_KEYWORDS[station], day)
        print(f"[{i}/{total}] {station} {day:%Y-%m-%d} ...", end=" ", flush=True)
        run = client.actor(ACTOR_ID).call(run_input=run_input)
        items = list(client.dataset(run["defaultDatasetId"]).iterate_items())
        out_path.write_text(
            json.dumps(items, ensure_ascii=False), encoding="utf-8"
        )
        print(f"{len(items)} tweets")
        time.sleep(1)  # be polite between runs


# --------------------------------------------------------------------------- #
# Combine raw station-day files into one tidy CSV
# --------------------------------------------------------------------------- #
def combine() -> None:
    rows: list[dict] = []
    for path in sorted(RAW_DIR.glob("*.json")):
        station = path.stem.rsplit("_", 1)[0]
        items = json.loads(path.read_text(encoding="utf-8"))
        for d in items:
            rows.append(
                {
                    "station_name": station,
                    "station_id": STATION_IDS[station],
                    "tweet_id": d.get("id"),
                    "created_at_raw": d.get("createdAt"),
                    "text": d.get("fullText") or d.get("text"),
                    "lang": d.get("lang"),
                    "like_count": d.get("likeCount"),
                    "retweet_count": d.get("retweetCount"),
                    "reply_count": d.get("replyCount"),
                    "quote_count": d.get("quoteCount"),
                    "view_count": d.get("viewCount"),
                    "url": d.get("url"),
                }
            )

    if not rows:
        print("No raw files found — run collection first.")
        return

    df = pd.DataFrame(rows)
    ts_utc = pd.to_datetime(df["created_at_raw"], format=TWITTER_TS_FORMAT, utc=True)
    df["created_at_jst"] = ts_utc.dt.tz_convert("Asia/Tokyo")
    df["date_jst"] = df["created_at_jst"].dt.date
    df["hour_jst"] = df["created_at_jst"].dt.hour

    # Same tweet can match multiple station keywords; keep it per station but
    # drop exact (station, tweet_id) duplicates from overlapping day slices.
    df = df.drop_duplicates(subset=["station_id", "tweet_id"])
    df = df.sort_values(["station_id", "created_at_jst"]).reset_index(drop=True)

    df.to_csv(COMBINED_CSV, index=False, encoding="utf-8-sig")
    print(f"\nCombined {len(df)} tweets -> {COMBINED_CSV}")
    print("\nTweets per station:")
    print(df["station_name"].value_counts().to_string())
    print("\nDaily coverage (min/median/max tweets per station-day):")
    per_day = df.groupby(["station_name", "date_jst"]).size()
    print(per_day.groupby("station_name").agg(["min", "median", "max"]).to_string())


def main() -> None:
    if not APIFY_TOKEN:
        raise SystemExit("Set APIFY_TOKEN env var (or hard-code it in the script).")
    client = ApifyClient(APIFY_TOKEN)
    collect(client)
    combine()


if __name__ == "__main__":
    main()
