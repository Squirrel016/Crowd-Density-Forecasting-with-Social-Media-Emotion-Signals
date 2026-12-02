"""
Generate Apify tweet-scraper input JSONs for the 2026-07..10 collection.

Range: 2026-06-30 .. 2026-10-31 (124 daily slices = Jul-Oct, four whole months,
plus one lead-in day that feeds the causal 24h emotion window of 07-01).
Collected >= 30 days after the period ends, so every day is equally "old" and
the ~8-day recency bias of X search does not distort the last week.

One search term per day (since/until slicing). The actor only supports
day-level slicing (since_time/until_time are forbidden), and per-term depth is
> 565 tweets, so each day must stay under that ceiling. OR groups are always
parenthesised (unbracketed OR leaked tweets outside the day window in v1).

Schemes (same letters for both stations, so they are directly comparable):
  A  station : raw station keyword ("X駅"). Base for every OFFLINE filter.
  B  venue   : venue names incl. common abbreviations.
  C  event   : area name (no 駅) co-occurring with event-intent words.
               Identical word list for both stations.

Paste each file's content into Apify's tweet-scraper "JSON" input, export the
dataset as JSON and save it as Social Media Data/tweets_<same stem>.json
(e.g. input_shinyokohama_A_station.json -> tweets_shinyokohama_A_station.json).

Output: collection_v3/input_<station>_<scheme>.json
(schemes B and C are archived in Archive/2026 Old Tweets and Emotion Scores, with the original version of this script)
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

START = date(2026, 6, 30)
END = date(2026, 10, 31)  # last slice: since:10-31 until:11-01
OUT_DIR = Path(__file__).parent / "collection_v3"

EVENT_WORDS = (
    "(ライブ OR 公演 OR 参戦 OR 現地 OR 開演 OR 終演 OR 物販 OR グッズ OR 遠征 "
    "OR 試合 OR アリーナ OR スタジアム OR コンサート OR ツアー)"
)

BATCHES: dict[str, tuple[str, int]] = {
    # file stem: (query core, maxItems safety cap; billing is per tweet actually returned)
    "shinyokohama_A_station": ("新横浜駅", 40000),
    "kaihinmakuhari_A_station": ("海浜幕張駅", 15000),
}


def daily_terms(core: str) -> list[str]:
    terms, d = [], START
    while d <= END:
        terms.append(f"{core} lang:ja since:{d:%Y-%m-%d} until:{d + timedelta(days=1):%Y-%m-%d}")
        d += timedelta(days=1)
    return terms


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    for name, (core, cap) in BATCHES.items():
        cfg = {"includeSearchTerms": True, "maxItems": cap, "searchTerms": daily_terms(core)}
        path = OUT_DIR / f"input_{name}.json"
        path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{path.name}: {len(cfg['searchTerms'])} daily terms, maxItems={cap}")
        print(f"    first: {cfg['searchTerms'][0]}")
        print(f"    last : {cfg['searchTerms'][-1]}")


if __name__ == "__main__":
    main()
