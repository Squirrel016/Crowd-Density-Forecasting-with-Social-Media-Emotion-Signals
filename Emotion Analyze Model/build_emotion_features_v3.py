"""
Hourly emotion features for the v3 collection, one collection scheme at a time.

Same aggregation as build_emotion_features_event.py (so results stay comparable):
  - causal 24h rolling window, tweet-weighted mean of each score
  - writer_* emotions clipped to [0,3] and scaled to [0,1]; emo_pos = P(positive)
  - per-station volume: log1p(rolling count) / log1p(station p95), clipped to [0,1]
  - emo_has = 1 if the window holds any tweet
Differences:
  - inputs are the per-batch score files Data/scores_<station>_<scheme>.csv
  - optional --exact keeps only tweets whose text contains the exact keyword
    (exact_match flag from Social Media Data/clean_v3.py)
  - station ids re-encoded for the 2-station Event Models: 0 = Shin-Yokohama
    (full-table id 8), 1 = Kaihin-Makuhari (id 11)
  - fixed hourly grid 2026-06-30 00:00 .. 2026-10-31 23:00 for both stations, so
    every crowd hour has a feature row and quiet hours count as zero tweets

Known caveat kept for comparability with earlier runs: the p95 used to scale
emo_volume is computed over the whole period (including test months).

Usage:
  python build_emotion_features_v3.py --scheme A --out "<folder>/emotion_features.csv"
  python build_emotion_features_v3.py --scheme A --exact --out ...
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "Data"
ROLLING_HOURS = 24
GRID_START = pd.Timestamp("2026-06-30 00:00")
GRID_END = pd.Timestamp("2026-10-31 23:00")
STATIONS = [("shinyokohama", 0), ("kaihinmakuhari", 1)]

WRITER_COLS = [
    "writer_joy", "writer_sadness", "writer_anticipation", "writer_surprise",
    "writer_anger", "writer_fear", "writer_disgust", "writer_trust",
]
EMO8_OUT = [f"emo_{c.removeprefix('writer_')}" for c in WRITER_COLS]
NEUTRAL = {"emo_pos": 0.5, **{c: 0.0 for c in EMO8_OUT}}


def station_features(scores: pd.DataFrame, name: str, sid: int) -> pd.DataFrame:
    ts = pd.to_datetime(scores["created_at_jst"], utc=True).dt.tz_convert("Asia/Tokyo")
    scores = scores.assign(slot=ts.dt.floor("h").dt.tz_localize(None))
    scores = scores[(scores.slot >= GRID_START) & (scores.slot <= GRID_END)]
    for wcol, ocol in zip(WRITER_COLS, EMO8_OUT):
        scores[ocol] = scores[wcol].clip(0.0, 3.0) / 3.0
    scores["emo_pos"] = scores["positive_prob"]
    value_cols = ["emo_pos"] + EMO8_OUT

    slots = pd.date_range(GRID_START, GRID_END, freq="h")
    hourly_sum = scores.groupby("slot")[value_cols].sum().reindex(slots, fill_value=0.0)
    hourly_cnt = scores.groupby("slot").size().reindex(slots, fill_value=0)
    roll_sum = hourly_sum.rolling(ROLLING_HOURS, min_periods=1).sum()
    roll_cnt = hourly_cnt.rolling(ROLLING_HOURS, min_periods=1).sum()

    feats = roll_sum.div(roll_cnt, axis=0)
    empty = int(feats["emo_pos"].isna().sum())
    feats = feats.ffill().fillna(NEUTRAL)
    p95 = max(np.percentile(roll_cnt, 95), 1.0)
    feats["emo_volume"] = np.clip(np.log1p(roll_cnt.to_numpy()) / np.log1p(p95), 0.0, 1.0)
    feats["emo_has"] = (roll_cnt.to_numpy() > 0).astype(float)
    feats.insert(0, "roll_tweet_count", roll_cnt.to_numpy().astype(int))
    feats.insert(0, "station_name", name)
    feats.insert(0, "station_id", sid)
    feats.index.name = "datetime"
    print(f"  {sid}={name:15s} tweets={len(scores):6d} empty-window hours={empty:4d} "
          f"roll_cnt p50/p95/max={int(np.median(roll_cnt))}/{int(p95)}/{int(roll_cnt.max())}")
    return feats.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", required=True, choices=["A"], help="B and C are archived (Archive/2026 Old Tweets and Emotion Scores)")
    ap.add_argument("--exact", action="store_true", help="keep only exact keyword matches")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    frames = []
    for name, sid in STATIONS:
        df = pd.read_csv(DATA_DIR / f"scores_{name}_{args.scheme}.csv")
        df = df.dropna(subset=["positive_prob"])
        if args.exact:
            df = df[df["exact_match"].astype(str).str.lower() == "true"]
        frames.append(station_features(df.copy(), name, sid))
    out = pd.concat(frames, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"scheme {args.scheme}{' exact' if args.exact else ''}: {len(out)} rows -> {args.out}")


if __name__ == "__main__":
    main()
