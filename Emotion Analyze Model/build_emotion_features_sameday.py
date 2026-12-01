"""
Same-day social-media features (replaces the 24h rolling mean of v3/v4).

For every station and hour t (grid 2026-06-30 00:00 .. 2026-10-31 23:00), using only
tweets created up to the END of hour t (slot = floor(created_at, 'h') <= t):

  service day      starts at 05:00 (first trains); hours 0-4 belong to the previous
                   service day, so late-night chatter stays with that evening
  emo_pos, emo_<8> mean over the tweets of the current service day so far
                   (writer emotions clipped to [0,3] and /3, as before; neutral fill
                   0.5 / 0 when the day has no tweet yet)
  emo_vol_day      log1p(tweets so far today)      / log1p(July max of the same quantity)
  emo_vol_3h       log1p(tweets in hours t-2..t)   / log1p(July max)
  emo_vol_1h       log1p(tweets in hour t)          / log1p(July max)
  emo_has          1 if the service day has any tweet so far

Volumes are NOT clipped (values above 1 are kept, so large events stay distinguishable
from medium ones). The scale uses July only, i.e. data before the first test month
(Aug), so no test-period information enters the features.

Usage:
  python build_emotion_features_sameday.py --scheme A --out "<folder>/emotion_features.csv"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "Data"
GRID_START = pd.Timestamp("2026-06-30 00:00")
GRID_END = pd.Timestamp("2026-10-31 23:00")
SCALE_END = pd.Timestamp("2026-08-01 00:00")  # July = before the first test fold
DAY_START_HOUR = 5
STATIONS = [("shinyokohama", 0), ("kaihinmakuhari", 1)]
WRITER_COLS = ["writer_joy", "writer_sadness", "writer_anticipation", "writer_surprise",
               "writer_anger", "writer_fear", "writer_disgust", "writer_trust"]
EMO8 = [f"emo_{c.removeprefix('writer_')}" for c in WRITER_COLS]
VALUE_COLS = ["emo_pos"] + EMO8
NEUTRAL = {"emo_pos": 0.5, **{c: 0.0 for c in EMO8}}


def station_features(scores: pd.DataFrame, name: str, sid: int) -> pd.DataFrame:
    ts = pd.to_datetime(scores["created_at_jst"], utc=True).dt.tz_convert("Asia/Tokyo")
    scores = scores.assign(slot=ts.dt.floor("h").dt.tz_localize(None))
    scores = scores[(scores.slot >= GRID_START) & (scores.slot <= GRID_END)].copy()
    for w, o in zip(WRITER_COLS, EMO8):
        scores[o] = scores[w].clip(0.0, 3.0) / 3.0
    scores["emo_pos"] = scores["positive_prob"]

    slots = pd.date_range(GRID_START, GRID_END, freq="h")
    hsum = scores.groupby("slot")[VALUE_COLS].sum().reindex(slots, fill_value=0.0)
    hcnt = scores.groupby("slot").size().reindex(slots, fill_value=0).astype(float)
    service_day = (slots - pd.Timedelta(hours=DAY_START_HOUR)).normalize()

    day_sum = hsum.groupby(service_day).cumsum()
    day_cnt = hcnt.groupby(service_day).cumsum()
    feats = day_sum.div(day_cnt.replace(0, np.nan), axis=0).fillna(NEUTRAL)
    cnt3 = hcnt.rolling(3, min_periods=1).sum()

    july = (slots >= pd.Timestamp("2026-07-01")) & (slots < SCALE_END)
    for col, raw in [("emo_vol_day", day_cnt), ("emo_vol_3h", cnt3), ("emo_vol_1h", hcnt)]:
        scale = np.log1p(max(raw[july].max(), 1.0))
        feats[col] = np.log1p(raw.to_numpy()) / scale
    feats["emo_has"] = (day_cnt.to_numpy() > 0).astype(float)
    feats.insert(0, "tweets_today", day_cnt.to_numpy().astype(int))
    feats.insert(0, "station_name", name)
    feats.insert(0, "station_id", sid)
    feats.index.name = "datetime"
    print(f"  {sid}={name:15s} tweets={len(scores):6d} | max over period: vol_day={feats.emo_vol_day.max():.2f} "
          f"vol_3h={feats.emo_vol_3h.max():.2f} vol_1h={feats.emo_vol_1h.max():.2f} (1.0 = July max)")
    return feats.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", required=True, choices=["A", "B", "C"])
    ap.add_argument("--exact", action="store_true")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    frames = []
    for name, sid in STATIONS:
        df = pd.read_csv(DATA_DIR / f"scores_{name}_{args.scheme}.csv").dropna(subset=["positive_prob"])
        if args.exact:
            df = df[df["exact_match"].astype(str).str.lower() == "true"]
        frames.append(station_features(df, name, sid))
    out = pd.concat(frames, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"scheme {args.scheme}{' exact' if args.exact else ''}: {len(out)} rows -> {args.out}")


if __name__ == "__main__":
    main()
