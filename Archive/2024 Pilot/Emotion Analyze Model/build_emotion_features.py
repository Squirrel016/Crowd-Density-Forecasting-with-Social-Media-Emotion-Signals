"""
Step 2 of the emotion pipeline: aggregate per-tweet emotion scores into an
hourly (station, hour) feature table aligned to the crowd data's time axis.

Input:  Data/tweet_emotion_scores.csv   (from score_tweets.py)
Output: Data/emotion_features.csv       one row per (station, hour slot)

Feature design (pilot):
- emo_pos              tweet-weighted mean of P(positive) over a CAUSAL
                       rolling 6h window (backward-looking only -> no leakage)
- emo_joy .. emo_trust writer 8-emotion intensities, clipped to [0,3] and
                       scaled to [0,1], same causal rolling aggregation
- emo_volume           log1p(raw hourly tweet count) / log1p(500)  (buzz)
- emo_has              1 if the raw hour itself has >= 1 tweet else 0
Empty rolling windows are forward-filled (carry last known emotion state);
leading gaps get neutral values (pos=0.5, emotions=0).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).parent
SCORES_PATH = PROJECT_DIR / "Data" / "tweet_emotion_scores.csv"
OUTPUT_PATH = PROJECT_DIR / "Data" / "emotion_features.csv"

ROLLING_HOURS = 6
VOLUME_LOG_CAP = 500.0  # log1p normalizer; max observed hourly count ~260

WRITER_COLS = [
    "writer_joy",
    "writer_sadness",
    "writer_anticipation",
    "writer_surprise",
    "writer_anger",
    "writer_fear",
    "writer_disgust",
    "writer_trust",
]
EMO8_OUT = [f"emo_{c.removeprefix('writer_')}" for c in WRITER_COLS]

NEUTRAL = {"emo_pos": 0.5, **{c: 0.0 for c in EMO8_OUT}}


def main() -> None:
    df = pd.read_csv(SCORES_PATH)
    n_bad = df["positive_prob"].isna().sum()
    df = df.dropna(subset=["positive_prob"]).copy()
    print(f"Loaded {len(df)} scored tweets ({n_bad} unscored rows dropped)")

    ts = pd.to_datetime(df["created_at_jst"], utc=True).dt.tz_convert("Asia/Tokyo")
    df["slot"] = ts.dt.floor("h").dt.tz_localize(None)  # naive JST, matches crowd csv

    # per-tweet normalization: clip regression logits to [0,3], scale to [0,1]
    for wcol, ocol in zip(WRITER_COLS, EMO8_OUT):
        df[ocol] = df[wcol].clip(0.0, 3.0) / 3.0
    df["emo_pos"] = df["positive_prob"]

    value_cols = ["emo_pos"] + EMO8_OUT
    slots = pd.date_range(df["slot"].min(), df["slot"].max(), freq="h")

    frames: list[pd.DataFrame] = []
    for (sid, sname), g in df.groupby(["station_id", "station_name"]):
        hourly_sum = g.groupby("slot")[value_cols].sum().reindex(slots, fill_value=0.0)
        hourly_cnt = g.groupby("slot").size().reindex(slots, fill_value=0)

        roll_sum = hourly_sum.rolling(ROLLING_HOURS, min_periods=1).sum()
        roll_cnt = hourly_cnt.rolling(ROLLING_HOURS, min_periods=1).sum()

        feats = roll_sum.div(roll_cnt, axis=0)  # NaN where rolling window empty
        empty_windows = int(feats["emo_pos"].isna().sum())
        feats = feats.ffill()
        leading = int(feats["emo_pos"].isna().sum())
        feats = feats.fillna(NEUTRAL)

        feats["emo_volume"] = np.log1p(hourly_cnt.to_numpy()) / np.log1p(VOLUME_LOG_CAP)
        feats["emo_has"] = (hourly_cnt.to_numpy() > 0).astype(float)
        feats.insert(0, "tweet_count", hourly_cnt.to_numpy())
        feats.insert(0, "station_name", sname)
        feats.insert(0, "station_id", sid)
        feats.index.name = "datetime"
        frames.append(feats.reset_index())

        print(
            f"  {sname:12s} slots={len(feats)}  raw-empty={int((hourly_cnt == 0).sum()):4d} "
            f"({100 * (hourly_cnt == 0).mean():.0f}%)  6h-window-empty={empty_windows:3d} "
            f"({100 * empty_windows / len(feats):.0f}%)  leading-neutral={leading}"
        )

    out = pd.concat(frames, ignore_index=True)
    out.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(out)} rows -> {OUTPUT_PATH}")

    print("\nFeature summary (mean over all slots):")
    print(out[["emo_pos"] + EMO8_OUT + ["emo_volume", "emo_has"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
