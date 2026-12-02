"""
Aggregate per-tweet emotion scores into hourly social features for the EVENT
stations (sparse, event-driven). Differs from build_emotion_features.py:

- Causal rolling window of 24h (vs 6h) to accumulate enough tweets at sparse
  remote stations and to capture pre-event anticipation buzz.
- Volume normalized PER STATION (relative to that station's own level), so the
  feature means "unusually busy for this station" rather than absolute counts
  (海浜幕張 and 新横浜 differ ~4x in baseline volume).

Every feature is causal (window ends AT the slot, uses only past tweets), so the
target hour never sees its own or future tweets -> leakage-safe.

Input:  Data/tweet_emotion_scores_event.csv
Output: Data/emotion_features_event.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).parent
SCORES_PATH = PROJECT_DIR / "Data" / "tweet_emotion_scores_event.csv"
OUTPUT_PATH = PROJECT_DIR / "Data" / "emotion_features_event.csv"

ROLLING_HOURS = 24

WRITER_COLS = [
    "writer_joy", "writer_sadness", "writer_anticipation", "writer_surprise",
    "writer_anger", "writer_fear", "writer_disgust", "writer_trust",
]
EMO8_OUT = [f"emo_{c.removeprefix('writer_')}" for c in WRITER_COLS]
NEUTRAL = {"emo_pos": 0.5, **{c: 0.0 for c in EMO8_OUT}}


def main() -> None:
    df = pd.read_csv(SCORES_PATH)
    n_bad = df["positive_prob"].isna().sum()
    df = df.dropna(subset=["positive_prob"]).copy()
    print(f"Loaded {len(df)} scored tweets ({n_bad} unscored dropped)")

    ts = pd.to_datetime(df["created_at_jst"], utc=True).dt.tz_convert("Asia/Tokyo")
    df["slot"] = ts.dt.floor("h").dt.tz_localize(None)

    for wcol, ocol in zip(WRITER_COLS, EMO8_OUT):
        df[ocol] = df[wcol].clip(0.0, 3.0) / 3.0
    df["emo_pos"] = df["positive_prob"]
    value_cols = ["emo_pos"] + EMO8_OUT

    frames: list[pd.DataFrame] = []
    for (sid, sname), g in df.groupby(["station_id", "station_name"]):
        slots = pd.date_range(g["slot"].min(), g["slot"].max(), freq="h")
        hourly_sum = g.groupby("slot")[value_cols].sum().reindex(slots, fill_value=0.0)
        hourly_cnt = g.groupby("slot").size().reindex(slots, fill_value=0)

        roll_sum = hourly_sum.rolling(ROLLING_HOURS, min_periods=1).sum()
        roll_cnt = hourly_cnt.rolling(ROLLING_HOURS, min_periods=1).sum()

        feats = roll_sum.div(roll_cnt, axis=0)  # tweet-weighted mean over window
        empty = int(feats["emo_pos"].isna().sum())
        feats = feats.ffill().fillna(NEUTRAL)

        # per-station volume: log rolling count scaled by this station's p95
        p95 = max(np.percentile(roll_cnt, 95), 1.0)
        feats["emo_volume"] = np.clip(
            np.log1p(roll_cnt.to_numpy()) / np.log1p(p95), 0.0, 1.0
        )
        feats["emo_has"] = (roll_cnt.to_numpy() > 0).astype(float)
        feats.insert(0, "roll_tweet_count", roll_cnt.to_numpy().astype(int))
        feats.insert(0, "station_name", sname)
        feats.insert(0, "station_id", sid)
        feats.index.name = "datetime"
        frames.append(feats.reset_index())
        print(
            f"  station {sid} {sname:16s} slots={len(feats):4d} "
            f"empty-window={empty} roll_cnt p50/p95/max={int(np.median(roll_cnt))}/"
            f"{int(p95)}/{int(roll_cnt.max())}"
        )

    out = pd.concat(frames, ignore_index=True)
    out.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(out)} rows -> {OUTPUT_PATH}")
    print("\nFeature means:")
    print(out[["emo_pos"] + EMO8_OUT + ["emo_volume", "emo_has"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
