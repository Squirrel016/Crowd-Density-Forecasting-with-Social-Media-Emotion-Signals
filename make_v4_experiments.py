"""
Set up "Event Model v4/": the same experiments as v3, but with the CORRECTED crowd
timestamps (preprocess_new_data.py fix of 2026-12-02: rows used to be 24 h late).

Only scheme A for now (A_all, A_exact). Each folder gets
  - the unchanged 24h-ahead model code from "Event Model 24h/*.py" (same as v3)
  - processed_data.csv  Shin-Yokohama (0) + Kaihin-Makuhari (1),
                        2026-07-01 00:00 .. 2026-10-31 23:00 (corrected timestamps)
  - emotion_features.csv copied from the matching v3 folder (tweet times were
    always correct, so these are unchanged)

Usage (after running preprocess_new_data.py):  python make_v4_experiments.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
SRC_CODE = ROOT / "Event Model 24h"
V3 = ROOT / "Event Model v3"
V4 = ROOT / "Event Model v4"
FULL_TABLE = ROOT / "new_data_processed.csv"
MAPPING = ROOT / "station_mapping.csv"
STUDY_START = pd.Timestamp("2026-07-01 00:00")
STUDY_END = pd.Timestamp("2026-11-01 00:00")  # exclusive
EVENT_STATIONS = {"新横浜駅周辺": 0, "海浜幕張駅周辺": 1}
VARIANTS = ["A_all", "A_exact"]


def main() -> None:
    mapping = pd.read_csv(MAPPING)
    name_to_id = dict(zip(mapping["station_jp"], mapping["station_name"]))
    recode = {name_to_id[n]: new for n, new in EVENT_STATIONS.items()}
    df = pd.read_csv(FULL_TABLE, parse_dates=["datetime"])
    sub = df[df["station_name"].isin(recode) & (df["datetime"] >= STUDY_START) & (df["datetime"] < STUDY_END)].copy()
    sub["station_name"] = sub["station_name"].map(recode)
    sub = sub.sort_values(["station_name", "datetime"]).reset_index(drop=True)
    print(f"crowd subset: {len(sub)} rows, {sub.datetime.min()} .. {sub.datetime.max()}, "
          f"per station {sub.station_name.value_counts().sort_index().to_dict()}")
    for v in VARIANTS:
        dst = V4 / v
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted(SRC_CODE.glob("*.py")):
            shutil.copy2(f, dst / f.name)
        sub.to_csv(dst / "processed_data.csv", index=False, encoding="utf-8-sig")
        shutil.copy2(V3 / v / "emotion_features.csv", dst / "emotion_features.csv")
        print(f"  {dst.relative_to(ROOT)}: code + processed_data.csv + emotion_features.csv")
    shutil.copy2(V3 / "summarize_v3.py", V4 / "summarize_v4.py")


if __name__ == "__main__":
    main()
