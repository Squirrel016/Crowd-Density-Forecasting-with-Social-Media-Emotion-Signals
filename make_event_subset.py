"""
Build each Event Model folder's `processed_data.csv` from the full
`new_data_processed.csv` (produced by preprocess_new_data.py).

The Event Models train jointly on the two event-venue stations and expect them
re-encoded to ids 0/1 (0 = Shin-Yokohama, 1 = Kaihin-Makuhari) so the emotion
feature table (station_id 0/1) aligns. This script is the missing link between
the full 14-station table and those 2-station per-folder inputs, so the two
processed CSVs can stay out of git and be regenerated on a fresh clone:

    1. python preprocess_new_data.py      # new_data/ -> new_data_processed.csv (+ station_mapping.csv)
    2. python make_event_subset.py        # -> processed_data.csv in each Event Model folder

Stations are matched by Japanese name via station_mapping.csv (robust to any
change in the alphabetical id assignment), not by hard-coded integer ids.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).parent
FULL_TABLE = PROJECT_DIR / "new_data_processed.csv"
MAPPING = PROJECT_DIR / "station_mapping.csv"

# Japanese station name (as in station_mapping.csv) -> re-encoded id for the Event Models.
EVENT_STATIONS = {
    "新横浜駅周辺": 0,   # Shin-Yokohama  (Yokohama Arena)
    "海浜幕張駅周辺": 1,  # Kaihin-Makuhari (Makuhari Messe / ZOZO)
}

# Folders whose dataset.py reads a 2-station processed_data.csv.
TARGET_FOLDERS = [
    "Event Model",
    "Event Model 24h",
    "Event Model 24h venue",
    "Event Model 24h filtered",
]


def main() -> None:
    if not FULL_TABLE.exists():
        raise SystemExit(f"Missing {FULL_TABLE.name}. Run preprocess_new_data.py first.")
    if not MAPPING.exists():
        raise SystemExit(f"Missing {MAPPING.name}. Run preprocess_new_data.py first.")

    mapping = pd.read_csv(MAPPING)
    name_to_fullid = dict(zip(mapping["station_jp"], mapping["station_name"]))

    missing = [n for n in EVENT_STATIONS if n not in name_to_fullid]
    if missing:
        raise SystemExit(f"Station(s) not found in {MAPPING.name}: {missing}")

    # full-table id -> re-encoded Event id
    recode = {name_to_fullid[n]: new_id for n, new_id in EVENT_STATIONS.items()}

    df = pd.read_csv(FULL_TABLE)
    sub = df[df["station_name"].isin(recode)].copy()
    sub["station_name"] = sub["station_name"].map(recode)
    sub = sub.sort_values(["station_name", "datetime"]).reset_index(drop=True)

    print(f"Subset: {len(sub)} rows, stations {sorted(sub['station_name'].unique())}")
    for name, new_id in EVENT_STATIONS.items():
        n = int((sub["station_name"] == new_id).sum())
        print(f"  id {new_id} = {name}: {n} rows")

    for folder in TARGET_FOLDERS:
        out = PROJECT_DIR / folder / "processed_data.csv"
        if not out.parent.exists():
            print(f"  skip (no folder): {folder}")
            continue
        sub.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"  wrote -> {out}")


if __name__ == "__main__":
    main()
