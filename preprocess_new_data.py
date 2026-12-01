"""
Preprocess the new per-station-day crowd files in new_data/ into a single
hourly table compatible with the modeling pipeline.

Each source file "<station>　<M>月<D>日10時−11時.csv" is named after the time the
data was DOWNLOADED (D, 10-11h) and holds the 24 hours that END there, i.e. it runs
from (D-1) 11:00 to D 10:00:
    hour_label 11..23  -> date D-1,   11:00..23:00
    hour_label 24      -> date D,     00:00
    hour_label 1..10   -> date D,     01:00..10:00

Correction 2026-12-02: earlier versions mapped the file to D 11:00 .. (D+1) 10:00,
which put every row exactly 24 h too late. Both mappings are continuous across
consecutive files, so the continuity check could not catch it. The data owner
confirmed the "download time = end of window" meaning, and the official venue
calendars agree (ZOZO Marine night games show up on the game day only with this
mapping; with the old one they appeared the day after).

Output: new_data_processed.csv with the same schema as the baseline's
processed_data.csv (datetime, station_name[int], population, hour_of_day,
day_of_week, is_fake, was_missing), plus station_mapping.csv for readability.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).parent
# Raw folder was renamed new_data -> new_crowd_data (2026-12); accept either.
SRC_DIR = next(
    (p for p in (PROJECT_DIR / "new_crowd_data", PROJECT_DIR / "new_data") if p.is_dir()),
    PROJECT_DIR / "new_crowd_data",
)
OUT_PATH = PROJECT_DIR / "new_data_processed.csv"
MAPPING_PATH = PROJECT_DIR / "station_mapping.csv"

YEAR = 2026  # filenames carry no year; affects day_of_week. Change if wrong.

FNAME_RE = re.compile(r"^(.+?)\s*(\d+)月(\d+)日")
HOUR_RE = re.compile(r"(\d+)")


def parse_hour(label: str) -> int:
    return int(HOUR_RE.search(label).group(1))


def row_datetime(base: date, hour: int) -> pd.Timestamp:
    """Map an in-file hour label to its real timestamp (see module docstring).

    `base` is the date in the file name (download day D).
    """
    if 11 <= hour <= 23:  # previous day, 11:00..23:00
        return pd.Timestamp(base - timedelta(days=1)) + pd.Timedelta(hours=hour)
    # hour == 24 -> D 00:00; hours 1..10 -> D 01:00..10:00
    offset = 0 if hour == 24 else hour
    return pd.Timestamp(base) + pd.Timedelta(hours=offset)


def load_all() -> pd.DataFrame:
    records: list[dict] = []
    for path in sorted(SRC_DIR.glob("*.csv")):
        m = FNAME_RE.match(path.name)
        if not m:
            print(f"  skip unparsable name: {path.name}")
            continue
        station = m.group(1).strip()
        base = date(YEAR, int(m.group(2)), int(m.group(3)))
        df = pd.read_csv(path, encoding="utf-8-sig")
        for _, r in df.iterrows():
            records.append(
                {
                    "station_jp": station,
                    "datetime": row_datetime(base, parse_hour(r["hour_label"])),
                    "population": float(r["people_est"]),
                }
            )
    return pd.DataFrame.from_records(records)


def check_gaps(df: pd.DataFrame) -> None:
    print("\nContinuity check (per station):")
    for st, g in df.groupby("station_jp"):
        times = pd.DatetimeIndex(sorted(g["datetime"]))
        full = pd.date_range(times.min(), times.max(), freq="h")
        missing = len(full) - len(times.unique())
        dup = len(times) - len(times.unique())
        flag = "OK" if missing == 0 and dup == 0 else f"GAPS={missing} DUP={dup}"
        print(f"  {st:14s} {times.min()} -> {times.max()}  rows={len(g):5d}  {flag}")


def surge_report(df: pd.DataFrame) -> None:
    """Per station, list the days whose peak most exceeds the typical peak."""
    df = df.copy()
    df["date"] = df["datetime"].dt.date
    print("\n" + "=" * 70)
    print("SURGE DAYS (daily peak vs station's median daily peak)")
    print("=" * 70)
    for st, g in df.groupby("station_jp"):
        daily_peak = g.groupby("date")["population"].max()
        med = daily_peak.median()
        top = daily_peak.sort_values(ascending=False).head(5)
        print(f"\n{st}  (median daily peak={med:.0f})")
        for d, v in top.items():
            print(f"    {d}  peak={v:7.0f}  ({v / med:.2f}x median)  {pd.Timestamp(d):%a}")


def main() -> None:
    print(f"Loading from {SRC_DIR}  (assumed year={YEAR})")
    df = load_all()
    print(f"Loaded {len(df)} hourly rows across {df['station_jp'].nunique()} stations")

    df = df.drop_duplicates(subset=["station_jp", "datetime"])
    df = df.sort_values(["station_jp", "datetime"]).reset_index(drop=True)

    check_gaps(df)

    # Encode station -> int (alphabetical by Japanese name, stable & documented).
    stations = sorted(df["station_jp"].unique())
    code = {s: i for i, s in enumerate(stations)}
    df["station_name"] = df["station_jp"].map(code)

    df["hour_of_day"] = df["datetime"].dt.hour
    df["day_of_week"] = df["datetime"].dt.dayofweek
    # Data is complete (no NaN / no missing hours) -> both flags are 0.
    df["is_fake"] = 0
    df["was_missing"] = 0

    out = df[
        [
            "datetime",
            "station_name",
            "population",
            "hour_of_day",
            "day_of_week",
            "is_fake",
            "was_missing",
        ]
    ]
    out.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

    mapping = pd.DataFrame(
        {"station_name": list(code.values()), "station_jp": list(code.keys())}
    ).sort_values("station_name")
    mapping.to_csv(MAPPING_PATH, index=False, encoding="utf-8-sig")

    print(f"\nSaved {len(out)} rows -> {OUT_PATH}")
    print(f"Saved station mapping -> {MAPPING_PATH}")
    print("\nStation encoding:")
    for sid, s in enumerate(stations):
        print(f"  {sid:2d} = {s}")

    surge_report(df)


if __name__ == "__main__":
    main()
