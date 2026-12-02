"""
Screen all stations for event-driven crowd surges (crowd data only, no tweets).

Uses the corrected hourly table new_data_processed.csv (2026-06-30 11:00 .. 11-30 10:00).
Full days 2026-07-01 .. 2026-11-29. For every station:
  hourly baseline = median population of the same day type (weekday / saturday /
                    sunday+holiday) x hour, over the whole period (descriptive screen,
                    not an evaluation, so no train/test split is needed here)
  hour ratio      = population / baseline, hours 7..23 only
  peak day        = >= K hours with ratio >= R  (main R=1.3, K=2; strict R=1.5, K=3)
Reported per station: base size, number of peak days, size of the largest surges
(extra people above baseline, and as a ratio), and how concentrated surges are.

Output: station_event_screen.csv (per station) and station_event_days.csv (per station-day).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
HOLIDAYS = {pd.Timestamp(d).date() for d in
            ["2026-07-20", "2026-08-11", "2026-09-21", "2026-09-22", "2026-09-23", "2026-10-12",
             "2026-11-03", "2026-11-23"]}
START, END = pd.Timestamp("2026-07-01"), pd.Timestamp("2026-11-30")  # full days, END exclusive
HOURS = range(7, 24)


def day_type(d) -> str:
    if d in HOLIDAYS or d.weekday() == 6:
        return "sunday_holiday"
    return "saturday" if d.weekday() == 5 else "weekday"


def main() -> None:
    df = pd.read_csv(ROOT / "new_data_processed.csv", parse_dates=["datetime"])
    names = pd.read_csv(ROOT / "station_mapping.csv").set_index("station_name")["station_jp"]
    df = df[(df.datetime >= START) & (df.datetime < END)].copy()
    df["station"] = df.station_name.map(names)
    df["date"] = df.datetime.dt.date
    df["hour"] = df.datetime.dt.hour
    df["day_type"] = df.date.map(day_type)
    base = df.groupby(["station", "day_type", "hour"]).population.median().rename("baseline")
    df = df.join(base, on=["station", "day_type", "hour"])
    df["ratio"] = df.population / df.baseline
    df["extra"] = df.population - df.baseline
    h = df[df.hour.isin(HOURS)]

    days = h.groupby(["station", "date"]).agg(
        n13=("ratio", lambda r: int((r >= 1.3).sum())), n15=("ratio", lambda r: int((r >= 1.5).sum())),
        max_ratio=("ratio", "max"), max_extra=("extra", "max"), day_peak=("population", "max")).reset_index()
    days["peak"] = days.n13 >= 2
    days["strict"] = days.n15 >= 3
    days.to_csv(ROOT / "station_event_days.csv", index=False, encoding="utf-8-sig")

    rows = []
    for st, g in days.groupby("station"):
        top = g.sort_values("max_extra", ascending=False).head(10)
        typical_peak = g.day_peak.median()
        rows.append({
            "station": st,
            "typical_daily_peak": int(typical_peak),
            "peak_days(1.3x,2h)": int(g.peak.sum()),
            "strict_days(1.5x,3h)": int(g.strict.sum()),
            "top10_mean_extra": int(top.max_extra.mean()),
            "top10_extra/typical_peak": round(top.max_extra.mean() / typical_peak, 2),
            "top10_mean_max_ratio": round(top.max_ratio.mean(), 2),
            "max_ratio": round(g.max_ratio.max(), 2),
        })
    out = pd.DataFrame(rows).sort_values("top10_extra/typical_peak", ascending=False)
    out.to_csv(ROOT / "station_event_screen.csv", index=False, encoding="utf-8-sig")
    print(f"days per station: {days.groupby('station').size().iloc[0]}  (hours {HOURS.start}-{HOURS.stop - 1})")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
