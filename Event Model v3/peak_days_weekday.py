"""
Weekday-relative peak-day labels (evaluation only; no model is trained or changed).

For every day in each test month (walk-forward folds Aug / Sep / Oct 2026):
  daily peak   = max hourly population that day (same quantity as the old p80 rule)
  day type     = weekday | saturday | sunday_holiday  (national holidays count as Sunday)
  baseline     = median daily peak of the same station x day type, computed ONLY from
                 days before the fold's cut (= the model's training period)
  ratio        = daily peak / baseline
Thresholds: 1.5 (main), 1.3 and 2.0 (sensitivity). The old rule (peak >= p80 of the
test-period days) is kept as a column for comparison.

Output: peak_days_weekday.csv (one row per station x test day). Nothing else is written.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
CROWD = HERE / "A_all" / "processed_data.csv"  # identical in all six variant folders
FOLD_CUTS = ["2026-08-01", "2026-09-01", "2026-10-01"]
TEST_END = pd.Timestamp("2026-11-01")
STATIONS = {0: "Shin-Yokohama", 1: "Kaihin-Makuhari"}
THRESHOLDS = [1.3, 1.5, 2.0]

# Japanese national holidays Jul-Oct 2026 (Cabinet Office rules):
#   Marine Day = 3rd Mon of Jul; Mountain Day = Aug 11; Respect-for-the-Aged = 3rd Mon of Sep;
#   Autumnal Equinox 2026 = Sep 23; Sep 22 sits between two holidays -> citizens' holiday;
#   Sports Day = 2nd Mon of Oct. None falls on a Sunday, so no substitute holidays.
HOLIDAYS = {pd.Timestamp(d).date() for d in
            ["2026-07-20", "2026-08-11", "2026-09-21", "2026-09-22", "2026-09-23", "2026-10-12"]}
OBON = {pd.Timestamp(d).date() for d in ["2026-08-13", "2026-08-14", "2026-08-15", "2026-08-16"]}


def day_type(d) -> str:
    if d in HOLIDAYS or d.weekday() == 6:
        return "sunday_holiday"
    return "saturday" if d.weekday() == 5 else "weekday"


def main() -> None:
    df = pd.read_csv(CROWD, parse_dates=["datetime"])
    df["date"] = df["datetime"].dt.date
    daily = (df.groupby(["station_name", "date"])
               .agg(peak=("population", "max"), hours=("population", "size"),
                    fake_hours=("is_fake", "sum"))
               .reset_index().rename(columns={"station_name": "station_id"}))
    daily = daily[daily.hours == 24].copy()  # drops the partial first day (7/1 starts 11:00)
    daily["day_type"] = daily["date"].map(day_type)
    daily["dt"] = pd.to_datetime(daily["date"])

    rows = []
    for i, cut in enumerate(FOLD_CUTS):
        c0 = pd.Timestamp(cut)
        c1 = pd.Timestamp(FOLD_CUTS[i + 1]) if i + 1 < len(FOLD_CUTS) else TEST_END
        base = (daily[daily.dt < c0].groupby(["station_id", "day_type"])["peak"]
                .agg(baseline="median", n_base="size").reset_index())
        test = daily[(daily.dt >= c0) & (daily.dt < c1)].merge(base, on=["station_id", "day_type"], how="left")
        test["fold"] = c0.strftime("%b")
        rows.append(test)
    out = pd.concat(rows, ignore_index=True)
    out["ratio"] = out["peak"] / out["baseline"]
    for t in THRESHOLDS:
        out[f"peak_{t}"] = out["ratio"] >= t
    # old rule, for comparison: peak >= p80 of that station's test-period days
    out["old_p80"] = out.groupby("station_id")["peak"].transform(lambda s: s >= s.quantile(0.8))
    out["holiday"] = out["date"].isin(HOLIDAYS)
    out["obon"] = out["date"].isin(OBON)
    out["station"] = out["station_id"].map(STATIONS)
    cols = ["station_id", "station", "date", "fold", "day_type", "holiday", "obon", "peak", "baseline",
            "n_base", "ratio"] + [f"peak_{t}" for t in THRESHOLDS] + ["old_p80", "fake_hours"]
    out = out[cols].sort_values(["station_id", "date"])
    out.to_csv(HERE / "peak_days_weekday.csv", index=False, encoding="utf-8-sig")

    print("baselines (median daily peak, training period only):")
    for i, cut in enumerate(FOLD_CUTS):
        b = out[out.fold == pd.Timestamp(cut).strftime("%b")].groupby(["station", "day_type"])[["baseline", "n_base"]].first()
        print(f"  fold {cut}:\n" + "\n".join(f"    {k[0]:16s} {k[1]:15s} {int(v.baseline):6d}  (n={int(v.n_base)})" for k, v in b.iterrows()))
    print("\ncounts of peak days per station (test days = %d each):" % (len(out) // 2))
    for sid, g in out.groupby("station"):
        print(f"  {sid:16s} " + "  ".join(f"ratio>={t}: {int(g[f'peak_{t}'].sum()):2d}" for t in THRESHOLDS)
              + f"  | old p80: {int(g.old_p80.sum())}  | both 1.5 & p80: {int((g['peak_1.5'] & g.old_p80).sum())}")


if __name__ == "__main__":
    main()
