"""
Hourly weekday-relative peak-day labels (evaluation only; no model is trained or changed).

Per test day (walk-forward folds Aug / Sep / Oct 2026), per station:
  hourly baseline = median population of the same station x day type x hour of day,
                    computed ONLY from full days before the fold's cut (= training period)
  day type        = weekday | saturday | sunday_holiday (national holidays count as Sunday)
  hour exceeds    = population / hourly baseline >= R, looking only at hours 7..23
  peak day        = number of exceeding hours >= K
Main setting: R = 1.3, K = 2. A small sensitivity grid of (R, K) counts is printed.

Output: peak_days_hourly.csv (one row per station x test day). Nothing else is written.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from peak_days_weekday import CROWD, FOLD_CUTS, OBON, STATIONS, TEST_END, day_type

HERE = Path(__file__).parent
R, K = 1.3, 2
HOURS = range(7, 24)  # 7:00 .. 23:00 inclusive
GRID_R, GRID_K = [1.2, 1.3, 1.5], [1, 2, 3, 4]


def main() -> None:
    df = pd.read_csv(CROWD, parse_dates=["datetime"])
    df["date"] = df["datetime"].dt.date
    df["hour"] = df["datetime"].dt.hour
    full = df.groupby(["station_name", "date"])["population"].transform("size") == 24
    df = df[full].copy()  # drops the partial first day (7/1 starts 11:00)
    df["day_type"] = df["date"].map(day_type)

    parts = []
    for i, cut in enumerate(FOLD_CUTS):
        c0 = pd.Timestamp(cut)
        c1 = pd.Timestamp(FOLD_CUTS[i + 1]) if i + 1 < len(FOLD_CUTS) else TEST_END
        base = (df[df.datetime < c0].groupby(["station_name", "day_type", "hour"])["population"]
                .median().rename("baseline").reset_index())
        test = df[(df.datetime >= c0) & (df.datetime < c1)].merge(
            base, on=["station_name", "day_type", "hour"], how="left")
        test["fold"] = c0.strftime("%b")
        parts.append(test)
    h = pd.concat(parts, ignore_index=True)
    h["ratio"] = h["population"] / h["baseline"]
    h = h[h.hour.isin(HOURS)]

    def summarize(g: pd.DataFrame) -> pd.Series:
        ex = g[g.ratio >= R].sort_values("hour")
        top = g.loc[g.ratio.idxmax()]
        return pd.Series({
            "fold": g.fold.iloc[0], "day_type": g.day_type.iloc[0],
            "n_exceed": len(ex),
            "exceed_hours": " ".join(f"{int(r.hour)}h({r.ratio:.2f})" for r in ex.itertuples()),
            "max_ratio": top.ratio, "max_hour": int(top.hour),
            "max_extra_people": int((g.population - g.baseline).max()),
            **{f"n_{r}": int((g.ratio >= r).sum()) for r in GRID_R},
        })

    out = h.groupby(["station_name", "date"]).apply(summarize, include_groups=False).reset_index()
    out = out.rename(columns={"station_name": "station_id"})
    out["station"] = out["station_id"].map(STATIONS)
    out["obon"] = out["date"].isin(OBON)
    out["peak"] = out["n_exceed"] >= K
    old = pd.read_csv(HERE / "peak_days_weekday.csv", parse_dates=["date"])
    old["date"] = old["date"].dt.date
    out = out.merge(old[["station_id", "date", "ratio", "old_p80"]].rename(columns={"ratio": "daily_peak_ratio"}),
                    on=["station_id", "date"], how="left")
    out.to_csv(HERE / "peak_days_hourly.csv", index=False, encoding="utf-8-sig")

    print(f"main rule: hour ratio >= {R} in >= {K} of hours {HOURS.start}-{HOURS.stop - 1}; test days per station = {len(out) // 2}")
    print("\nsensitivity grid (number of peak days):")
    for sname, g in out.groupby("station"):
        print(f"  {sname}")
        for r in GRID_R:
            print(f"    R={r}: " + "  ".join(f"K>={k}: {int((g[f'n_{r}'] >= k).sum()):2d}" for k in GRID_K))
    for sname, g in out.groupby("station"):
        p = g[g.peak]
        print(f"\n== {sname}: {len(p)} peak days (old p80 overlap: {int(p.old_p80.sum())}/{int(g.old_p80.sum())})")
        for r in p.itertuples():
            print(f"  {r.date} {r.day_type:14s} n={r.n_exceed:2d} max {r.max_ratio:.2f}@{r.max_hour}h "
                  f"+{r.max_extra_people:5d}  {'p80' if r.old_p80 else '   '}  {r.exceed_hours}")


if __name__ == "__main__":
    main()
