"""
Feature check: point-in-time features, no model is trained.

  A. leakage check: for 300 random targets (all months, both stations), corrupt every
     crowd value after the origin O = T - H and recompute ALL features (the reference
     medians are now computed from the crowd data too, so they are covered)
  B. acceptance test 1: change only a training row's own target value; that row's
     ref_target / anom_origin / anom_recent_24 (and every other feature) must not change
  C. acceptance test 2: a Saturday -> Sunday example, recomputed by hand: ref_target
     must use the Sunday/holiday 18:00 cell, anom_origin the Saturday 18:00 cell
  D. coverage: missing values per feature and month; how often the fallback is used
  E. example on a known event evening (Summer Sonic, 2026-08-15 21:00)

Writes Results/feature_check.md.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from common import load_crowd
from features import (HORIZON, MIN_REF_OBS, _same, feature_columns, leakage_check, make_features)

HERE = Path(__file__).parent
MK = 1


def main() -> None:
    crowd = load_crowd()
    all_rows = crowd[["station_id", "datetime"]]
    out = ["# 特征与防泄漏检查 / Features and leakage checks", "",
           f"Horizon H = {HORIZON} h; newest crowd row used = T − {HORIZON}. All reference medians are "
           f"point-in-time (only observations known at the time), fallback (station, day type, hour) → "
           f"(station, hour) → missing, minimum {MIN_REF_OBS} observations per cell. No model is trained.", "",
           "## 特征 / Features", "", "| # | feature | uses data from |", "|---|---|---|"]
    desc = {"station_id": "—", "hour": "calendar of T", "dow": "calendar of T", "is_holiday": "calendar of T",
            "day_type": "calendar of T", "recent_mean_24": "rows O−23 … O", "recent_max_24": "rows O−23 … O",
            "recent_mean_168": "rows O−167 … O",
            "ref_target": "observations ≤ O in the target's cell (day type & hour of T)",
            "anom_origin": "y(O) ÷ median of observations before O in O's own cell",
            "anom_recent_24": "same ratio for each row O−23 … O, then the mean of valid ratios"}
    for i, col in enumerate(feature_columns(), 1):
        src = desc.get(col, f"row T−{col.split('_')[1]}" if col.startswith("lag_") else "")
        out.append(f"| {i} | `{col}` | {src} |")
    out.append("")
    all_ok = True

    # A
    r = leakage_check(crowd, all_rows, n=300, seed=7)
    okA = r["n_changed"] == 0
    all_ok &= okA
    out += ["## A. 防泄漏检查 / Leakage check", "",
            f"- {r['n_checked']} random targets (Jul–Oct, both stations); all crowd values after each origin "
            f"replaced by garbage; features changed: **{r['n_changed']}** — {'✅' if okA else '❌ ' + str(r['examples'])}", ""]

    # B
    picks = [(MK, "2026-07-11 18:00"), (MK, "2026-08-15 21:00"), (0, "2026-09-19 08:00"), (MK, "2026-09-20 12:00")]
    out += ["## B. 验收测试 1：只改目标值 / Acceptance test 1: change only the row's own target", "",
            "| station | target T | original y(T) | changed to | features unchanged |", "|---|---|---|---|---|"]
    for sid, ts in picks:
        T = pd.Timestamp(ts)
        tgt = pd.DataFrame({"station_id": [sid], "datetime": [T]})
        before = make_features(crowd, tgt)
        bad = crowd.copy()
        m = (bad.station_id == sid) & (bad.datetime == T)
        y0 = float(bad.loc[m, "population"].iloc[0])
        bad.loc[m, "population"] = y0 * 10
        okB = _same(before, make_features(bad, tgt))
        all_ok &= okB
        out.append(f"| {sid} | {ts} | {y0:,.0f} | {y0 * 10:,.0f} | {'✅' if okB else '❌'} |")
    out.append("")

    # C
    T = pd.Timestamp("2026-08-23 18:00")   # Sunday
    O = T - pd.Timedelta(hours=HORIZON)    # Saturday 2026-08-22 18:00
    f = make_features(crowd, pd.DataFrame({"station_id": [MK], "datetime": [T]})).iloc[0]
    mk = crowd[crowd.station_id == MK]
    cell_T = mk[(mk.day_type == "sunday_holiday") & (mk.hour == 18) & (mk.datetime <= O)]
    cell_O = mk[(mk.day_type == "saturday") & (mk.hour == 18) & (mk.datetime < O)]
    y_O = mk[mk.datetime == O].population.iloc[0]
    exp_ref, exp_anom = cell_T.population.median(), y_O / cell_O.population.median()
    okC = np.isclose(f["ref_target"], exp_ref) and np.isclose(f["anom_origin"], exp_anom)
    all_ok &= okC
    out += ["## C. 验收测试 2：周六 → 周日 / Acceptance test 2: Saturday → Sunday", "",
            f"Target T = {T} (Sunday), origin O = {O} (Saturday), Kaihin-Makuhari.", "",
            "| feature | should use | by hand | from features.py | |", "|---|---|---|---|---|",
            f"| `ref_target` | median of Sunday/holiday 18:00 observations ≤ O ({len(cell_T)} obs: "
            f"{', '.join(d.strftime('%m/%d') for d in cell_T.datetime)}) | {exp_ref:,.1f} | {f['ref_target']:,.1f} | {'✅' if np.isclose(f['ref_target'], exp_ref) else '❌'} |",
            f"| `anom_origin` | y(Sat 08/22 18:00) = {y_O:,.0f} ÷ median of Saturday 18:00 observations before O "
            f"({len(cell_O)} obs) | {exp_anom:.3f} | {f['anom_origin']:.3f} | {'✅' if np.isclose(f['anom_origin'], exp_anom) else '❌'} |", ""]

    # D
    X = make_features(crowd, all_rows)
    X["month"] = all_rows["datetime"].dt.month.to_numpy()
    miss = X.drop(columns="month").isna().groupby(X["month"]).sum()
    miss = miss.loc[:, miss.sum() > 0]
    out += ["## D. 缺失值 / Missing values per month (rows per month: 2 stations × days × 24)", "",
            "| month | " + " | ".join(f"`{c}`" for c in miss.columns) + " |",
            "|---|" + "---|" * len(miss.columns)]
    for mth, row in miss.iterrows():
        out.append(f"| {mth} | " + " | ".join(str(int(v)) for v in row) + " |")
    # how often ref_target needed the (station, hour) fallback
    cells = crowd[["station_id", "day_type", "hour"]].reset_index(drop=True)
    origin = all_rows["datetime"].reset_index(drop=True) - pd.Timedelta(hours=HORIZON)
    n_cell = np.array([((crowd.station_id == s) & (crowd.day_type == d) & (crowd.hour == h) & (crowd.datetime <= o)).sum()
                       for s, d, h, o in zip(cells.station_id, cells.day_type, cells.hour, origin)])
    fb = pd.Series(n_cell < MIN_REF_OBS).groupby(all_rows["datetime"].dt.month.to_numpy()).mean()
    out += ["", "Share of rows whose `ref_target` had to fall back to (station, hour): "
            + ", ".join(f"month {m}: {100 * v:.0f}%" for m, v in fb.items()), ""]

    # E
    T = pd.Timestamp("2026-08-15 21:00")
    ex = make_features(crowd, pd.DataFrame({"station_id": [MK], "datetime": [T]})).iloc[0]
    actual = mk[mk.datetime == T].population.iloc[0]
    out += [f"## E. 示例 / Example: Kaihin-Makuhari, {T} (Summer Sonic day 2)", "",
            f"Actual population: **{actual:,.0f}**", "", "| feature | value |", "|---|---|"]
    for col, v in ex.items():
        out.append(f"| `{col}` | {'NaN' if pd.isna(v) else round(float(v), 3)} |")
    out += ["", "## 结论 / Verdict", "",
            "**全部检查通过 / all checks passed.**" if all_ok else "**有检查未通过 / some checks FAILED.**"]

    (HERE / "Results").mkdir(exist_ok=True)
    (HERE / "Results" / "feature_check.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
