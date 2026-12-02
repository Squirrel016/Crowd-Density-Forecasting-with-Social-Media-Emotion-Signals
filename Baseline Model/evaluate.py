"""
Shared scoring for every model in the comparison.

score(preds)            metrics per station x subset (per seed, then mean ± std over seeds)
compare_days(a, b, ...) day-level paired comparison of two models (t-test, Wilcoxon, days won)

`preds` is a DataFrame with columns station_id, datetime, pred and optionally seed.
It must cover the common test set from common.test_targets() completely (every
station x hour of Aug-Oct 2026, for every seed); otherwise score() raises.

Day labels (used ONLY for reporting, never for training or model selection):
  is_event_p80   daily peak >= the station's 80th percentile over the test days
                 (the rule used in Event Model v3/v4, kept for comparability)
  is_peak_hourly at least K=2 hours in 7..23 h with population >= R=1.3 x the hourly
                 baseline, where the baseline is the median of the same station x day type
                 x hour over the fold's TRAINING period only
  is_evening     target hour in 17..23 h
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from common import FOLDS, STATIONS, load_crowd, test_targets

PEAK_R, PEAK_K, PEAK_HOURS = 1.3, 2, range(7, 24)

SUBSETS = {
    "all days": lambda d: np.ones(len(d), dtype=bool),
    "event days (p80)": lambda d: d["is_event_p80"].to_numpy(),
    "normal days (p80)": lambda d: ~d["is_event_p80"].to_numpy(),
    "peak days (hourly)": lambda d: d["is_peak_hourly"].to_numpy(),
    "non-peak days (hourly)": lambda d: ~d["is_peak_hourly"].to_numpy(),
    "evening 17-23h": lambda d: d["is_evening"].to_numpy(),
    "evening 17-23h, peak days": lambda d: (d["is_evening"] & d["is_peak_hourly"]).to_numpy(),
}


# ----------------------------------------------------------------------------- labels
def label_p80(test: pd.DataFrame) -> pd.Series:
    out = pd.Series(False, index=test.index)
    for sid, g in test.groupby("station_id"):
        daily_peak = g.groupby("date")["actual"].max()
        thr = np.percentile(daily_peak, 80)
        days = set(daily_peak[daily_peak >= thr].index)
        out[g.index[g["date"].isin(days)]] = True
    return out


def hourly_ratio(crowd: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    """population / median of the same station x day type x hour in the fold's training period."""
    ratio = pd.Series(np.nan, index=test.index)
    for f in FOLDS:
        hist = crowd[f.is_train(crowd["datetime"])]
        base = hist.groupby(["station_id", "day_type", "hour"])["population"].median().rename("base")
        idx = test.index[test["fold"] == f.name]
        b = test.loc[idx, ["station_id", "day_type", "hour"]].join(base, on=["station_id", "day_type", "hour"])["base"]
        ratio[idx] = test.loc[idx, "actual"] / b
    return ratio


def label_peak_hourly(crowd: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    t = test.assign(ratio=hourly_ratio(crowd, test))
    hit = (t["ratio"] >= PEAK_R) & t["hour"].isin(PEAK_HOURS)
    n_hit = hit.groupby([t["station_id"], t["date"]]).transform("sum")
    return n_hit >= PEAK_K


_LABELED: pd.DataFrame | None = None


def labeled_test_set() -> pd.DataFrame:
    """common.test_targets() plus the day labels (cached)."""
    global _LABELED
    if _LABELED is None:
        crowd = load_crowd()
        test = test_targets(crowd)
        test["is_event_p80"] = label_p80(test)
        test["is_peak_hourly"] = label_peak_hourly(crowd, test)
        test["is_evening"] = test["hour"].between(17, 23)
        _LABELED = test
    return _LABELED.copy()


# ----------------------------------------------------------------------------- scoring
def attach(preds: pd.DataFrame) -> pd.DataFrame:
    """Join predictions to the labeled test set and check full coverage."""
    test = labeled_test_set()
    p = preds.copy()
    if "seed" not in p:
        p["seed"] = 0
    p["datetime"] = pd.to_datetime(p["datetime"])
    m = p[["station_id", "datetime", "seed", "pred"]].merge(test, on=["station_id", "datetime"], how="inner")
    n_seeds = p["seed"].nunique()
    if len(m) != len(test) * n_seeds or len(p) != len(m):
        raise ValueError(f"predictions do not cover the test set exactly: {len(p)} preds, "
                         f"{len(m)} matched, expected {len(test)} x {n_seeds} seeds")
    m["ae"] = (m["pred"] - m["actual"]).abs()
    return m


def metrics(pred: np.ndarray, actual: np.ndarray) -> dict:
    e = pred - actual
    ss_tot = ((actual - actual.mean()) ** 2).sum()
    return {"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()),
            "MAPE": 100 * np.mean(np.abs(e) / np.clip(np.abs(actual), 1e-6, None)),
            "R2": 1 - (e ** 2).sum() / ss_tot if ss_tot > 0 else np.nan}


def peak_underestimation(sub: pd.DataFrame) -> dict:
    """Per day (within the rows of `sub`): how far the forecast falls short of the day's peak.

    peak_under_pct      mean over days of (max actual - max predicted) / max actual x 100
                        (positive = the forecast's daily maximum is too low)
    peak_hour_under_pct mean over days of (actual - predicted) / actual x 100 at the hour
                        where the actual peak occurred
    """
    day = sub.groupby("date")
    amax, pmax = day["actual"].max(), day["pred"].max()
    at_peak = sub.loc[day["actual"].idxmax()].set_index("date")
    return {"peak_under_pct": float((100 * (amax - pmax) / amax).mean()),
            "peak_hour_under_pct": float((100 * (at_peak["actual"] - at_peak["pred"]) / at_peak["actual"]).mean())}


def score(preds: pd.DataFrame, subsets: dict | None = None) -> pd.DataFrame:
    """Rows: station x subset. Metrics computed per seed, then mean and std over seeds."""
    m = attach(preds)
    subsets = SUBSETS if subsets is None else subsets
    rows = []
    for sid, g in m.groupby("station_id"):
        for name, fn in subsets.items():
            sub = g[fn(g)]
            per_seed = pd.DataFrame([{**metrics(s["pred"].to_numpy(), s["actual"].to_numpy()),
                                      **peak_underestimation(s)}
                                     for _, s in sub.groupby("seed")])
            row = {"station": STATIONS[sid], "subset": name, "n_days": sub["date"].nunique(),
                   "n_hours": len(sub) // m["seed"].nunique()}
            for k in ["MAE", "RMSE", "MAPE", "R2", "peak_under_pct", "peak_hour_under_pct"]:
                row[k] = per_seed[k].mean()
                row[k + "_std"] = per_seed[k].std(ddof=1) if len(per_seed) > 1 else 0.0
            rows.append(row)
    return pd.DataFrame(rows)


def daily_mae(preds: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute error per station x day (averaged over hours and seeds), with day labels."""
    m = attach(preds)
    day = m.groupby(["station_id", "date"]).agg(
        mae=("ae", "mean"), is_event_p80=("is_event_p80", "first"),
        is_peak_hourly=("is_peak_hourly", "first")).reset_index()
    return day


def compare_days(a: pd.DataFrame, b: pd.DataFrame, station_id: int, day_filter: str | None = None) -> dict:
    """Paired comparison of model a vs model b over days (H1 for the one-sided p: a < b).

    day_filter: None (all days), "is_event_p80" or "is_peak_hourly".
    """
    da, db = daily_mae(a), daily_mae(b)
    j = da.merge(db[["station_id", "date", "mae"]], on=["station_id", "date"], suffixes=("_a", "_b"))
    j = j[j["station_id"] == station_id]
    if day_filter:
        j = j[j[day_filter]]
    diff = j["mae_a"] - j["mae_b"]
    t, p_two = stats.ttest_rel(j["mae_a"], j["mae_b"])
    p_one = p_two / 2 if diff.mean() < 0 else 1 - p_two / 2
    w = stats.wilcoxon(j["mae_a"], j["mae_b"]) if (diff != 0).any() else None
    return {"n_days": len(j), "mae_a": j["mae_a"].mean(), "mae_b": j["mae_b"].mean(),
            "delta_pct": 100 * diff.mean() / j["mae_b"].mean(),
            "p_t_one_sided": p_one, "p_t_two_sided": p_two,
            "p_wilcoxon_two_sided": w.pvalue if w is not None else np.nan,
            "days_a_better": int((diff < 0).sum())}


def to_markdown(table: pd.DataFrame, subsets: list[str] | None = None) -> str:
    """Fixed table format: Mode/Subset | MAE | RMSE | MAPE | R²."""
    t = table if subsets is None else table[table["subset"].isin(subsets)]
    lines = ["| station | subset | days | MAE | RMSE | MAPE | R² | daily-peak under | peak-hour under |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        std = lambda v: f" ± {v:.1f}" if v > 0 else ""
        lines.append(f"| {r.station} | {r.subset} | {r.n_days} | {r.MAE:.1f}{std(r.MAE_std)} | "
                     f"{r.RMSE:.1f}{std(r.RMSE_std)} | {r.MAPE:.2f}% | {r.R2:.4f} | "
                     f"{r.peak_under_pct:+.1f}% | {r.peak_hour_under_pct:+.1f}% |")
    return "\n".join(lines)
