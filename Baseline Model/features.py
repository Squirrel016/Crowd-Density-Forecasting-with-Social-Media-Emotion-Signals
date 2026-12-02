"""
Leakage-safe features for the LightGBM baseline (direct H-step-ahead forecasting).

Setting: an ideal data source that publishes every hour on the hour. A row at
timestamp t covers the hour t..t+1. To forecast the target row T with horizon H,
the newest known row is the origin O = T - H. Every crowd-derived feature uses rows
<= O only; calendar features of T are known in advance.

All reference medians are POINT-IN-TIME (revised 2026-12-02 after review):
  - no fold-wide table: a row's reference is computed only from observations that were
    already known, so a training row never sees its own target, the first test day
    never sees data after its origin, and features do not depend on the fold split
    (cross-validation needs no recomputation);
  - fallback when a cell is too small: (station, day type, hour) -> (station, hour)
    -> missing; a cell needs >= MIN_REF_OBS observations;
  - ratios with a missing or near-zero denominator are missing.

Features (H = 24 by default)
  calendar   hour, dow, is_holiday, day_type                     of the target hour T
  station    station_id
  lags       y(T-k) for k in {H} ∪ {24, 48, 168, 336} with k >= H
  recent     mean / max of the 24 rows ending at O; mean of the 168 rows ending at O
  ref_target median of y over observations <= O in the TARGET's cell
             (station, day_type(T), hour(T)), with fallback          [= b, the baseline]
  anomaly    anom_origin    = y(O) / ref_prior(O)
             anom_recent_24 = mean of the valid y(s) / ref_prior(s) over s in O-23 .. O
             where ref_prior(s) is the median of observations STRICTLY BEFORE s in s's
             own cell (station, day_type(s), hour(s)), with fallback, so a peak never
             raises its own reference.
  curve      optional (step 5), shape of the 24 rows ending at O; default "none":
             "near"  y(O-1..O-3) and the rise y(O) - y(O-3)
             "full"  y(O-1 .. O-23)
             "ratio" y(s) / ref_prior(s) for s = O-1 .. O-23
Missing history is left as NaN; LightGBM handles NaN natively.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 24
SEASONAL_LAGS = [24, 48, 168, 336]
DAY_TYPES = {"weekday": 0, "saturday": 1, "sunday_holiday": 2}
CATEGORICAL = ["station_id", "day_type"]
MIN_REF_OBS = 2          # observations a reference cell needs before it is used
MIN_DENOM = 1.0          # ratios with a denominator below this are missing
MIN_VALID_RATIOS = 12    # anom_recent_24 needs at least this many valid hourly ratios


def lags_for(horizon: int) -> list[int]:
    return sorted({horizon} | {k for k in SEASONAL_LAGS if k >= horizon})


def curve_columns(curve: str) -> list[str]:
    if curve == "none":
        return []
    if curve == "near":
        return [f"curve_y_{k}" for k in (1, 2, 3)] + ["curve_rise_3"]
    if curve == "full":
        return [f"curve_y_{k}" for k in range(1, 24)]
    if curve == "ratio":
        return [f"curve_r_{k}" for k in range(1, 24)]
    raise ValueError(f"unknown curve: {curve!r}")


def feature_columns(horizon: int = HORIZON, curve: str = "none") -> list[str]:
    return (["station_id", "hour", "dow", "is_holiday", "day_type"]
            + [f"lag_{k}" for k in lags_for(horizon)]
            + ["recent_mean_24", "recent_max_24", "recent_mean_168",
               "ref_target", "anom_origin", "anom_recent_24"]
            + curve_columns(curve))


# ----------------------------------------------------------------------------- references
def _expanding_by_cell(crowd: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """For every observation, the median and count of its cell INCLUDING itself and all
    earlier observations of the same cell (cell = `keys`)."""
    c = crowd.sort_values("datetime")
    g = c.groupby(keys)["population"]
    return pd.DataFrame({"datetime": c["datetime"], **{k: c[k] for k in keys},
                         "med_incl": g.transform(lambda s: s.expanding().median()),
                         "n_incl": g.cumcount() + 1}, index=c.index)


def ref_prior(crowd: pd.DataFrame) -> pd.Series:
    """Median of observations strictly BEFORE each row, in the row's own cell, with fallback."""
    out = pd.Series(np.nan, index=crowd.index)
    for keys in (["station_id", "day_type", "hour"], ["station_id", "hour"]):
        e = _expanding_by_cell(crowd, keys).sort_values(keys + ["datetime"])
        prev_med = e.groupby(keys)["med_incl"].shift(1)
        prev_n = e["n_incl"] - 1
        val = prev_med.where(prev_n >= MIN_REF_OBS)
        fill = out.isna() & val.reindex(out.index).notna()
        out[fill] = val.reindex(out.index)[fill]
    return out


def ref_asof(crowd: pd.DataFrame, cells: pd.DataFrame, asof: pd.Series) -> np.ndarray:
    """Median of the observations <= asof in the given cells (station_id, day_type, hour),
    with fallback to (station_id, hour). `cells` and `asof` are aligned row by row."""
    result = np.full(len(cells), np.nan)
    q = cells.reset_index(drop=True).assign(asof=pd.to_datetime(asof).to_numpy(), _row=np.arange(len(cells)))
    for keys in (["station_id", "day_type", "hour"], ["station_id", "hour"]):
        e = _expanding_by_cell(crowd, keys)
        e = e[e["n_incl"] >= MIN_REF_OBS][keys + ["datetime", "med_incl"]].sort_values("datetime")
        todo = q[np.isnan(result[q["_row"]])].sort_values("asof")
        if todo.empty:
            break
        m = pd.merge_asof(todo, e.rename(columns={"datetime": "asof"}), on="asof", by=keys,
                          direction="backward")
        hit = m["med_incl"].notna()
        result[m.loc[hit, "_row"].to_numpy()] = m.loc[hit, "med_incl"].to_numpy()
    return result


# ----------------------------------------------------------------------------- features
def make_features(crowd: pd.DataFrame, targets: pd.DataFrame, horizon: int = HORIZON,
                  curve: str = "none") -> pd.DataFrame:
    """Feature rows for `targets` (columns station_id, datetime), in the same order.

    crowd: common.load_crowd() output. Only rows <= each target's origin influence it.
    """
    c = crowd.sort_values(["station_id", "datetime"]).copy()
    c["ref_prior"] = ref_prior(c)
    c["ratio"] = (c["population"] / c["ref_prior"]).where(c["ref_prior"] >= MIN_DENOM)
    g = c.groupby("station_id")
    c["roll_mean_24"] = g["population"].transform(lambda s: s.rolling(24, min_periods=24).mean())
    c["roll_max_24"] = g["population"].transform(lambda s: s.rolling(24, min_periods=24).max())
    c["roll_mean_168"] = g["population"].transform(lambda s: s.rolling(168, min_periods=168).mean())
    c["roll_anom_24"] = g["ratio"].transform(lambda s: s.rolling(24, min_periods=MIN_VALID_RATIOS).mean())
    by_key = c.set_index(["station_id", "datetime"])

    t = targets[["station_id", "datetime"]].copy().reset_index(drop=True)
    t["datetime"] = pd.to_datetime(t["datetime"])
    origin = t["datetime"] - pd.Timedelta(hours=horizon)

    def at(offset_hours: int, col: str) -> np.ndarray:
        keys = pd.MultiIndex.from_arrays([t["station_id"], t["datetime"] - pd.Timedelta(hours=offset_hours)])
        return by_key[col].reindex(keys).to_numpy()

    cal = by_key[["hour", "dow", "is_holiday", "day_type"]].reindex(
        pd.MultiIndex.from_arrays([t["station_id"], t["datetime"]])).reset_index(drop=True)
    out = pd.DataFrame({"station_id": t["station_id"].to_numpy(), "hour": cal["hour"].to_numpy(),
                        "dow": cal["dow"].to_numpy(), "is_holiday": cal["is_holiday"].astype(float).to_numpy(),
                        "day_type": cal["day_type"].map(DAY_TYPES).to_numpy()})
    for k in lags_for(horizon):
        out[f"lag_{k}"] = at(k, "population")
    out["recent_mean_24"] = at(horizon, "roll_mean_24")
    out["recent_max_24"] = at(horizon, "roll_max_24")
    out["recent_mean_168"] = at(horizon, "roll_mean_168")
    out["ref_target"] = ref_asof(crowd, pd.DataFrame({"station_id": t["station_id"], "day_type": cal["day_type"],
                                                      "hour": cal["hour"]}), origin)
    out["anom_origin"] = at(horizon, "ratio")
    out["anom_recent_24"] = at(horizon, "roll_anom_24")
    for col in curve_columns(curve):
        if col == "curve_rise_3":
            out[col] = at(horizon, "population") - at(horizon + 3, "population")
        else:
            out[col] = at(horizon + int(col.rsplit("_", 1)[1]), "population" if "_y_" in col else "ratio")
    for col in CATEGORICAL:
        out[col] = pd.Categorical(out[col], categories=sorted(set(DAY_TYPES.values()) | {0, 1}))
    return out[feature_columns(horizon, curve)]


# ----------------------------------------------------------------------------- checks
def _same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return np.allclose(a.astype(float).to_numpy(), b.astype(float).to_numpy(), equal_nan=True, rtol=0, atol=1e-9)


def leakage_check(crowd: pd.DataFrame, targets: pd.DataFrame, horizon: int = HORIZON,
                  n: int = 300, seed: int = 0, curve: str = "none") -> dict:
    """For n random targets, overwrite every crowd value AFTER the origin O = T - H with
    garbage and recompute the features (including all reference medians, which are now
    computed from the crowd data itself). Any change means a feature used future data."""
    rng = np.random.default_rng(seed)
    sample = targets.iloc[rng.choice(len(targets), size=min(n, len(targets)), replace=False)].reset_index(drop=True)
    clean = make_features(crowd, sample, horizon, curve)
    changed = []
    for i in range(len(sample)):
        origin = pd.Timestamp(sample.loc[i, "datetime"]) - pd.Timedelta(hours=horizon)
        bad = crowd.copy()
        future = bad["datetime"] > origin
        bad.loc[future, "population"] = rng.uniform(1e6, 1e7, size=int(future.sum()))
        if not _same(clean.iloc[[i]], make_features(bad, sample.iloc[[i]], horizon, curve)):
            changed.append((int(sample.loc[i, "station_id"]), sample.loc[i, "datetime"]))
    return {"n_checked": len(sample), "n_changed": len(changed), "examples": changed[:5]}
