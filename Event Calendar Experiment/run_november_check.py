"""
November final check (README, "Later phases" 2): LightGBM with per-mode re-tuning, calendar vs
baseline only. Run ONCE, after the Aug-Oct specification was declared final (2026-12-04).

Fold "Nov"
  test        2026-11-01 00:00 .. 11-29 23:00   (11-30 has crowd data only until 10:00)
  training    labels <= 2026-10-31 00:00        (known when the first test forecast is issued)
  validation  2026-10-17 00:00 .. 10-31 00:00   (14 days; inner training labels <= 10-16 00:00)
  tuning      same 12-point grid, early stopping, 1 % tie rule and refit as lgbm.predict_residual
  peak days   >= 2 hours in 7..23 h with population >= 1.3 x the median of the same station x
              day type x hour over the fold's training period (t < 2026-11-01), as in evaluate.py

Safety checks BEFORE November is touched (the script stops if any fails): the extended crowd table
equals common.load_crowd() up to October; features of Jul-Oct rows are unchanged; the re-implemented
fold reproduces the October predictions (baseline: frozen; calendar: this experiment's tuned run);
the re-implemented peak rule reproduces the October peak-day labels.

Writes Results/november/: pred_baseline.csv, pred_calendar.csv, tuning.csv, daily.csv, RESULTS.md.

  python run_november_check.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "Baseline Model"))
import lgbm  # noqa: E402
from common import CROWD_TABLE, FOLDS, HOLIDAYS, STATION_JP, STATION_MAPPING, Fold, day_type, load_crowd  # noqa: E402
from evaluate import PEAK_HOURS, PEAK_K, PEAK_R, labeled_test_set, metrics, peak_underestimation  # noqa: E402
from features import HORIZON, make_features  # noqa: E402

from run_calendar_experiment import CALENDAR, block_bootstrap, day_category  # noqa: E402

CAL = HERE / "Data" / "calendar_features.csv"
DAYS = HERE / "Data" / "calendar_days.csv"
FROZEN_PRED = ROOT / "Baseline Model" / "Results" / "baselines" / "pred_LightGBM_residual.csv"
CAL_PRED = HERE / "Results" / "pred_calendar_tuned.csv"
OUT = HERE / "Results" / "november"
START, END = pd.Timestamp("2026-07-01"), pd.Timestamp("2026-11-30")          # END exclusive
H = pd.Timedelta(hours=HORIZON)
VAL_DAYS = 14
SY, MK = 0, 1
NOV = Fold("Nov", pd.Timestamp("2026-11-01"), pd.Timestamp("2026-11-30"))
OCT = FOLDS[2]
MODES = {"baseline": [], "calendar": CALENDAR}


def load_crowd_ext() -> pd.DataFrame:
    """common.load_crowd() with the period extended to 2026-11-29 23:00."""
    mapping = pd.read_csv(STATION_MAPPING)
    jp_to_code = dict(zip(mapping["station_jp"], mapping["station_name"]))
    code_to_id = {jp_to_code[jp]: sid for sid, jp in STATION_JP.items()}
    df = pd.read_csv(CROWD_TABLE, parse_dates=["datetime"])
    df = df[df["station_name"].isin(code_to_id)]
    df = df[(df["datetime"] >= START) & (df["datetime"] < END)].copy()
    df["station_id"] = df["station_name"].map(code_to_id)
    df = df[["station_id", "datetime", "population"]].sort_values(["station_id", "datetime"]).reset_index(drop=True)
    df["date"] = df["datetime"].dt.date
    df["hour"] = df["datetime"].dt.hour
    df["dow"] = df["datetime"].dt.dayofweek
    df["is_holiday"] = df["date"].isin(HOLIDAYS)
    df["day_type"] = df["date"].map(day_type)
    expected = pd.date_range(START, END - pd.Timedelta(hours=1), freq="h")
    for sid, g in df.groupby("station_id"):
        if len(g) != len(expected) or not (g["datetime"].to_numpy() == expected.to_numpy()).all():
            raise SystemExit(f"station {sid}: hourly series incomplete up to 2026-11-29 23:00")
    return df


def fold_masks(f: Fold, t: pd.Series) -> dict:
    end = f.test_start - H
    v0 = end - pd.Timedelta(days=VAL_DAYS)
    return {"known": f.label_known(t).to_numpy(), "inner": (t <= v0 - H).to_numpy(),
            "val": ((t >= v0) & (t < end)).to_numpy(), "test": f.is_test(t).to_numpy()}


def predict_fold(crowd: pd.DataFrame, X: pd.DataFrame, f: Fold) -> tuple[pd.DataFrame, pd.DataFrame]:
    """lgbm.predict_residual for one fold (same grid, selection rule and refit)."""
    rows = crowd[["station_id", "datetime", "population"]].reset_index(drop=True)
    y, b, t, sid = (rows["population"].to_numpy(float), X["ref_target"].to_numpy(float), rows["datetime"],
                    rows["station_id"].to_numpy())
    ok, m = ~np.isnan(b), fold_masks(f, rows["datetime"])
    tr, va, kn, te = m["inner"] & ok, m["val"] & ok, m["known"] & ok, m["test"]
    g = []
    for gp in lgbm.GRID:
        mod = lgbm.fit(gp, X[tr].reset_index(drop=True), y[tr] - b[tr], lgbm.MAX_ROUNDS,
                       X[va].reset_index(drop=True), y[va] - b[va])
        e = np.abs(b[va] + mod.predict(X[va], num_iteration=mod.best_iteration) - y[va])
        g.append({**gp, "trees": mod.best_iteration, "val_mae": e.mean(),
                  "val_MK": e[sid[va] == MK].mean(), "val_SY": e[sid[va] == SY].mean()})
    g = pd.DataFrame(g)
    near = g[g.val_mae <= g.val_mae.min() * 1.01]
    best = near.sort_values(["num_leaves", "min_data_in_leaf", "lambda_l2"], ascending=[True, False, False]).iloc[0]
    g["chosen"] = g.index == best.name
    params = {"num_leaves": int(best.num_leaves), "min_data_in_leaf": int(best.min_data_in_leaf),
              "lambda_l2": float(best.lambda_l2)}
    mod = lgbm.fit(params, X[kn].reset_index(drop=True), y[kn] - b[kn], int(best.trees))
    pred = rows.loc[te, ["station_id", "datetime"]].assign(pred=b[te] + mod.predict(X[te]))
    return pred.reset_index(drop=True), g.assign(fold=f.name)


def peak_labels(crowd: pd.DataFrame, f: Fold) -> pd.DataFrame:
    """Test rows of fold f with actual values and the hourly peak-day label (evaluate.py rule)."""
    hist = crowd[f.is_train(crowd["datetime"])]
    base = hist.groupby(["station_id", "day_type", "hour"])["population"].median().rename("base")
    test = crowd[f.is_test(crowd["datetime"])].join(base, on=["station_id", "day_type", "hour"])
    hit = (test["population"] / test["base"] >= PEAK_R) & test["hour"].isin(PEAK_HOURS)
    test["is_peak_hourly"] = hit.groupby([test["station_id"], test["date"]]).transform("sum") >= PEAK_K
    return test.rename(columns={"population": "actual"})[["station_id", "datetime", "date", "hour", "actual",
                                                          "is_peak_hourly"]]


def max_diff(a: pd.DataFrame, b: pd.DataFrame) -> float:
    j = a.merge(b, on=["station_id", "datetime"], suffixes=("_a", "_b"))
    if len(j) != len(a) or len(j) != len(b):
        return np.inf
    return float((j["pred_a"] - j["pred_b"]).abs().max())


def design(X0: pd.DataFrame, ext: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    X = X0.copy()
    for c in cols:
        X[c] = ext[c].to_numpy(float)
    return X


def safety_checks(crowd: pd.DataFrame, X0: pd.DataFrame, ext: pd.DataFrame) -> list[str]:
    log = []
    std = load_crowd()
    head = crowd[crowd["datetime"] < NOV.test_start].reset_index(drop=True)
    if not (head[std.columns].astype(str).to_numpy() == std.astype(str).to_numpy()).all():
        raise SystemExit("extended crowd table differs from common.load_crowd() before November; stopped")
    log.append("crowd table up to October identical to common.load_crowd()")
    Xstd = make_features(std, std[["station_id", "datetime"]], HORIZON)
    a = X0[crowd["datetime"] < NOV.test_start].reset_index(drop=True).astype(float).to_numpy()
    if not np.allclose(a, Xstd.astype(float).to_numpy(), equal_nan=True, rtol=0, atol=1e-9):
        raise SystemExit("features of Jul-Oct rows change when November is added; stopped")
    log.append("features of Jul-Oct rows unchanged")
    frozen = pd.read_csv(FROZEN_PRED, parse_dates=["datetime"])
    calp = pd.read_csv(CAL_PRED, parse_dates=["datetime"])
    for mode, ref in (("baseline", frozen), ("calendar", calp)):
        p, _ = predict_fold(crowd, design(X0, ext, MODES[mode]), OCT)
        d = max_diff(p, ref[OCT.is_test(ref["datetime"])])
        if not d < 1e-6:
            raise SystemExit(f"re-implemented October fold does not reproduce {mode} (max |diff| {d}); stopped")
        log.append(f"October fold reproduced for {mode} (max |diff| {d:.1e})")
    lab = peak_labels(crowd, OCT)
    ref = labeled_test_set()
    ref = ref[ref["fold"] == "Oct"][["station_id", "datetime", "is_peak_hourly"]]
    j = lab.merge(ref, on=["station_id", "datetime"], suffixes=("", "_ref"))
    if len(j) != len(ref) or not (j["is_peak_hourly"] == j["is_peak_hourly_ref"]).all():
        raise SystemExit("re-implemented peak rule does not reproduce the October labels; stopped")
    log.append(f"October peak-day labels reproduced ({int(j.groupby(['station_id', 'date']).is_peak_hourly.first().sum())} "
               "station-days)")
    return log


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    crowd = load_crowd_ext()
    rows = crowd[["station_id", "datetime"]].reset_index(drop=True)
    X0 = make_features(crowd, rows, HORIZON)
    ext = rows.merge(pd.read_csv(CAL, parse_dates=["datetime"]), on=["station_id", "datetime"], how="left")
    if ext.loc[ext["station_id"] == MK, CALENDAR[:1]].isna().any().any():
        raise SystemExit("Kaihin-Makuhari rows without calendar values")
    log = safety_checks(crowd, X0, ext)
    print("\n".join(log), f"({time.time() - t0:.0f}s)", flush=True)

    # ---------------------------------------------------------------- November (run once)
    preds, tunes = {}, []
    for mode, cols in MODES.items():
        p, g = predict_fold(crowd, design(X0, ext, cols), NOV)
        preds[mode] = p
        tunes.append(g.assign(mode=mode))
        p.to_csv(OUT / f"pred_{mode}.csv", index=False, encoding="utf-8-sig")
    tunes = pd.concat(tunes, ignore_index=True)
    tunes.to_csv(OUT / "tuning.csv", index=False, encoding="utf-8-sig")
    lab = peak_labels(crowd, NOV)
    m = {k: lab.merge(p, on=["station_id", "datetime"]) for k, p in preds.items()}
    for k, v in m.items():
        if len(v) != len(lab):
            raise SystemExit(f"{k}: predictions do not cover November")
        v["ae"] = (v["pred"] - v["actual"]).abs()

    out = ["# November final check (run once) — calendar vs baseline", "",
           "LightGBM residual, per-mode re-tuning; test 2026-11-01 .. 11-29; training labels <= 10-31 00:00; "
           "validation 10-17 .. 10-30. Pre-declared in README.md.", "", "Safety checks:"] + [f"- {x}" for x in log]
    out += ["", "## Settings chosen", "", "| mode | leaves | min data | lambda | trees | validation MAE | val MK |",
            "|---|---|---|---|---|---|---|"]
    for r in tunes[tunes["chosen"]].itertuples():
        out.append(f"| {r.mode} | {r.num_leaves} | {r.min_data_in_leaf} | {r.lambda_l2} | {r.trees} | "
                   f"{r.val_mae:.1f} | {r.val_MK:.1f} |")
    subsets = [("Kaihin-Makuhari", MK, "peak days", True), ("Kaihin-Makuhari", MK, "all days", None),
               ("Kaihin-Makuhari", MK, "non-peak days", False), ("Shin-Yokohama", SY, "all days", None)]
    for st, sid, sub, flag in subsets:
        rows_ = {k: v[(v.station_id == sid) & ((v.is_peak_hourly == flag) if flag is not None else True)] for k, v in m.items()}
        o = metrics(rows_["baseline"]["pred"].to_numpy(), rows_["baseline"]["actual"].to_numpy())
        out += ["", f"## {st}, {sub} ({rows_['baseline']['date'].nunique()} days)", "",
                "| Mode | MAE (Δ vs baseline) | RMSE (Δ) | MAPE | R² | daily-peak under |", "|---|---|---|---|---|---|"]
        for k, v in rows_.items():
            r = metrics(v["pred"].to_numpy(), v["actual"].to_numpy())
            pu = peak_underestimation(v)["peak_under_pct"]
            d = "" if k == "baseline" else f" ({100 * (r['MAE'] / o['MAE'] - 1):+.1f}%)"
            dr = "" if k == "baseline" else f" ({100 * (r['RMSE'] / o['RMSE'] - 1):+.1f}%)"
            out.append(f"| {k} | {r['MAE']:.1f}{d} | {r['RMSE']:.1f}{dr} | {r['MAPE']:.2f}% | {r['R2']:.4f} | {pu:+.1f}% |")

    days = pd.read_csv(DAYS, parse_dates=["date"])
    cat = day_category(days)
    dly = (m["baseline"][m["baseline"].station_id == MK].groupby("date")
           .agg(mae_baseline=("ae", "mean"), is_peak=("is_peak_hourly", "first")))
    dly["mae_calendar"] = m["calendar"][m["calendar"].station_id == MK].groupby("date")["ae"].mean()
    dly["diff"] = dly["mae_calendar"] - dly["mae_baseline"]
    dly["category"] = [cat.get(d, "no event") for d in dly.index]
    dly["week"] = [pd.Timestamp(d) - pd.Timedelta(days=pd.Timestamp(d).weekday()) for d in dly.index]
    dly.to_csv(OUT / "daily.csv", encoding="utf-8-sig")
    out += ["", "## Calendar vs baseline, Kaihin-Makuhari (A − B; weekly-block bootstrap 95% CI; t / Wilcoxon for reference)", "",
            "| days | MAE calendar | MAE baseline | diff [95% CI] | rel % [95% CI] | weeks | p t | p W | days calendar better |",
            "|---|---|---|---|---|---|---|---|---|"]
    for sub, keep in (("peak days", dly["is_peak"]), ("all days", pd.Series(True, index=dly.index)),
                      ("non-peak days", ~dly["is_peak"])):
        s = dly[keep.astype(bool)]
        bb = block_bootstrap(s["diff"].to_numpy(), s["mae_baseline"].to_numpy(), s["week"].to_numpy())
        pt = stats.ttest_rel(s["mae_calendar"], s["mae_baseline"]).pvalue if len(s) > 1 else np.nan
        pw = stats.wilcoxon(s["mae_calendar"], s["mae_baseline"]).pvalue if len(s) > 1 and (s["diff"] != 0).any() else np.nan
        out.append(f"| {sub} ({len(s)}) | {s.mae_calendar.mean():.1f} | {s.mae_baseline.mean():.1f} | "
                   f"{bb['diff']:+.1f} [{bb['diff_lo']:+.1f}, {bb['diff_hi']:+.1f}] | {bb['rel']:+.1f} "
                   f"[{bb['rel_lo']:+.1f}, {bb['rel_hi']:+.1f}] | {bb['n_weeks']} | {pt:.3f} | {pw:.3f} | "
                   f"{int((s['diff'] < 0).sum())}/{len(s)} |")
    out += ["", "## Kaihin-Makuhari peak days, one by one", "",
            "| date | day | category | MAE baseline | MAE calendar | diff |", "|---|---|---|---|---|---|"]
    for d, r in dly[dly["is_peak"]].iterrows():
        out.append(f"| {d} | {pd.Timestamp(d):%a} | {r.category} | {r.mae_baseline:.1f} | {r.mae_calendar:.1f} | "
                   f"{r['diff']:+.1f} |")
    out += ["", "## Kaihin-Makuhari MAE by day category (no tests)", "",
            "| category | days (peak) | baseline | calendar |", "|---|---|---|---|"]
    for c, g in dly.groupby("category"):
        out.append(f"| {c} | {len(g)} ({int(g.is_peak.sum())}) | {g.mae_baseline.mean():.1f} | {g.mae_calendar.mean():.1f} |")
    (OUT / "RESULTS.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
