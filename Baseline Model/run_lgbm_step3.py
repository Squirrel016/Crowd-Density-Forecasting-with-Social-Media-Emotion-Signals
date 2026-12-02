"""
Step 3: LightGBM baseline (H = 24 h), two targets, compared with the existing methods.

Targets
  direct    y                    restored as the prediction itself         (main experiment)
  residual  y - b, b = ref_target restored as b + prediction                (first supplement)
Both use the L1 objective (aligned with MAE in people). Rows without b (early July)
are kept for `direct` and dropped for `residual`; every test row has b.

Model selection, per outer fold (test Aug / Sep / Oct), on the fold's TRAINING period only:
  - training days are split into 5 interleaved groups (day index mod 5, whole days)
  - every grid point is trained on 4 groups with early stopping on the 5th (5 rotations)
  - choose the grid point with the lowest mean validation MAE; among grid points within
    1 % of that best, prefer the one with the lowest validation MAE on "high" hours
    (actual >= 1.3 x b), so the choice does not trade peaks away for quiet hours
  - number of trees = mean of the 5 best iterations
  - refit on the whole training period, predict the test month
The test month is never used for any choice. Features are point-in-time (features.py),
so they need no recomputation inside the cross-validation.

Outputs (Baseline Model/Results/step3/): pred_*.csv, tuning.csv, importance.csv, RESULTS_step3.md
"""

from __future__ import annotations

import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import naive
from common import FOLDS, ROOT, STATIONS, load_crowd
from evaluate import compare_days, score, to_markdown
from features import HORIZON, feature_columns, make_features

HERE = Path(__file__).parent
OUT = HERE / "Results" / "step3"
N_GROUPS = 5
HIGH_RATIO = 1.3
BASE_PARAMS = dict(objective="regression_l1", metric="l1", learning_rate=0.03, feature_fraction=0.9,
                   bagging_fraction=1.0, bagging_freq=0, verbose=-1, seed=0, deterministic=True,
                   force_col_wise=True, num_threads=8)
GRID = [dict(num_leaves=nl, min_data_in_leaf=md, lambda_l2=l2)
        for nl in (7, 15, 31) for md in (20, 60) for l2 in (0.0, 5.0)]
MAX_ROUNDS, PATIENCE = 3000, 100


def target_of(kind: str, y: np.ndarray, b: np.ndarray) -> np.ndarray:
    return y if kind == "direct" else y - b


def restore(kind: str, p: np.ndarray, b: np.ndarray) -> np.ndarray:
    return p if kind == "direct" else b + p


def fit(params: dict, X, y, rounds: int, X_val=None, y_val=None):
    ds = lgb.Dataset(X, y, categorical_feature=["station_id", "day_type"], free_raw_data=False)
    if X_val is None:
        return lgb.train({**BASE_PARAMS, **params}, ds, num_boost_round=rounds)
    dv = lgb.Dataset(X_val, y_val, reference=ds)
    return lgb.train({**BASE_PARAMS, **params}, ds, num_boost_round=rounds, valid_sets=[dv],
                     callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])


def tune(kind: str, X: pd.DataFrame, y: np.ndarray, b: np.ndarray, dates: np.ndarray) -> tuple[dict, int, pd.DataFrame]:
    days = np.array(sorted(set(dates)))
    group = np.searchsorted(days, np.asarray(dates)) % N_GROUPS  # interleaved whole days
    rows = []
    for gi, params in enumerate(GRID):
        maes, highs, iters = [], [], []
        for k in range(N_GROUPS):
            tr, va = group != k, group == k
            if kind == "residual":
                tr &= ~np.isnan(b)
                va &= ~np.isnan(b)
            m = fit(params, X[tr], target_of(kind, y[tr], b[tr]), MAX_ROUNDS,
                    X[va], target_of(kind, y[va], b[va]))
            p = restore(kind, m.predict(X[va], num_iteration=m.best_iteration), b[va])
            err = np.abs(p - y[va])
            hi = ~np.isnan(b[va]) & (y[va] >= HIGH_RATIO * b[va])
            maes.append(err.mean())
            highs.append(err[hi].mean() if hi.any() else np.nan)
            iters.append(m.best_iteration)
        rows.append({**params, "grid": gi, "cv_mae": np.mean(maes), "cv_mae_high": np.nanmean(highs),
                     "trees": int(round(np.mean(iters)))})
    t = pd.DataFrame(rows)
    near = t[t.cv_mae <= t.cv_mae.min() * 1.01]
    best = near.sort_values(["cv_mae_high", "cv_mae"]).iloc[0]
    params = {k: best[k] for k in ("num_leaves", "min_data_in_leaf", "lambda_l2")}
    params = {"num_leaves": int(params["num_leaves"]), "min_data_in_leaf": int(params["min_data_in_leaf"]),
              "lambda_l2": float(params["lambda_l2"])}
    t["chosen"] = t.grid == best.grid
    return params, int(best.trees), t


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    crowd = load_crowd()
    rows = crowd[["station_id", "datetime", "population", "date"]].reset_index(drop=True)
    X_all = make_features(crowd, rows[["station_id", "datetime"]], HORIZON)
    y_all = rows["population"].to_numpy(dtype=float)
    b_all = X_all["ref_target"].to_numpy(dtype=float)
    print(f"features: {X_all.shape}, built in {time.time() - t0:.0f}s")

    preds = {"direct": [], "residual": []}
    tuning, importance = [], []
    for f in FOLDS:
        tr = f.is_train(rows["datetime"]).to_numpy()
        te = f.is_test(rows["datetime"]).to_numpy()
        for kind in preds:
            Xtr, ytr, btr, dtr = X_all[tr], y_all[tr], b_all[tr], rows.loc[tr, "date"].to_numpy()
            params, trees, tab = tune(kind, Xtr.reset_index(drop=True), ytr, btr, dtr)
            tab.insert(0, "fold", f.name)
            tab.insert(1, "target", kind)
            tuning.append(tab)
            keep = np.ones(len(ytr), bool) if kind == "direct" else ~np.isnan(btr)
            m = fit(params, Xtr[keep], target_of(kind, ytr[keep], btr[keep]), trees)
            p = restore(kind, m.predict(X_all[te]), b_all[te])
            preds[kind].append(pd.DataFrame({"station_id": rows.loc[te, "station_id"].to_numpy(),
                                             "datetime": rows.loc[te, "datetime"].to_numpy(), "pred": p}))
            importance.append(pd.DataFrame({"fold": f.name, "target": kind, "feature": X_all.columns,
                                            "gain": m.feature_importance("gain")}))
            print(f"  fold {f.name} {kind:8s} params={params} trees={trees} "
                  f"train_rows={int(keep.sum())} ({time.time() - t0:.0f}s)")

    for kind, parts in preds.items():
        pd.concat(parts).to_csv(OUT / f"pred_lgbm_{kind}.csv", index=False, encoding="utf-8-sig")
    tuning = pd.concat(tuning)
    tuning.to_csv(OUT / "tuning.csv", index=False, encoding="utf-8-sig")
    importance = pd.concat(importance)
    importance.to_csv(OUT / "importance.csv", index=False, encoding="utf-8-sig")
    report(crowd, {k: pd.concat(v) for k, v in preds.items()}, tuning, importance)
    print(f"done in {time.time() - t0:.0f}s")


def report(crowd, preds, tuning, importance) -> None:
    pv4 = pd.read_csv(ROOT / "Event Model v4" / "A_all" / "Data" / "event_day_predictions_sig.csv",
                      parse_dates=["datetime"])
    models = {
        "LightGBM direct": preds["direct"],
        "LightGBM residual": preds["residual"],
        "LSTM v4 (10 seeds)": pv4[pv4["mode"] == "off"][["station_id", "datetime", "seed", "pred"]],
        "historical median": naive.historical_median(crowd),
        "same hour yesterday": naive.lag(24, crowd),
        "same hour last week": naive.lag(168, crowd),
    }
    tabs = {n: score(p) for n, p in models.items()}
    subsets = ["all days", "peak days (hourly)", "non-peak days (hourly)", "evening 17-23h, peak days",
               "event days (p80)", "normal days (p80)"]
    out = ["# 第三步：LightGBM 基准 / Step 3: LightGBM baseline (H = 24 h)", "",
           "Common test set: every hour of Aug–Oct 2026 at both stations (walk-forward folds). "
           "LightGBM is deterministic (one model per fold); LSTM is the mean ± std over 10 seeds. "
           "`daily-peak under` = how far the forecast's daily maximum is below the actual one "
           "(positive = underestimation); `peak-hour under` = the same at the hour of the actual peak.", ""]
    for sid, sname in [(1, "Kaihin-Makuhari"), (0, "Shin-Yokohama")]:
        out += [f"## {sname}", ""]
        for sub in subsets:
            out += [f"### {sub}", "", "| model | days | MAE | RMSE | MAPE | R² | daily-peak under | peak-hour under |",
                    "|---|---|---|---|---|---|---|---|"]
            for n, t in tabs.items():
                r = t[(t.station == sname) & (t.subset == sub)].iloc[0]
                sd = f" ± {r.MAE_std:.1f}" if r.MAE_std > 0 else ""
                out.append(f"| {n} | {r.n_days} | {r.MAE:.1f}{sd} | {r.RMSE:.1f} | {r.MAPE:.2f}% | {r.R2:.4f} | "
                           f"{r.peak_under_pct:+.1f}% | {r.peak_hour_under_pct:+.1f}% |")
            out.append("")

    out += ["## 按天配对检验 / Day-level paired tests (A vs B; Δ = A relative to B; p one-sided: A < B)", "",
            "| station | days | A | B | MAE A | MAE B | Δ | p (t) | p (Wilcoxon, two-sided) | days A better |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    pairs = [("LightGBM direct", "LSTM v4 (10 seeds)"), ("LightGBM direct", "historical median"),
             ("LightGBM direct", "same hour yesterday"), ("LightGBM residual", "LightGBM direct")]
    for sid, sname in [(1, "Kaihin-Makuhari"), (0, "Shin-Yokohama")]:
        for a, b in pairs:
            for filt, lab in [(None, "all"), ("is_peak_hourly", "hourly peak")]:
                r = compare_days(models[a], models[b], sid, filt)
                out.append(f"| {sname} | {lab} ({r['n_days']}) | {a} | {b} | {r['mae_a']:.1f} | {r['mae_b']:.1f} | "
                           f"{r['delta_pct']:+.1f}% | {r['p_t_one_sided']:.3f} | {r['p_wilcoxon_two_sided']:.3f} | "
                           f"{r['days_a_better']}/{r['n_days']} |")
    out.append("")

    ch = tuning[tuning.chosen]
    out += ["## 选出的参数 / Chosen settings (cross-validation inside each training period)", "",
            "| fold | target | num_leaves | min_data_in_leaf | lambda_l2 | trees | CV MAE | CV MAE (high hours) |",
            "|---|---|---|---|---|---|---|---|"]
    for r in ch.itertuples():
        out.append(f"| {r.fold} | {r.target} | {r.num_leaves} | {r.min_data_in_leaf} | {r.lambda_l2} | {r.trees} | "
                   f"{r.cv_mae:.1f} | {r.cv_mae_high:.1f} |")
    imp = importance[importance.target == "direct"].groupby("feature")["gain"].sum()
    imp = (100 * imp / imp.sum()).sort_values(ascending=False)
    out += ["", "## 特征重要性 / Feature importance (direct model, gain share summed over folds)", "",
            "| feature | share |", "|---|---|"] + [f"| `{k}` | {v:.1f}% |" for k, v in imp.items()]
    (OUT / "RESULTS_step3.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
