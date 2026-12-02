"""
Step 4: which loss function? LightGBM with L1, L2 and Huber, each with the direct and
the residual target (6 variants). Everything else as in step 3: same features, same
folds and test hours, same interleaved-day cross-validation inside each training
period, early stopping on validation MAE, grid of num_leaves x min_data_in_leaf x lambda_l2.

  L1     objective regression_l1   predicts a conditional median
  L2     objective regression      predicts a conditional mean (less conservative on peaks)
  Huber  objective huber, alpha = 1000 people (squared below 1000, absolute above)

All 6 variants are reported on the test months. In addition a PRE-DECLARED rule picks
one variant per fold from training-period information only: lowest CV MAE; among
variants within 1 % of it, the lowest CV MAE on high hours (actual >= 1.3 x b).

Outputs (Baseline Model/Results/step4_loss/): pred_*.csv, tuning.csv, RESULTS_step4_loss.md
"""

from __future__ import annotations

import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import naive
from common import FOLDS, ROOT, load_crowd
from evaluate import compare_days, score
from features import HORIZON, make_features

HERE = Path(__file__).parent
OUT = HERE / "Results" / "step4_loss"
N_GROUPS, HIGH_RATIO, MAX_ROUNDS, PATIENCE = 5, 1.3, 3000, 100
BASE = dict(metric="l1", learning_rate=0.03, feature_fraction=0.9, bagging_fraction=1.0, bagging_freq=0,
            verbose=-1, seed=0, deterministic=True, force_col_wise=True, num_threads=8)
OBJECTIVES = {"L1": dict(objective="regression_l1"), "L2": dict(objective="regression"),
              "Huber": dict(objective="huber", alpha=1000.0)}
GRID = [dict(num_leaves=nl, min_data_in_leaf=md, lambda_l2=l2)
        for nl in (7, 15, 31) for md in (20, 60) for l2 in (0.0, 5.0)]
TARGETS = ["direct", "residual"]


def tgt(kind, y, b):
    return y if kind == "direct" else y - b


def back(kind, p, b):
    return p if kind == "direct" else b + p


def fit(params, X, y, rounds, Xv=None, yv=None):
    ds = lgb.Dataset(X, y, categorical_feature=["station_id", "day_type"], free_raw_data=False)
    if Xv is None:
        return lgb.train({**BASE, **params}, ds, num_boost_round=rounds)
    return lgb.train({**BASE, **params}, ds, num_boost_round=rounds,
                     valid_sets=[lgb.Dataset(Xv, yv, reference=ds)],
                     callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])


def tune(obj: dict, kind: str, X, y, b, dates):
    days = np.array(sorted(set(dates)))
    group = np.searchsorted(days, np.asarray(dates)) % N_GROUPS
    rows = []
    for gi, gp in enumerate(GRID):
        params = {**obj, **gp}
        maes, highs, iters = [], [], []
        for k in range(N_GROUPS):
            tr, va = group != k, group == k
            if kind == "residual":
                tr, va = tr & ~np.isnan(b), va & ~np.isnan(b)
            m = fit(params, X[tr], tgt(kind, y[tr], b[tr]), MAX_ROUNDS, X[va], tgt(kind, y[va], b[va]))
            err = np.abs(back(kind, m.predict(X[va], num_iteration=m.best_iteration), b[va]) - y[va])
            hi = ~np.isnan(b[va]) & (y[va] >= HIGH_RATIO * b[va])
            maes.append(err.mean())
            highs.append(err[hi].mean() if hi.any() else np.nan)
            iters.append(m.best_iteration)
        rows.append({**gp, "grid": gi, "cv_mae": np.mean(maes), "cv_mae_high": np.nanmean(highs),
                     "trees": int(round(np.mean(iters)))})
    t = pd.DataFrame(rows)
    near = t[t.cv_mae <= t.cv_mae.min() * 1.01]
    best = near.sort_values(["cv_mae_high", "cv_mae"]).iloc[0]
    t["chosen"] = t.grid == best.grid
    gp = {"num_leaves": int(best.num_leaves), "min_data_in_leaf": int(best.min_data_in_leaf),
          "lambda_l2": float(best.lambda_l2)}
    return {**obj, **gp}, int(best.trees), t, float(best.cv_mae), float(best.cv_mae_high)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    crowd = load_crowd()
    rows = crowd[["station_id", "datetime", "population", "date"]].reset_index(drop=True)
    X = make_features(crowd, rows[["station_id", "datetime"]], HORIZON)
    y = rows["population"].to_numpy(float)
    b = X["ref_target"].to_numpy(float)

    preds = {f"{o} {k}": [] for o in OBJECTIVES for k in TARGETS}
    rule_parts, tuning, fold_choice = [], [], []
    for f in FOLDS:
        tr, te = f.is_train(rows["datetime"]).to_numpy(), f.is_test(rows["datetime"]).to_numpy()
        Xtr, ytr, btr, dtr = X[tr].reset_index(drop=True), y[tr], b[tr], rows.loc[tr, "date"].to_numpy()
        cands = []
        for oname, obj in OBJECTIVES.items():
            for kind in TARGETS:
                params, trees, tab, cv, cvh = tune(obj, kind, Xtr, ytr, btr, dtr)
                tuning.append(tab.assign(fold=f.name, variant=f"{oname} {kind}"))
                keep = np.ones(len(ytr), bool) if kind == "direct" else ~np.isnan(btr)
                m = fit(params, Xtr[keep], tgt(kind, ytr[keep], btr[keep]), trees)
                p = back(kind, m.predict(X[te]), b[te])
                part = pd.DataFrame({"station_id": rows.loc[te, "station_id"].to_numpy(),
                                     "datetime": rows.loc[te, "datetime"].to_numpy(), "pred": p})
                name = f"{oname} {kind}"
                preds[name].append(part)
                cands.append((name, cv, cvh, part))
                print(f"  fold {f.name} {name:15s} cv_mae={cv:6.1f} cv_high={cvh:7.1f} trees={trees} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        c = pd.DataFrame([(n, cv, cvh) for n, cv, cvh, _ in cands], columns=["variant", "cv_mae", "cv_mae_high"])
        near = c[c.cv_mae <= c.cv_mae.min() * 1.01].sort_values(["cv_mae_high", "cv_mae"])
        pick = near.iloc[0].variant
        fold_choice.append({"fold": f.name, "picked": pick, **{f"cv {r.variant}": round(r.cv_mae, 1) for r in c.itertuples()}})
        rule_parts.append(next(part for n, _, _, part in cands if n == pick))

    preds = {k: pd.concat(v) for k, v in preds.items()}
    preds["rule-selected"] = pd.concat(rule_parts)
    for k, v in preds.items():
        v.to_csv(OUT / f"pred_{k.replace(' ', '_')}.csv", index=False, encoding="utf-8-sig")
    pd.concat(tuning).to_csv(OUT / "tuning.csv", index=False, encoding="utf-8-sig")
    report(crowd, preds, pd.DataFrame(fold_choice))
    print(f"done in {time.time() - t0:.0f}s")


def report(crowd, preds, fold_choice) -> None:
    pv4 = pd.read_csv(ROOT / "Event Model v4" / "A_all" / "Data" / "event_day_predictions_sig.csv",
                      parse_dates=["datetime"])
    models = {**preds, "LSTM v4 (10 seeds)": pv4[pv4["mode"] == "off"][["station_id", "datetime", "seed", "pred"]],
              "historical median": naive.historical_median(crowd), "same hour yesterday": naive.lag(24, crowd)}
    tabs = {n: score(p) for n, p in models.items()}
    subsets = ["all days", "peak days (hourly)", "evening 17-23h, peak days", "non-peak days (hourly)"]
    out = ["# 第四步：损失函数比较 / Step 4: loss functions (LightGBM, H = 24 h)", "",
           "Same features, folds, test hours and cross-validation as step 3. MAE / RMSE in people; "
           "`peak under` = daily-peak underestimation (positive = too low). Bold = best LightGBM variant per column.", ""]
    for sname in ["Kaihin-Makuhari", "Shin-Yokohama"]:
        out += [f"## {sname}", "", "| model | " + " | ".join(f"{s}: MAE / RMSE / peak under" for s in subsets) + " |",
                "|---|" + "---|" * len(subsets)]
        lgb_names = [n for n in models if n.split(" ")[0] in OBJECTIVES or n == "rule-selected"]
        best = {s: min(tabs[n][(tabs[n].station == sname) & (tabs[n].subset == s)].MAE.iloc[0] for n in lgb_names)
                for s in subsets}
        for n, t in tabs.items():
            cells = []
            for s in subsets:
                r = t[(t.station == sname) & (t.subset == s)].iloc[0]
                mae = f"**{r.MAE:.0f}**" if n in lgb_names and np.isclose(r.MAE, best[s]) else f"{r.MAE:.0f}"
                cells.append(f"{mae} / {r.RMSE:.0f} / {r.peak_under_pct:+.1f}%")
            out.append(f"| {n} | " + " | ".join(cells) + " |")
        out.append("")
    out += ["## 事先定好的选择规则选了谁 / What the pre-declared rule picked (training-period CV only)", "",
            "| fold | picked | " + " | ".join(c for c in fold_choice.columns if c.startswith("cv ")) + " |",
            "|---|---|" + "---|" * sum(c.startswith("cv ") for c in fold_choice.columns)]
    for r in fold_choice.itertuples(index=False):
        out.append("| " + " | ".join(str(v) for v in r) + " |")
    out += ["", "## 按天配对检验 / Day-level paired tests (A vs B, p one-sided A < B)", "",
            "| station | days | A | B | MAE A | MAE B | Δ | p (t) | p (Wilcoxon) | days A better |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for sid, sname in [(1, "Kaihin-Makuhari"), (0, "Shin-Yokohama")]:
        for a, bb in [("rule-selected", "LSTM v4 (10 seeds)"), ("rule-selected", "historical median"),
                      ("L2 direct", "L1 direct"), ("Huber direct", "L1 direct")]:
            for filt, lab in [(None, "all"), ("is_peak_hourly", "hourly peak")]:
                r = compare_days(models[a], models[bb], sid, filt)
                out.append(f"| {sname} | {lab} ({r['n_days']}) | {a} | {bb} | {r['mae_a']:.1f} | {r['mae_b']:.1f} | "
                           f"{r['delta_pct']:+.1f}% | {r['p_t_one_sided']:.3f} | {r['p_wilcoxon_two_sided']:.3f} | "
                           f"{r['days_a_better']}/{r['n_days']} |")
    (OUT / "RESULTS_step4_loss.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
