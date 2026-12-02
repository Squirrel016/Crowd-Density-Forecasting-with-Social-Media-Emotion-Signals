"""
Step 6, batch 1: correct the training boundary; nothing else changes.

Old rule  training label t <  first test hour                (steps 3-5, v4)
New rule  training label t <= first test hour - 24 h         (Fold.label_known)
          = only labels already known when the fold's first test forecast is issued.

  1. guard  new LSTM script + old rule must reproduce the v4 predictions (seed 42, 3 folds)
  2. guard  LightGBM refit + old rule must reproduce the step-4 predictions
  3. guard  labels: overwrite all crowd after the first test origin; the training data must
            not change under the new rule (and must change under the old rule)
  4. run    L0 (10 seeds), LightGBM L1 direct / residual (step-4 settings, refit only),
            historical median, all with the new rule; compare with the old rule

  python run_step6_batch1.py check      guards only
  python run_step6_batch1.py            guards + run
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")  # as in Event Model v4/run_split.py
os.environ.setdefault("MKL_NUM_THREADS", "2")

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import naive
from common import FOLDS, ROOT, load_crowd, test_targets
from evaluate import compare_days, score
from features import HORIZON, make_features

HERE = Path(__file__).parent
OUT = HERE / "Results" / "step6_lstm" / "batch1_boundary"
SEEDS = list(range(42, 52))
WORKERS = 7
V4 = ROOT / "Event Model v4" / "A_all" / "Data" / "event_day_predictions_sig.csv"
RULES = {"old": lambda f, t: f.is_train(t), "new": lambda f, t: f.label_known(t)}


# -------------------------------------------------------------------------------- LSTM
def lstm_job(job):
    import torch

    import lstm
    torch.set_num_threads(2)
    rule, fi, seed = job
    s = lstm.build_samples(load_crowd())
    t = pd.Series(pd.to_datetime(s.target_time))
    f = FOLDS[fi]
    tr, te = np.where(RULES[rule](f, t))[0], np.where(f.is_test(t))[0]
    t0 = time.time()
    p = lstm.train_l0(s, tr, te, seed)
    return pd.DataFrame({"rule": rule, "fold": f.name, "seed": seed, "station_id": s.station[te],
                         "datetime": t.iloc[te].to_numpy(), "pred": p, "n_train": len(tr), "sec": time.time() - t0})


def run_lstm(jobs):
    with ProcessPoolExecutor(WORKERS) as ex:
        out = []
        for d in ex.map(lstm_job, jobs):
            out.append(d)
            print(f"  LSTM {d.rule[0]} {d.fold[0]} seed {d.seed[0]}: {d.n_train[0]} training rows, {d.sec[0]:.0f}s",
                  flush=True)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------- LightGBM
def run_lgbm(crowd, rule):
    from run_lgbm_step4_loss import OBJECTIVES, back, fit, tgt
    tab = pd.read_csv(HERE / "Results" / "step4_loss" / "tuning.csv", encoding="utf-8-sig")
    tab = tab[tab.chosen]
    rows = crowd[["station_id", "datetime", "population"]].reset_index(drop=True)
    X = make_features(crowd, rows[["station_id", "datetime"]], HORIZON)
    y, b = rows["population"].to_numpy(float), X["ref_target"].to_numpy(float)
    res = {}
    for kind in ("direct", "residual"):
        parts = []
        for f in FOLDS:
            c = tab[(tab.fold == f.name) & (tab.variant == f"L1 {kind}")].iloc[0]
            params = {**OBJECTIVES["L1"], "num_leaves": int(c.num_leaves),
                      "min_data_in_leaf": int(c.min_data_in_leaf), "lambda_l2": float(c.lambda_l2)}
            tr = RULES[rule](f, rows["datetime"]).to_numpy()
            if kind == "residual":
                tr = tr & ~np.isnan(b)
            te = f.is_test(rows["datetime"]).to_numpy()
            m = fit(params, X[tr].reset_index(drop=True), tgt(kind, y[tr], b[tr]), int(c.trees))
            parts.append(rows.loc[te, ["station_id", "datetime"]].assign(pred=back(kind, m.predict(X[te]), b[te])))
        res[kind] = pd.concat(parts, ignore_index=True)
    return res


def median(crowd, rule):
    test, parts = test_targets(crowd), []
    for f in FOLDS:
        base = (crowd[RULES[rule](f, crowd["datetime"])]
                .groupby(["station_id", "day_type", "hour"])["population"].median().rename("pred"))
        t = test[test["fold"] == f.name].join(base, on=["station_id", "day_type", "hour"])
        parts.append(t[["station_id", "datetime", "pred"]])
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------------------ guards
def label_guard(crowd):
    """Overwrite all crowd after each fold's first test origin; compare the training data."""
    import lstm
    rng = np.random.default_rng(0)
    res = []
    rows0 = crowd[["station_id", "datetime", "population"]].reset_index(drop=True)
    for f in FOLDS:
        origin = f.test_start - pd.Timedelta(hours=HORIZON)
        bad = crowd.copy()
        after = bad["datetime"] > origin
        bad["population"] = bad["population"].astype(float)
        bad.loc[after, "population"] = rng.uniform(1e6, 1e7, int(after.sum()))
        s0, s1 = lstm.build_samples(crowd), lstm.build_samples(bad)
        t = pd.Series(pd.to_datetime(s0.target_time))
        rows1 = bad[["station_id", "datetime", "population"]].reset_index(drop=True)
        X0 = make_features(crowd, rows0[["station_id", "datetime"]]).astype(float).to_numpy()
        X1 = make_features(bad, rows1[["station_id", "datetime"]]).astype(float).to_numpy()
        for rule in RULES:
            i = RULES[rule](f, t).to_numpy()
            same_lstm = np.array_equal(s0.pop[i], s1.pop[i]) and np.array_equal(s0.y[i], s1.y[i])
            j = RULES[rule](f, rows0["datetime"]).to_numpy()
            same_lgbm = (np.allclose(X0[j], X1[j], equal_nan=True, rtol=0, atol=1e-9)
                         and np.array_equal(rows0.population[j].to_numpy(float), rows1.population[j].to_numpy(float)))
            res.append({"fold": f.name, "rule": rule, "first_test_origin": origin, "last_training_label": t[i].max(),
                        "lstm_rows": int(i.sum()), "lgbm_rows": int(j.sum()),
                        "lstm_unchanged": same_lstm, "lgbm_unchanged": same_lgbm})
    return pd.DataFrame(res)


def guards(crowd):
    v4 = pd.read_csv(V4, parse_dates=["datetime"], encoding="utf-8-sig")
    v4 = v4[v4["mode"] == "off"][["station_id", "datetime", "seed", "pred"]]
    r = run_lstm([("old", fi, 42) for fi in range(3)])
    j = r.merge(v4, on=["station_id", "datetime", "seed"], suffixes=("", "_v4"))
    d = (j.pred - j.pred_v4).abs()
    g1 = {"rows": len(j), "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean())}
    g2 = {}
    for kind, p in run_lgbm(crowd, "old").items():
        o = pd.read_csv(HERE / "Results" / "step4_loss" / f"pred_L1_{kind}.csv", parse_dates=["datetime"],
                        encoding="utf-8-sig")
        k = p.merge(o, on=["station_id", "datetime"], suffixes=("", "_old"))
        g2[kind] = float((k.pred - k.pred_old).abs().max()) if len(k) == len(o) == 4416 else float("nan")
    nm = naive.historical_median(crowd).merge(median(crowd, "old"), on=["station_id", "datetime"])
    g2["median"] = float((nm.pred_x - nm.pred_y).abs().max())
    g3 = label_guard(crowd)
    print("guard 1 (LSTM old rule vs v4, seed 42):", g1)
    print("guard 2 (max |difference| to step 4 / naive.py, old rule):", g2)
    print("guard 3 (training data unchanged by future overwrite):")
    print(g3.to_string(index=False), flush=True)
    return g1, g2, g3, v4


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    crowd = load_crowd()
    g1, g2, g3, v4 = guards(crowd)
    print(f"guards done in {time.time() - t0:.0f}s", flush=True)
    if "check" in sys.argv:
        return
    ok = (g1["rows"] == 4416 and g1["max_abs_diff"] < 1.0 and all(v < 1e-6 for v in g2.values())
          and g3[g3.rule == "new"][["lstm_unchanged", "lgbm_unchanged"]].all().all())
    if not ok:
        raise SystemExit("a guard failed; not running batch 1")
    new = run_lstm([("new", fi, s) for fi in range(3) for s in SEEDS])
    new.drop(columns=["rule", "n_train", "sec"]).to_csv(OUT / "pred_L0.csv", index=False, encoding="utf-8-sig")
    lg_old, lg_new = run_lgbm(crowd, "old"), run_lgbm(crowd, "new")
    for k, p in lg_new.items():
        p.to_csv(OUT / f"pred_lgbm_L1_{k}.csv", index=False, encoding="utf-8-sig")
    med_new = median(crowd, "new")
    med_new.to_csv(OUT / "pred_historical_median.csv", index=False, encoding="utf-8-sig")
    pairs = {"LSTM L0": (v4, new[["station_id", "datetime", "seed", "pred"]]),
             "LightGBM L1 direct": (lg_old["direct"], lg_new["direct"]),
             "LightGBM L1 residual": (lg_old["residual"], lg_new["residual"]),
             "historical median": (median(crowd, "old"), med_new)}
    report(pairs, g1, g2, g3)
    print(f"done in {time.time() - t0:.0f}s")


def report(pairs, g1, g2, g3):
    out = ["# Step 6, batch 1: corrected training boundary", "",
           "Old: label time < first test hour. New: label time <= first test hour - 24 h.", "",
           f"- LSTM script with the old rule vs v4 (seed 42, {g1['rows']} rows): max |diff| "
           f"{g1['max_abs_diff']:.6f} people, mean {g1['mean_abs_diff']:.6f}",
           f"- LightGBM / median with the old rule vs saved results, max |diff|: {g2}", "", "## Label guard", "",
           "| fold | rule | first test origin | last training label | LSTM rows | LightGBM rows | "
           "LSTM unchanged | LightGBM unchanged |", "|---|---|---|---|---|---|---|---|"]
    for r in g3.itertuples():
        out.append(f"| {r.fold} | {r.rule} | {r.first_test_origin} | {r.last_training_label} | {r.lstm_rows} | "
                   f"{r.lgbm_rows} | {r.lstm_unchanged} | {r.lgbm_unchanged} |")
    tabs = {(n, w): score(p[i]) for n, p in pairs.items() for i, w in enumerate(("old", "new"))}
    for st in ("Kaihin-Makuhari", "Shin-Yokohama"):
        for sub in ("all days", "peak days (hourly)", "non-peak days (hourly)"):
            out += ["", f"## {st}, {sub}", "", "| Mode | MAE (Δ vs old) | RMSE (Δ) | MAPE | R² |", "|---|---|---|---|---|"]
            for n in pairs:
                o, w = [tabs[(n, k)][lambda t: (t.station == st) & (t.subset == sub)].iloc[0] for k in ("old", "new")]
                out.append(f"| {n} old | {o.MAE:.1f} | {o.RMSE:.1f} | {o.MAPE:.2f}% | {o.R2:.4f} |")
                out.append(f"| {n} new | {w.MAE:.1f} ({100 * (w.MAE / o.MAE - 1):+.2f}%) | {w.RMSE:.1f} "
                           f"({100 * (w.RMSE / o.RMSE - 1):+.2f}%) | {w.MAPE:.2f}% | {w.R2:.4f} |")
    out += ["", "## Day-level paired tests, new vs old (two-sided)", "",
            "| station | days | model | MAE new | MAE old | delta | p (t) | p (Wilcoxon) | days new better |",
            "|---|---|---|---|---|---|---|---|---|"]
    for sid, st in ((1, "Kaihin-Makuhari"), (0, "Shin-Yokohama")):
        for flt, lab in ((None, "all"), ("is_peak_hourly", "hourly peak")):
            for n, (o, w) in pairs.items():
                r = compare_days(w, o, sid, flt)
                out.append(f"| {st} | {lab} ({r['n_days']}) | {n} | {r['mae_a']:.1f} | {r['mae_b']:.1f} | "
                           f"{r['delta_pct']:+.2f}% | {r['p_t_two_sided']:.3f} | {r['p_wilcoxon_two_sided']:.3f} | "
                           f"{r['days_a_better']}/{r['n_days']} |")
    (OUT / "RESULTS_batch1.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
