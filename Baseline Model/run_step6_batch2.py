"""
Step 6, batch 2: training procedure and structure of the LSTM (L1, L2, L3), and LightGBM
with the same chronological validation block. Settings are fixed in advance.

Training labels  : only those known when the fold's first test forecast is issued
                   (t <= first test hour - 24 h), as in batch 1.
Validation block : the last whole days of that period, 7 days for Aug, 14 for Sep and Oct:
                   Aug 7/24-7/30, Sep 8/17-8/30, Oct 9/16-9/29. Same block for both stations,
                   all seeds and LightGBM. Inner training labels are cut 24 h before the block.
LSTM epochs      : inner training runs 100 epochs; per seed, the best epoch under patience 10
                   (validation MAE in people, both stations); the fold uses the median over the
                   10 seeds; every seed is refit on all known rows with that number of epochs.
LightGBM         : 12-point grid, early stopping on the block (patience 100); lowest validation
                   MAE, ties within 1 % go to the simpler setting; refit on all known rows.
L0 validation    : L1's curve at epoch 50 (L0 = L1's network with 50 epochs fixed).

  python run_step6_batch2.py check      guards only
  python run_step6_batch2.py            guards + run
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from common import FOLDS, STATIONS, load_crowd
from evaluate import attach, compare_days, score
from features import HORIZON, make_features

HERE = Path(__file__).parent
B1 = HERE / "Results" / "step6_lstm" / "batch1_boundary"
OUT = HERE / "Results" / "step6_lstm" / "batch2_training"
SEEDS = list(range(42, 52))
WORKERS = 7
VAL_DAYS = {"Aug": 7, "Sep": 14, "Oct": 14}
MAX_EPOCHS, PATIENCE = 100, 10
LSTM_VERSIONS = ["L1", "L2", "L3"]
H = pd.Timedelta(hours=HORIZON)


# ------------------------------------------------------------------------------ splits
def val_bounds(f):
    end = f.test_start - H                                  # exclusive; last known label is `end` itself
    return end - pd.Timedelta(days=VAL_DAYS[f.name]), end


def masks(f, t: pd.Series) -> dict:
    v0, v1 = val_bounds(f)
    return {"known": f.label_known(t).to_numpy(), "inner": (t <= v0 - H).to_numpy(),
            "val": ((t >= v0) & (t < v1)).to_numpy(), "test": f.is_test(t).to_numpy()}


# -------------------------------------------------------------------------------- LSTM
def lstm_job(job):
    import torch

    import lstm
    torch.set_num_threads(2)
    phase, version, fi, seed, epochs = job
    s = lstm.build_samples(load_crowd())
    t, f, cfg = pd.Series(pd.to_datetime(s.target_time)), FOLDS[fi], lstm.VERSIONS[version]
    m = {k: np.where(v)[0] for k, v in masks(f, t).items()}
    t0 = time.time()
    if phase == "val":
        p = lstm.fit_predict(s, m["inner"], m["val"], seed, cfg, epochs, every_epoch=True)
        err, st = np.abs(p - s.y[m["val"]]), s.station[m["val"]]
        d = pd.DataFrame({"epoch": np.arange(1, epochs + 1), "val_mae": err.mean(axis=1),
                          "val_MK": err[:, st == 1].mean(axis=1), "val_SY": err[:, st == 0].mean(axis=1)})
    else:
        te = m["test"]
        d = pd.DataFrame({"station_id": s.station[te], "datetime": t.iloc[te].to_numpy(),
                          "pred": lstm.fit_predict(s, m["known"], te, seed, cfg, epochs)})
    return d.assign(version=version, fold=f.name, seed=seed, sec=time.time() - t0)


def pool(jobs, note):
    t0, out = time.time(), []
    with ProcessPoolExecutor(WORKERS) as ex:
        for i, d in enumerate(ex.map(lstm_job, jobs), 1):
            out.append(d)
            if i % 10 == 0 or i == len(jobs):
                print(f"  {note}: {i}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    return pd.concat(out, ignore_index=True)


def best_epoch(v: np.ndarray) -> int:
    """Best epoch (1-based) when training would stop after PATIENCE epochs without improvement."""
    best, at = np.inf, 0
    for i, x in enumerate(v, 1):
        if x < best:
            best, at = x, i
        elif i - at >= PATIENCE:
            break
    return at


# ---------------------------------------------------------------------------- LightGBM
def run_lgbm(crowd):
    from run_lgbm_step4_loss import GRID, MAX_ROUNDS, OBJECTIVES, back, fit, tgt
    rows = crowd[["station_id", "datetime", "population"]].reset_index(drop=True)
    X = make_features(crowd, rows[["station_id", "datetime"]], HORIZON)
    y, b, t, sid = rows["population"].to_numpy(float), X["ref_target"].to_numpy(float), rows["datetime"], rows["station_id"].to_numpy()
    preds, tabs = {}, []
    for kind in ("direct", "residual"):
        ok, parts = (np.ones(len(y), bool) if kind == "direct" else ~np.isnan(b)), []
        for f in FOLDS:
            m = masks(f, t)
            tr, va, kn, te = m["inner"] & ok, m["val"] & ok, m["known"] & ok, m["test"]
            g = []
            for gp in GRID:
                mod = fit({**OBJECTIVES["L1"], **gp}, X[tr].reset_index(drop=True), tgt(kind, y[tr], b[tr]), MAX_ROUNDS,
                          X[va].reset_index(drop=True), tgt(kind, y[va], b[va]))
                e = np.abs(back(kind, mod.predict(X[va], num_iteration=mod.best_iteration), b[va]) - y[va])
                g.append({**gp, "trees": mod.best_iteration, "val_mae": e.mean(),
                          "val_MK": e[sid[va] == 1].mean(), "val_SY": e[sid[va] == 0].mean()})
            g = pd.DataFrame(g)
            near = g[g.val_mae <= g.val_mae.min() * 1.01]
            best = near.sort_values(["num_leaves", "min_data_in_leaf", "lambda_l2"], ascending=[True, False, False]).iloc[0]
            g["chosen"] = g.index == best.name
            tabs.append(g.assign(fold=f.name, kind=kind))
            params = {**OBJECTIVES["L1"], "num_leaves": int(best.num_leaves),
                      "min_data_in_leaf": int(best.min_data_in_leaf), "lambda_l2": float(best.lambda_l2)}
            mod = fit(params, X[kn].reset_index(drop=True), tgt(kind, y[kn], b[kn]), int(best.trees))
            parts.append(rows.loc[te, ["station_id", "datetime"]].assign(pred=back(kind, mod.predict(X[te]), b[te])))
        preds[kind] = pd.concat(parts, ignore_index=True)
    return preds, pd.concat(tabs, ignore_index=True)


# ------------------------------------------------------------------------------ guards
def guards(crowd):
    import lstm
    # 1. the new generic trainer with L0's settings must reproduce the batch-1 L0 predictions
    L0 = pd.read_csv(B1 / "pred_L0.csv", parse_dates=["datetime"], encoding="utf-8-sig")
    r = pool([("refit", "L1", fi, 42, 50) for fi in range(3)], "guard 1")
    j = r.merge(L0, on=["station_id", "datetime", "seed"], suffixes=("", "_b1"))
    g1 = float((j.pred - j.pred_b1).abs().max()) if len(j) == 4416 else float("nan")
    # 2. inner training data must not depend on anything after (validation start - 24 h); the
    #    validation labels themselves must be known at the first test origin
    rng, res = np.random.default_rng(1), []
    for f in FOLDS:
        v0, v1 = val_bounds(f)
        bad = crowd.copy()
        bad["population"] = bad["population"].astype(float)
        after = bad["datetime"] > v0 - H
        bad.loc[after, "population"] = rng.uniform(1e6, 1e7, int(after.sum()))
        s0, s1 = lstm.build_samples(crowd), lstm.build_samples(bad)
        t = pd.Series(pd.to_datetime(s0.target_time))
        m = masks(f, t)
        i = m["inner"]
        k = masks(f, crowd["datetime"])["inner"]
        rows = crowd[["station_id", "datetime"]]
        X0, X1 = (make_features(c, rows)[k].astype(float).to_numpy() for c in (crowd, bad))
        res.append({"fold": f.name, "inner_last_label": t[i].max(), "val_first": t[m["val"]].min(),
                    "val_last": t[m["val"]].max(), "known_last_label": t[m["known"]].max(),
                    "first_test_origin": f.test_start - H,
                    "lstm_inner_rows": int(i.sum()), "lstm_val_rows": int(m["val"].sum()),
                    "lstm_known_rows": int(m["known"].sum()),
                    "unchanged": bool(np.array_equal(s0.pop[i], s1.pop[i]) and np.array_equal(s0.y[i], s1.y[i])
                                      and np.allclose(X0, X1, equal_nan=True, rtol=0, atol=1e-9)
                                      and (t[m["val"]].max() <= f.test_start - H))})
    g2 = pd.DataFrame(res)
    print("guard 1 (generic trainer vs batch-1 L0, max |diff|):", g1)
    print("guard 2 (splits; inner training data unchanged by future overwrite):")
    print(g2.to_string(index=False), flush=True)
    return g1, g2


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    crowd = load_crowd()
    g1, g2 = guards(crowd)
    if "check" in sys.argv:
        return
    if not (g1 < 1e-6 and g2.unchanged.all()):
        raise SystemExit("a guard failed; not running batch 2")

    lg, lgtab = run_lgbm(crowd)
    for k, p in lg.items():
        p.to_csv(OUT / f"pred_lgbm_L1_{k}.csv", index=False, encoding="utf-8-sig")
    lgtab.to_csv(OUT / "lgbm_tuning.csv", index=False, encoding="utf-8-sig")
    print(f"LightGBM done ({time.time() - t0:.0f}s)", flush=True)

    curves = pool([("val", v, fi, s, MAX_EPOCHS) for v in LSTM_VERSIONS for fi in (2, 1, 0) for s in SEEDS], "validation")
    curves.to_csv(OUT / "val_curves.csv", index=False, encoding="utf-8-sig")
    be = (curves.sort_values("epoch").groupby(["version", "fold", "seed"])["val_mae"]
          .apply(lambda v: best_epoch(v.to_numpy())).rename("best_epoch").reset_index())
    med = be.groupby(["version", "fold"])["best_epoch"].median().round().astype(int).rename("epochs").reset_index()
    be.merge(med).to_csv(OUT / "epochs.csv", index=False, encoding="utf-8-sig")
    print(med.pivot(index="version", columns="fold", values="epochs"), flush=True)

    ep = {(r.version, r.fold): int(r.epochs) for r in med.itertuples()}
    new = pool([("refit", v, fi, s, ep[(v, FOLDS[fi].name)]) for v in LSTM_VERSIONS for fi in (2, 1, 0) for s in SEEDS],
               "refit")
    preds = {}
    for v, d in new.groupby("version"):
        preds[v] = d[["station_id", "datetime", "seed", "pred"]]
        preds[v].to_csv(OUT / f"pred_{v}.csv", index=False, encoding="utf-8-sig")
    report(curves, be, ep, lg, lgtab, preds, g1, g2)
    print(f"done in {time.time() - t0:.0f}s")


# ------------------------------------------------------------------------------ report
def seed_mae(p, sid, flt):
    m = attach(p)
    m = m[m.station_id == sid]
    if flt:
        m = m[m[flt]]
    return m.groupby("seed")["ae"].mean().to_numpy()


def compare_line(models, a, b, sid, flt, lab):
    r = compare_days(models[a], models[b], sid, flt)
    sa, sb = seed_mae(models[a], sid, flt), seed_mae(models[b], sid, flt)
    if len(sa) > 1 and len(sb) > 1:
        ps = stats.ttest_ind(sa, sb, equal_var=False).pvalue
    elif len(sa) > 1 or len(sb) > 1:
        ps = stats.ttest_1samp(sa, sb[0]).pvalue if len(sa) > 1 else stats.ttest_1samp(sb, sa[0]).pvalue
    else:
        ps = np.nan
    return (f"| {STATIONS[sid]} | {lab} ({r['n_days']}) | {a} | {b} | {r['mae_a']:.1f} | {r['mae_b']:.1f} | "
            f"{r['delta_pct']:+.1f}% | {r['p_t_two_sided']:.3f} | {r['p_wilcoxon_two_sided']:.3f} | "
            f"{ps:.3f} | {r['days_a_better']}/{r['n_days']} |")


def report(curves, be, ep, lg, lgtab, preds, g1, g2):
    rd = lambda n: pd.read_csv(B1 / n, parse_dates=["datetime"], encoding="utf-8-sig")
    models = {"L0 (50 epochs)": rd("pred_L0.csv"), **preds, "LightGBM direct": lg["direct"],
              "LightGBM residual": lg["residual"], "historical median": rd("pred_historical_median.csv")}
    base = "L0 (50 epochs)"
    out = ["# Step 6, batch 2: training procedure and structure (L1-L3), same validation for LightGBM", "",
           f"- guard: generic trainer with L0 settings vs batch-1 L0 (seed 42), max |diff| {g1:.2e}", "",
           "## Splits", "", "| fold | inner training to | validation | training to (refit) | first test origin | inner rows | "
           "validation rows | refit rows | guard |", "|---|---|---|---|---|---|---|---|---|"]
    for r in g2.itertuples():
        out.append(f"| {r.fold} | {r.inner_last_label} | {r.val_first:%m-%d %H} .. {r.val_last:%m-%d %H} | {r.known_last_label} | "
                   f"{r.first_test_origin} | {r.lstm_inner_rows} | {r.lstm_val_rows} | {r.lstm_known_rows} | {r.unchanged} |")
    out += ["", "## Epochs: best per seed (patience 10), median used for the refit", "",
            "| version | fold | min | median (used) | max | seeds at the 100-epoch limit |", "|---|---|---|---|---|---|"]
    for (v, f), d in be.groupby(["version", "fold"], sort=False):
        out.append(f"| {v} | {f} | {d.best_epoch.min()} | {ep[(v, f)]} | {d.best_epoch.max()} | {(d.best_epoch == MAX_EPOCHS).sum()} |")
    out += ["", "## Validation MAE (people; LSTM: mean over 10 seeds at the epochs used). No test data involved.", "",
            "| model | " + " | ".join(f.name for f in FOLDS) + " | mean | MK mean | SY mean |", "|---|---|---|---|---|---|---|"]
    val = {}
    for v in ["L0", *LSTM_VERSIONS]:
        for f in FOLDS:
            e = 50 if v == "L0" else ep[(v, f.name)]
            c = curves[(curves.version == ("L1" if v == "L0" else v)) & (curves.fold == f.name) & (curves.epoch == e)]
            val[(v, f.name)] = c[["val_mae", "val_MK", "val_SY"]].mean().to_numpy()
    for kind in ("direct", "residual"):
        for f in FOLDS:
            c = lgtab[(lgtab.kind == kind) & (lgtab.fold == f.name) & lgtab.chosen]
            val[(f"LightGBM {kind}", f.name)] = c[["val_mae", "val_MK", "val_SY"]].iloc[0].to_numpy()
    for v in ["L0", *LSTM_VERSIONS, "LightGBM direct", "LightGBM residual"]:
        a = np.array([val[(v, f.name)] for f in FOLDS], float)
        out.append(f"| {v} | " + " | ".join(f"{x:.1f}" for x in a[:, 0]) + f" | {a[:, 0].mean():.1f} | {a[:, 1].mean():.1f} | {a[:, 2].mean():.1f} |")
    out += ["", "## LightGBM settings chosen", "", "| target | fold | leaves | min data | lambda | trees | validation MAE |",
            "|---|---|---|---|---|---|---|"]
    for r in lgtab[lgtab.chosen].itertuples():
        out.append(f"| {r.kind} | {r.fold} | {r.num_leaves} | {r.min_data_in_leaf} | {r.lambda_l2} | {r.trees} | {r.val_mae:.1f} |")
    tabs = {n: score(p) for n, p in models.items()}
    for st in ("Kaihin-Makuhari", "Shin-Yokohama"):
        for sub in ("all days", "peak days (hourly)", "non-peak days (hourly)"):
            get = lambda n: tabs[n][(tabs[n].station == st) & (tabs[n].subset == sub)].iloc[0]
            o = get(base)
            out += ["", f"## Test: {st}, {sub} ({o.n_days} days)", "",
                    "| Mode | MAE (Δ vs L0) | RMSE (Δ) | MAPE | R² | daily-peak under |", "|---|---|---|---|---|---|"]
            for n in models:
                r = get(n)
                sd = f" ± {r.MAE_std:.0f}" if r.MAE_std > 0 else ""
                d = "" if n == base else f" ({100 * (r.MAE / o.MAE - 1):+.1f}%)"
                dr = "" if n == base else f" ({100 * (r.RMSE / o.RMSE - 1):+.1f}%)"
                out.append(f"| {n} | {r.MAE:.1f}{sd}{d} | {r.RMSE:.1f}{dr} | {r.MAPE:.2f}% | {r.R2:.4f} | {r.peak_under_pct:+.1f}% |")
    out += ["", "## Paired tests (two-sided). `p seeds`: Welch t-test over seeds (LSTM vs LSTM) or one-sample t-test against "
            "the deterministic model. A difference counts only if days AND seeds agree.", "",
            "| station | days | A | B | MAE A | MAE B | delta | p days (t) | p days (Wilcoxon) | p seeds | days A better |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    pairs = [("L1", base), ("L2", "L1"), ("L3", "L2"), ("L3", base), ("L3", "LightGBM direct"),
             ("L3", "LightGBM residual"), ("LightGBM residual", "historical median")]
    for sid in (1, 0):
        for flt, lab in ((None, "all"), ("is_peak_hourly", "hourly peak")):
            out += [compare_line(models, a, b, sid, flt, lab) for a, b in pairs]
    (OUT / "RESULTS_batch2.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
