"""
Step 6, batch 3: information and objective of the LSTM (L4, L5, L6), then the final table of
all models and the choice of the baseline. Same splits, seeds, epoch rule and refit as batch 2.

Choice (fixed in advance, validation only): per fold, the LSTM version with the lowest mean
validation MAE; versions within 1 % of it go to the simplest (L0 < L1 < ... < L6). Likewise
direct < residual for LightGBM. Then the LSTM pick and the LightGBM pick are compared on the
same validation MAE. Test scores of every version are reported but choose nothing.

  python run_step6_batch3.py check      guards only
  python run_step6_batch3.py            guards + run
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from common import FOLDS, load_crowd
from evaluate import score
from run_step6_batch2 import (B1, MAX_EPOCHS, OUT as B2, SEEDS, WORKERS, best_epoch, compare_line, masks)

HERE = Path(__file__).parent
OUT = HERE / "Results" / "step6_lstm" / "batch3_features"
NEW = ["L4", "L5", "L6"]
ALL_LSTM = ["L0", "L1", "L2", "L3", *NEW]
rd = lambda p: pd.read_csv(p, encoding="utf-8-sig")
rdp = lambda p: pd.read_csv(p, encoding="utf-8-sig", parse_dates=["datetime"])


@lru_cache(maxsize=1)
def data():
    import torch

    import lstm
    torch.set_num_threads(2)
    crowd = load_crowd()
    s = lstm.build_samples(crowd)
    return s, lstm.build_features(crowd, s)


def lstm_job(job):
    import lstm
    phase, version, fi, seed, epochs = job
    s, fx = data()
    t, f, cfg = pd.Series(pd.to_datetime(s.target_time)), FOLDS[fi], lstm.VERSIONS[version]
    m = {k: np.where(v)[0] for k, v in masks(f, t).items()}
    t0 = time.time()
    if phase == "val":
        p = lstm.fit_predict(s, m["inner"], m["val"], seed, cfg, epochs, every_epoch=True, fx=fx)
        err, st = np.abs(p - s.y[m["val"]]), s.station[m["val"]]
        d = pd.DataFrame({"epoch": np.arange(1, epochs + 1), "val_mae": err.mean(axis=1),
                          "val_MK": err[:, st == 1].mean(axis=1), "val_SY": err[:, st == 0].mean(axis=1)})
    else:
        te = m["test"]
        d = pd.DataFrame({"station_id": s.station[te], "datetime": t.iloc[te].to_numpy(),
                          "pred": lstm.fit_predict(s, m["known"], te, seed, cfg, epochs, fx=fx)})
    return d.assign(version=version, fold=f.name, seed=seed, sec=time.time() - t0)


def pool(jobs, note):
    t0, out = time.time(), []
    with ProcessPoolExecutor(WORKERS) as ex:
        for i, d in enumerate(ex.map(lstm_job, jobs), 1):
            out.append(d)
            if i % 10 == 0 or i == len(jobs):
                print(f"  {note}: {i}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------------------ guards
def guards():
    import lstm
    crowd = load_crowd()
    s, fx = data()
    g = {}
    # 1. feature rows line up with the samples: lag_24 must be the last window row (O = T - 24)
    g["lag_24 == last window row, max |diff|"] = float(np.abs(fx["lag_24"].to_numpy(float) - s.pop[:, -1]).max())
    # 2. L3 through the new code path reproduces batch 2 (seed 42, 3 folds)
    ep = rd(B2 / "epochs.csv")
    r = pool([("refit", "L3", fi, 42, int(ep[(ep.version == "L3") & (ep.fold == FOLDS[fi].name)].epochs.iloc[0])) for fi in range(3)],
             "guard 2")
    j = r.merge(rdp(B2 / "pred_L3.csv"), on=["station_id", "datetime", "seed"], suffixes=("", "_b2"))
    g["L3 vs batch 2, max |diff|"] = float((j.pred - j.pred_b2).abs().max()) if len(j) == 4416 else np.nan
    # 3. the head input is finite, and independent of everything after the training cut
    bad = crowd.copy()
    bad["population"] = bad["population"].astype(float)
    f = FOLDS[0]
    after = bad["datetime"] > f.test_start - pd.Timedelta(hours=24)
    bad.loc[after, "population"] = np.random.default_rng(2).uniform(1e6, 1e7, int(after.sum()))
    sb = lstm.build_samples(bad)
    fb = lstm.build_features(bad, sb)
    t = pd.Series(pd.to_datetime(s.target_time))
    tr = np.where(masks(f, t)["known"])[0]
    A = lstm._feature_matrix(fx, s, tr, tr, lstm.PopScaler(s, tr, True))
    B = lstm._feature_matrix(fb, sb, tr, tr, lstm.PopScaler(sb, tr, True))
    g["head features finite"] = bool(np.isfinite(A).all())
    g["training head features unchanged by future overwrite, max |diff|"] = float(np.abs(A - B).max())
    # 4. missing share of each feature in the training rows (for the report)
    miss = {f.name: {c: float(fx[c].isna().to_numpy()[np.where(masks(f, t)["known"])[0]].mean()) for c in lstm.POP_FEATS + lstm.RATIO_FEATS}
            for f in FOLDS}
    for k, v in g.items():
        print(f"guard: {k}: {v}")
    print("missing share in training rows:")
    print(pd.DataFrame(miss).round(3).to_string(), flush=True)
    ok = (g["lag_24 == last window row, max |diff|"] < 1e-3 and g["L3 vs batch 2, max |diff|"] < 1e-6
          and g["head features finite"] and g["training head features unchanged by future overwrite, max |diff|"] < 1e-6)
    return ok, g, miss


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ok, g, miss = guards()
    if "check" in sys.argv:
        return
    if not ok:
        raise SystemExit("a guard failed; not running batch 3")
    curves = pool([("val", v, fi, s, MAX_EPOCHS) for v in NEW for fi in (2, 1, 0) for s in SEEDS], "validation")
    curves.to_csv(OUT / "val_curves.csv", index=False, encoding="utf-8-sig")
    be = (curves.sort_values("epoch").groupby(["version", "fold", "seed"])["val_mae"]
          .apply(lambda v: best_epoch(v.to_numpy())).rename("best_epoch").reset_index())
    med = be.groupby(["version", "fold"])["best_epoch"].median().round().astype(int).rename("epochs").reset_index()
    be.merge(med).to_csv(OUT / "epochs.csv", index=False, encoding="utf-8-sig")
    print(med.pivot(index="version", columns="fold", values="epochs"), flush=True)
    ep = {(r.version, r.fold): int(r.epochs) for r in med.itertuples()}
    new = pool([("refit", v, fi, s, ep[(v, FOLDS[fi].name)]) for v in NEW for fi in (2, 1, 0) for s in SEEDS], "refit")
    for v, d in new.groupby("version"):
        d[["station_id", "datetime", "seed", "pred"]].to_csv(OUT / f"pred_{v}.csv", index=False, encoding="utf-8-sig")
    report(g, miss)
    print(f"done in {time.time() - t0:.0f}s")


# ------------------------------------------------------------------------------ report
def val_table():
    """Mean validation MAE per model and fold (at the epochs used) -> dict[(model, fold)] = (all, MK, SY)."""
    c2, c3 = rd(B2 / "val_curves.csv"), rd(OUT / "val_curves.csv")
    e2, e3 = rd(B2 / "epochs.csv"), rd(OUT / "epochs.csv")
    used = {(v, f): int(x.epochs.iloc[0]) for (v, f), x in pd.concat([e2, e3]).groupby(["version", "fold"])}
    val = {}
    for v in ALL_LSTM:
        for f in FOLDS:
            src, key, e = (c2, "L1", 50) if v == "L0" else (c3 if v in NEW else c2, v, used[(v, f.name)])
            c = src[(src.version == key) & (src.fold == f.name) & (src.epoch == e)]
            val[(v, f.name)] = c[["val_mae", "val_MK", "val_SY"]].mean().to_numpy(float)
    lt = rd(B2 / "lgbm_tuning.csv")
    for kind in ("direct", "residual"):
        for f in FOLDS:
            c = lt[(lt.kind == kind) & (lt.fold == f.name) & lt.chosen]
            val[(f"LightGBM {kind}", f.name)] = c[["val_mae", "val_MK", "val_SY"]].iloc[0].to_numpy(float)
    return val, used


def pick(val, names, fold):
    best = min(val[(n, fold)][0] for n in names)
    return next(n for n in names if val[(n, fold)][0] <= best * 1.01)   # names are listed simplest first


def report(g, miss):
    val, used = val_table()
    lgb = ["LightGBM direct", "LightGBM residual"]
    models = {"L0": rdp(B1 / "pred_L0.csv"), **{v: rdp(B2 / f"pred_{v}.csv") for v in ("L1", "L2", "L3")},
              **{v: rdp(OUT / f"pred_{v}.csv") for v in NEW},
              "LightGBM direct": rdp(B2 / "pred_lgbm_L1_direct.csv"),
              "LightGBM residual": rdp(B2 / "pred_lgbm_L1_residual.csv"),
              "historical median": rdp(B1 / "pred_historical_median.csv")}
    picks = {f.name: (pick(val, ALL_LSTM, f.name), pick(val, lgb, f.name)) for f in FOLDS}
    for lab, i in (("LSTM rule-selected", 0), ("LightGBM rule-selected", 1)):
        parts = []
        for f in FOLDS:
            d = models[picks[f.name][i]]
            parts.append(d[(d.datetime >= f.test_start) & (d.datetime < f.test_end)])
        models[lab] = pd.concat(parts, ignore_index=True)
    out = ["# Step 6, batch 3: information and objective (L4-L6); final comparison of all models", "",
           "## Guards", ""] + [f"- {k}: {v}" for k, v in g.items()]
    out += ["", "Missing share of features in the training rows (filled + flagged):", "",
            "| feature | " + " | ".join(f.name for f in FOLDS) + " |", "|---|---|---|---|"]
    for c in miss["Aug"]:
        out.append(f"| {c} | " + " | ".join(f"{100 * miss[f.name][c]:.1f}%" for f in FOLDS) + " |")
    out += ["", "## Epochs (median over 10 seeds of the best epoch)", "", "| version | Aug | Sep | Oct |", "|---|---|---|---|"]
    for v in ALL_LSTM:
        out.append(f"| {v} | " + " | ".join("50" if v == "L0" else str(used[(v, f.name)]) for f in FOLDS) + " |")
    out += ["", "## Validation MAE in people (the only basis for the choice)", "",
            "| model | Aug | Sep | Oct | mean | MK mean | SY mean |", "|---|---|---|---|---|---|---|"]
    for n in ALL_LSTM + lgb:
        a = np.array([val[(n, f.name)] for f in FOLDS], float)
        out.append(f"| {n} | " + " | ".join(f"{x:.1f}" for x in a[:, 0]) + f" | {a[:, 0].mean():.1f} | {a[:, 1].mean():.1f} | {a[:, 2].mean():.1f} |")
    out += ["", "## Choice by the pre-declared rule (validation only)", "", "| fold | LSTM pick | LightGBM pick | lower validation MAE |",
            "|---|---|---|---|"]
    for f in FOLDS:
        a, b = picks[f.name]
        out.append(f"| {f.name} | {a} ({val[(a, f.name)][0]:.1f}) | {b} ({val[(b, f.name)][0]:.1f}) | "
                   f"{a if val[(a, f.name)][0] < val[(b, f.name)][0] else b} |")
    tabs = {n: score(p) for n, p in models.items()}
    base = "L0"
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
    out += ["", "## Paired tests (two-sided); `p seeds` as in batch 2. A difference counts only if days AND seeds agree.", "",
            "| station | days | A | B | MAE A | MAE B | delta | p days (t) | p days (Wilcoxon) | p seeds | days A better |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    pairs = [("L4", "L3"), ("L5", "L4"), ("L6", "L5"), ("L6", "L0"), ("LSTM rule-selected", "L0"),
             ("LSTM rule-selected", "LightGBM rule-selected"), ("LSTM rule-selected", "historical median"),
             ("LightGBM rule-selected", "historical median"), ("L6", "LightGBM residual"), ("L4", "LightGBM direct")]
    for sid in (1, 0):
        for flt, lab in ((None, "all"), ("is_peak_hourly", "hourly peak")):
            out += [compare_line(models, a, b, sid, flt, lab) for a, b in pairs]
    (OUT / "RESULTS_batch3.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
