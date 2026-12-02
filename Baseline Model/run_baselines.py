"""
Run the frozen baselines (2026-12-02) and write their test predictions and scores.

  main      LightGBM residual (lgbm.py)
  controls  LSTM L6   same information and target as LightGBM (lstm.py)
            LSTM L0   Event Model v4 baseline with the corrected training boundary
            LSTM L3   L0 + training/structure fixes, no extra features (best on peak days of
                      Kaihin-Makuhari in the test months; not chosen by validation)
            historical median
The setup was fixed before any extra information (event calendar, weather, SNS) is added.
Takes about 10 minutes (LSTM on CPU). Output: Results/baselines/.

  python run_baselines.py
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")  # fixed: the LSTM results depend on it
os.environ.setdefault("MKL_NUM_THREADS", "2")

import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import naive
from common import FOLDS, load_crowd
from evaluate import score
from protocol import MAX_EPOCHS, SEEDS, best_epoch, compare_line, masks

HERE = Path(__file__).parent
OUT = HERE / "Results" / "baselines"
WORKERS = 7
TUNED = ["L3", "L6"]          # epochs chosen on the validation block
L0_EPOCHS = 50                # v4's fixed number of epochs


@lru_cache(maxsize=1)
def data():
    import torch

    import lstm
    torch.set_num_threads(2)
    crowd = load_crowd()
    s = lstm.build_samples(crowd)
    return s, lstm.build_features(crowd, s)


def job(j):
    import lstm
    phase, version, fi, seed, epochs = j
    s, fx = data()
    t, f = pd.Series(pd.to_datetime(s.target_time)), FOLDS[fi]
    cfg = lstm.VERSIONS["L1"] if version == "L0" else lstm.VERSIONS[version]   # L0 = L1's network, 50 epochs
    m = {k: np.where(v)[0] for k, v in masks(f, t).items()}
    if phase == "val":
        p = lstm.fit_predict(s, m["inner"], m["val"], seed, cfg, epochs, every_epoch=True, fx=fx)
        err = np.abs(p - s.y[m["val"]])
        d = pd.DataFrame({"epoch": np.arange(1, epochs + 1), "val_mae": err.mean(axis=1)})
    else:
        te = m["test"]
        d = pd.DataFrame({"station_id": s.station[te], "datetime": t.iloc[te].to_numpy(),
                          "pred": lstm.fit_predict(s, m["known"], te, seed, cfg, epochs, fx=fx)})
    return d.assign(version=version, fold=f.name, seed=seed)


def pool(jobs, note):
    t0, out = time.time(), []
    with ProcessPoolExecutor(WORKERS) as ex:
        for i, d in enumerate(ex.map(job, jobs), 1):
            out.append(d)
            if i % 10 == 0 or i == len(jobs):
                print(f"  {note}: {i}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    return pd.concat(out, ignore_index=True)


def main():
    import lgbm
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    crowd = load_crowd()
    preds = {}
    preds["LightGBM residual"], tuning = lgbm.predict_residual(crowd)
    tuning.to_csv(OUT / "lgbm_tuning.csv", index=False, encoding="utf-8-sig")
    print(f"LightGBM done ({time.time() - t0:.0f}s)", flush=True)

    curves = pool([("val", v, fi, s, MAX_EPOCHS) for v in TUNED for fi in (2, 1, 0) for s in SEEDS], "validation")
    be = (curves.sort_values("epoch").groupby(["version", "fold", "seed"])["val_mae"]
          .apply(lambda v: best_epoch(v.to_numpy())).rename("best_epoch").reset_index())
    med = be.groupby(["version", "fold"])["best_epoch"].median().round().astype(int).rename("epochs").reset_index()
    be.merge(med).to_csv(OUT / "lstm_epochs.csv", index=False, encoding="utf-8-sig")
    ep = {(r.version, r.fold): int(r.epochs) for r in med.itertuples()}
    ep.update({("L0", f.name): L0_EPOCHS for f in FOLDS})
    new = pool([("refit", v, fi, s, ep[(v, FOLDS[fi].name)]) for v in ["L0", *TUNED] for fi in (2, 1, 0) for s in SEEDS],
               "refit")
    for v, d in new.groupby("version"):
        preds[f"LSTM {v}"] = d[["station_id", "datetime", "seed", "pred"]].reset_index(drop=True)
    preds["historical median"] = naive.historical_median(crowd)
    for n, p in preds.items():
        p.to_csv(OUT / f"pred_{n.replace(' ', '_')}.csv", index=False, encoding="utf-8-sig")
    report(preds, tuning, ep)
    print(f"done in {time.time() - t0:.0f}s")


def report(preds, tuning, ep):
    names = ["LightGBM residual", "LSTM L6", "LSTM L3", "LSTM L0", "historical median"]
    models = {n: preds[n] for n in names}
    out = ["# Frozen baselines (24 h ahead, walk-forward Aug / Sep / Oct 2026)", "",
           "Main baseline: LightGBM residual. Controls: LSTM L6, L3, L0, historical median.", "",
           "LSTM epochs used: " + ", ".join(f"{v} {f.name} {ep[(v, f.name)]}" for v in ("L0", "L3", "L6") for f in FOLDS), "",
           "## LightGBM settings chosen (validation MAE)", "", "| fold | leaves | min data | lambda | trees | validation MAE |",
           "|---|---|---|---|---|---|"]
    for r in tuning[tuning.chosen].itertuples():
        out.append(f"| {r.fold} | {r.num_leaves} | {r.min_data_in_leaf} | {r.lambda_l2} | {r.trees} | {r.val_mae:.1f} |")
    tabs, base = {n: score(p) for n, p in models.items()}, "LightGBM residual"
    for st in ("Kaihin-Makuhari", "Shin-Yokohama"):
        for sub in ("all days", "peak days (hourly)", "non-peak days (hourly)"):
            get = lambda n: tabs[n][(tabs[n].station == st) & (tabs[n].subset == sub)].iloc[0]
            o = get(base)
            out += ["", f"## Test: {st}, {sub} ({o.n_days} days)", "",
                    "| Mode | MAE (Δ vs LightGBM) | RMSE (Δ) | MAPE | R² | daily-peak under |", "|---|---|---|---|---|---|"]
            for n in names:
                r = get(n)
                sd = f" ± {r.MAE_std:.0f}" if r.MAE_std > 0 else ""
                d = "" if n == base else f" ({100 * (r.MAE / o.MAE - 1):+.1f}%)"
                dr = "" if n == base else f" ({100 * (r.RMSE / o.RMSE - 1):+.1f}%)"
                out.append(f"| {n} | {r.MAE:.1f}{sd}{d} | {r.RMSE:.1f}{dr} | {r.MAPE:.2f}% | {r.R2:.4f} | {r.peak_under_pct:+.1f}% |")
    out += ["", "## Paired tests against LightGBM residual (two-sided; counts only if days AND seeds agree)", "",
            "| station | days | A | B | MAE A | MAE B | delta | p days (t) | p days (Wilcoxon) | p seeds | days A better |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for sid in (1, 0):
        for flt, lab in ((None, "all"), ("is_peak_hourly", "hourly peak")):
            out += [compare_line(models, n, base, sid, flt, lab) for n in names[1:]]
    (OUT / "RESULTS_baselines.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
