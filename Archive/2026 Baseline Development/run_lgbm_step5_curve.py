"""
Step 5: do curve-shape features help LightGBM? L1 residual only; everything else as in
step 4 (same folds, test hours, grid, interleaved-day CV). Variants fixed in advance:
  V0 none | V1 near hours + rise | V2 full 24 h curve (people) | V3 full curve (ratios)
Choice per fold uses training-period CV only: lowest CV MAE; within 1 % of it the lowest
CV MAE on high hours. Test scores of all variants are reported but choose nothing.
Guards: V0 must reproduce step 4 exactly; leakage check on every variant.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

import naive
from common import FOLDS, ROOT, load_crowd
from evaluate import compare_days, score
from features import HORIZON, leakage_check, make_features
from run_lgbm_step4_loss import HIGH_RATIO, N_GROUPS, OBJECTIVES, fit, tune

HERE = Path(__file__).parent
OUT = HERE / "Results" / "step5_curve"
VARIANTS = {"V0 none": "none", "V1 near": "near", "V2 full": "full", "V3 ratio": "ratio"}


def oof_by_station(params, trees, X, y, b, dates):
    """Out-of-fold MAE (training period) per station, all and high hours; diagnostic only."""
    days = np.array(sorted(set(dates)))
    group = np.searchsorted(days, np.asarray(dates)) % N_GROUPS
    ok = ~np.isnan(b)
    p = np.full(len(y), np.nan)
    for k in range(N_GROUPS):
        tr, va = (group != k) & ok, (group == k) & ok
        p[va] = b[va] + fit(params, X[tr], y[tr] - b[tr], trees).predict(X[va])
    err, sid, hi = np.abs(p - y), X["station_id"].astype(int).to_numpy(), y >= HIGH_RATIO * b
    return {n + t: float(err[(sid == s) & ok & (hi if t else True)].mean())
            for s, n in ((1, "MK"), (0, "SY")) for t in ("", "_high")}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    crowd = load_crowd()
    rows = crowd[["station_id", "datetime", "population", "date"]].reset_index(drop=True)
    y = rows["population"].to_numpy(float)
    Xs = {v: make_features(crowd, rows[["station_id", "datetime"]], HORIZON, c) for v, c in VARIANTS.items()}
    b = Xs["V0 none"]["ref_target"].to_numpy(float)
    preds, cvrows, rule, picks = {v: [] for v in VARIANTS}, [], [], []
    for f in FOLDS:
        tr, te = f.is_train(rows["datetime"]).to_numpy(), f.is_test(rows["datetime"]).to_numpy()
        ytr, btr, dtr = y[tr], b[tr], rows.loc[tr, "date"].to_numpy()
        keep, cand = ~np.isnan(btr), {}
        for v, X in Xs.items():
            Xtr = X[tr].reset_index(drop=True)
            params, trees, _, cv, cvh = tune(OBJECTIVES["L1"], "residual", Xtr, ytr, btr, dtr)
            m = fit(params, Xtr[keep], ytr[keep] - btr[keep], trees)
            cand[v] = rows.loc[te, ["station_id", "datetime"]].assign(pred=b[te] + m.predict(X[te]))
            preds[v].append(cand[v])
            cvrows.append({"fold": f.name, "variant": v, "n_features": X.shape[1], "cv_mae": cv, "cv_high": cvh,
                           **oof_by_station(params, trees, Xtr, ytr, btr, dtr)})
            print(f"  {f.name} {v} cv={cv:.1f} high={cvh:.1f} ({time.time() - t0:.0f}s)", flush=True)
        c = pd.DataFrame([r for r in cvrows if r["fold"] == f.name])
        pick = c[c.cv_mae <= c.cv_mae.min() * 1.01].sort_values(["cv_high", "cv_mae"]).iloc[0].variant
        picks.append((f.name, pick))
        rule.append(cand[pick])
    preds = {k: pd.concat(v, ignore_index=True) for k, v in preds.items()}
    preds["rule-selected"] = pd.concat(rule, ignore_index=True)
    for k, v in preds.items():
        v.to_csv(OUT / f"pred_{k.replace(' ', '_')}.csv", index=False, encoding="utf-8-sig")
    cvt = pd.DataFrame(cvrows)
    cvt.to_csv(OUT / "cv.csv", index=False, encoding="utf-8-sig")

    old = pd.read_csv(HERE / "Results" / "step4_loss" / "pred_L1_residual.csv", parse_dates=["datetime"])
    j = preds["V0 none"].merge(old, on=["station_id", "datetime"], suffixes=("", "_old"))
    repro = len(j) == len(old) and np.allclose(j.pred, j.pred_old, rtol=0, atol=1e-6)
    leak = {v: leakage_check(crowd, rows[["station_id", "datetime"]], n=100, seed=11, curve=c)
            for v, c in VARIANTS.items()}

    pv4 = pd.read_csv(ROOT / "Event Model v4/A_all/Data/event_day_predictions_sig.csv", parse_dates=["datetime"])
    models = {**preds,
              "LSTM v4 (10 seeds)": pv4[pv4["mode"] == "off"][["station_id", "datetime", "seed", "pred"]],
              "historical median": naive.historical_median(crowd)}
    tabs = {n: score(p) for n, p in models.items()}
    subs = ["all days", "peak days (hourly)", "evening 17-23h, peak days", "non-peak days (hourly)"]
    out = ["# Step 5: curve-shape features (LightGBM, L1 residual, H = 24 h)", "",
           f"- V0 reproduces step 4: **{repro}**",
           "- leakage check, changed/checked: "
           + ", ".join(f"{v} {r['n_changed']}/{r['n_checked']}" for v, r in leak.items()),
           "- picked by training-period CV: " + ", ".join(f"{a} -> {p}" for a, p in picks), "",
           "## Training-period CV (the only basis for the choice)", "",
           "| fold | variant | features | CV MAE | CV high hours | OOF MK | OOF MK high | OOF SY | OOF SY high |",
           "|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {r.fold} | {r.variant} | {r.n_features} | {r.cv_mae:.1f} | {r.cv_high:.1f} | {r.MK:.1f} | "
            f"{r.MK_high:.1f} | {r.SY:.1f} | {r.SY_high:.1f} |" for r in cvt.itertuples()]
    for st in ["Kaihin-Makuhari", "Shin-Yokohama"]:
        out += ["", f"## Test: {st}", "",
                "| model | " + " | ".join(f"{s}: MAE / RMSE / peak under" for s in subs) + " |",
                "|---|" + "---|" * len(subs)]
        for n, t in tabs.items():
            rs = [t[(t.station == st) & (t.subset == s)].iloc[0] for s in subs]
            out.append(f"| {n} | " + " | ".join(f"{r.MAE:.0f} / {r.RMSE:.0f} / {r.peak_under_pct:+.1f}%" for r in rs) + " |")
    out += ["", "## Day-level paired tests (two-sided p)", "",
            "| station | days | A | B | MAE A | MAE B | delta | p (t) | p (Wilcoxon) | days A better |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for sid, st in [(1, "Kaihin-Makuhari"), (0, "Shin-Yokohama")]:
        for a, bb in [("rule-selected", "V0 none"), ("V1 near", "V0 none"), ("V2 full", "V0 none"),
                      ("V3 ratio", "V0 none"), ("rule-selected", "LSTM v4 (10 seeds)"),
                      ("V0 none", "LSTM v4 (10 seeds)")]:
            for flt, lab in [(None, "all"), ("is_peak_hourly", "hourly peak")]:
                r = compare_days(models[a], models[bb], sid, flt)
                out.append(f"| {st} | {lab} ({r['n_days']}) | {a} | {bb} | {r['mae_a']:.1f} | {r['mae_b']:.1f} | "
                           f"{r['delta_pct']:+.1f}% | {r['p_t_two_sided']:.3f} | {r['p_wilcoxon_two_sided']:.3f} | "
                           f"{r['days_a_better']}/{r['n_days']} |")
    (OUT / "RESULTS_step5_curve.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
