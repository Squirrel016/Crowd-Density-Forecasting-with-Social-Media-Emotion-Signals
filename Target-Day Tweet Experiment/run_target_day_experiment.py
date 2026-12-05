"""
Target-day tweet experiment on the frozen LightGBM residual baseline (see README.md).

Steps
  1. baseline = lgbm.predict_residual with the 15 frozen features; it must reproduce
     Baseline Model/Results/baselines/pred_LightGBM_residual.csv (|diff| < 1e-6), else stop;
  2. for each window (7d primary, 1d) the modes count, count+polarity, count+emotion8,
     count+both = the frozen features plus the tweet columns of Data/target_day_features.csv;
     same grid, validation block and selection rule (lgbm.py / protocol.py);
  3. scores (fixed table format) and the 8 pre-declared day-level comparisons with Holm
     correction (t-test and Wilcoxon, both must be < 0.05).
Writes Results/: pred_<mode>.csv, lgbm_tuning.csv, day_tests.csv, RESULTS.md.

  python run_target_day_experiment.py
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
sys.dont_write_bytecode = True                      # do not write __pycache__ into Baseline Model/
sys.path.insert(0, str(ROOT / "Baseline Model"))
import lgbm  # noqa: E402
from common import load_crowd  # noqa: E402
from evaluate import daily_mae, score  # noqa: E402
from features import HORIZON, make_features  # noqa: E402

FEATS = HERE / "Data" / "target_day_features.csv"
FROZEN = ROOT / "Baseline Model" / "Results" / "baselines" / "pred_LightGBM_residual.csv"
OUT = HERE / "Results"
MK, SY = 1, 0
EMO = ["joy", "sadness", "anticipation", "surprise", "anger", "fear", "disgust", "trust"]
MODES = {"count": ["n"], "count+polarity": ["n", "pos"], "count+emotion8": ["n", *EMO],
         "count+both": ["n", "pos", *EMO]}
WINDOWS = ["7d", "1d"]                              # 7d is the primary window
BASE = "baseline"
SUBSETS = [("peak days (hourly)", "is_peak_hourly"), ("all days", None), ("non-peak days (hourly)", "non_peak")]


def name(mode: str, w: str) -> str:
    return f"{mode} [{w}]"


def family() -> list[tuple[str, str]]:
    """The 8 pre-declared comparisons (A vs B)."""
    out = [(name(m, w), name("count", w)) for w in WINDOWS for m in MODES if m != "count"]
    return out + [(name("count", w), BASE) for w in WINDOWS]


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    adj, run = np.full(len(p), np.nan), 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    crowd = load_crowd()
    rows = crowd[["station_id", "datetime"]].reset_index(drop=True)
    X0 = make_features(crowd, rows, HORIZON)
    tw = rows.merge(pd.read_csv(FEATS, parse_dates=["datetime"]), on=["station_id", "datetime"], how="left")
    if len(tw) != len(rows) or not (tw[["station_id", "datetime"]].to_numpy() == rows.to_numpy()).all():
        raise SystemExit("tweet feature table does not align with the crowd rows")

    preds, tunes = {}, []
    p, tab = lgbm.predict_residual(crowd, X0)
    frozen = pd.read_csv(FROZEN, parse_dates=["datetime"])
    chk = frozen.merge(p, on=["station_id", "datetime"], suffixes=("_frozen", "_new"))
    diff = float((chk["pred_frozen"] - chk["pred_new"]).abs().max())
    if len(chk) != len(frozen) or len(p) != len(frozen) or not diff < 1e-6:
        raise SystemExit(f"baseline does not reproduce the frozen predictions (rows {len(chk)}/{len(frozen)}, "
                         f"max |diff| {diff}); stopped")
    print(f"baseline reproduces the frozen LightGBM predictions (max |diff| {diff:.2e}, {time.time() - t0:.0f}s)",
          flush=True)
    preds[BASE] = p
    tunes.append(tab.assign(mode=BASE))

    for w in WINDOWS:
        for mode, cols in MODES.items():
            X = X0.copy()
            for c in cols:
                X[f"tw{w}_{c}"] = tw[f"tw{w}_{c}"].to_numpy()
            p, tab = lgbm.predict_residual(crowd, X)
            preds[name(mode, w)] = p
            tunes.append(tab.assign(mode=name(mode, w)))
            print(f"  {name(mode, w)} done ({time.time() - t0:.0f}s)", flush=True)

    for n, p in preds.items():
        slug = n.replace(" [", "_").replace("]", "").replace("+", "_")
        p.to_csv(OUT / f"pred_{slug}.csv", index=False, encoding="utf-8-sig")
    tunes = pd.concat(tunes, ignore_index=True)
    tunes.to_csv(OUT / "lgbm_tuning.csv", index=False, encoding="utf-8-sig")
    report(preds, tunes)
    print(f"done in {time.time() - t0:.0f}s")


def daily(preds_one: pd.DataFrame) -> pd.DataFrame:
    d = daily_mae(preds_one)
    return d[d["station_id"] == MK]


def day_tests(preds) -> pd.DataFrame:
    """The 8 comparisons on each subset; Holm within each subset, separately for t and Wilcoxon.
    Same day-level statistics as evaluate.compare_days (mean hourly AE per day, paired)."""
    days = {n: daily(p).set_index("date") for n, p in preds.items()}
    out = []
    for sub, flt in SUBSETS:
        rows = []
        for a, b in family():
            da, db = days[a], days[b]
            keep = (np.ones(len(da), bool) if flt is None else
                    da["is_peak_hourly"].to_numpy() if flt == "is_peak_hourly" else ~da["is_peak_hourly"].to_numpy())
            x, y = da["mae"].to_numpy()[keep], db.loc[da.index, "mae"].to_numpy()[keep]
            diff = x - y
            rows.append({"subset": sub, "A": a, "B": b, "n_days": int(keep.sum()), "mae_A": x.mean(), "mae_B": y.mean(),
                         "delta_pct": 100 * diff.mean() / y.mean(), "p_t": stats.ttest_rel(x, y).pvalue,
                         "p_w": stats.wilcoxon(x, y).pvalue if (diff != 0).any() else np.nan,
                         "days_A_better": int((diff < 0).sum())})
        r = pd.DataFrame(rows)
        r["p_t_holm"], r["p_w_holm"] = holm(r["p_t"]), holm(r["p_w"])
        r["significant"] = (r["p_t_holm"] < 0.05) & (r["p_w_holm"] < 0.05)
        out.append(r)
    return pd.concat(out, ignore_index=True)


def report(preds, tunes):
    names = [BASE] + [name(m, w) for w in WINDOWS for m in MODES]
    tabs = {n: score(preds[n]) for n in names}
    out = ["# Target-day tweet experiment — results", "",
           "Frozen LightGBM residual + tweets of scheme B that name the target day, posted in [O − W, O), "
           "O = T − 24 h. Settings and comparisons fixed in README.md before running.", "",
           "The baseline row reproduces the frozen predictions exactly (checked by the script).", "",
           "## LightGBM settings chosen (validation MAE, both stations)", "",
           "| mode | fold | leaves | min data | lambda | trees | validation MAE | val MK |", "|---|---|---|---|---|---|---|---|"]
    for r in tunes[tunes["chosen"]].itertuples():
        out.append(f"| {r.mode} | {r.fold} | {r.num_leaves} | {r.min_data_in_leaf} | {r.lambda_l2} | {r.trees} | "
                   f"{r.val_mae:.1f} | {r.val_MK:.1f} |")
    for st, subs in (("Kaihin-Makuhari", [s for s, _ in SUBSETS]), ("Shin-Yokohama", ["all days"])):
        for sub in subs:
            get = lambda n: tabs[n][(tabs[n].station == st) & (tabs[n].subset == sub)].iloc[0]
            o = get(BASE)
            out += ["", f"## Test: {st}, {sub} ({o.n_days} days)", "",
                    "| Mode | MAE (Δ vs baseline) | RMSE (Δ) | MAPE | R² | daily-peak under |", "|---|---|---|---|---|---|"]
            for n in names:
                r = get(n)
                d = "" if n == BASE else f" ({100 * (r.MAE / o.MAE - 1):+.1f}%)"
                dr = "" if n == BASE else f" ({100 * (r.RMSE / o.RMSE - 1):+.1f}%)"
                out.append(f"| {n} | {r.MAE:.1f}{d} | {r.RMSE:.1f}{dr} | {r.MAPE:.2f}% | {r.R2:.4f} | "
                           f"{r.peak_under_pct:+.1f}% |")
    tests = day_tests(preds)
    tests.to_csv(OUT / "day_tests.csv", index=False, encoding="utf-8-sig")
    out += ["", "## Pre-declared comparisons, Kaihin-Makuhari (two-sided, Holm over the 8 within each subset)", "",
            "Significant = Holm-adjusted p < 0.05 for both the paired t-test and Wilcoxon. "
            "Primary: peak days. All and non-peak days are for reference.", "",
            "| days | A | B | MAE A | MAE B | delta | p t | p t (Holm) | p Wilcoxon | p W (Holm) | days A better | significant |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in tests.itertuples():
        out.append(f"| {r.subset} ({r.n_days}) | {r.A} | {r.B} | {r.mae_A:.1f} | {r.mae_B:.1f} | {r.delta_pct:+.1f}% | "
                   f"{r.p_t:.3f} | {r.p_t_holm:.3f} | {r.p_w:.3f} | {r.p_w_holm:.3f} | {r.days_A_better}/{r.n_days} | "
                   f"{'yes' if r.significant else 'no'} |")
    (OUT / "RESULTS.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
