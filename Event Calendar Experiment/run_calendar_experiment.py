"""
Event calendar experiment on the frozen LightGBM residual baseline (definitions in README.md).

  1. every mode is run twice:
       tuned  lgbm.predict_residual: same 12-point grid / validation block / rule, per mode (main)
       fixed  the frozen per-fold settings and tree counts, refit on all known rows (check)
     the tuned AND fixed baselines must reproduce the frozen predictions (|diff| < 1e-6), else stop;
  2. Kaihin-Makuhari day-level paired comparisons: weekly-block bootstrap 95 % interval of the
     MAE difference (main), paired t-test / Wilcoxon / Holm over the 4 comparisons (reference);
  3. verdict of the primary hypothesis (calendar vs baseline, peak days) and descriptive tables.
Writes Results/: pred_<mode>_<tuned|fixed>.csv, lgbm_tuning.csv, comparisons.csv, RESULTS.md.

  python run_calendar_experiment.py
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
from common import FOLDS, load_crowd  # noqa: E402
from evaluate import attach, daily_mae, score  # noqa: E402
from features import HORIZON, make_features  # noqa: E402
from protocol import masks  # noqa: E402

CAL = HERE / "Data" / "calendar_features.csv"
DAYS = HERE / "Data" / "calendar_days.csv"
TWEETS = ROOT / "Target-Day Tweet Experiment" / "Data" / "target_day_features.csv"
FROZEN_PRED = ROOT / "Baseline Model" / "Results" / "baselines" / "pred_LightGBM_residual.csv"
FROZEN_TUNE = ROOT / "Baseline Model" / "Results" / "baselines" / "lgbm_tuning.csv"
OUT = HERE / "Results"
SY, MK = 0, 1
CALENDAR = ["stadium_type", "stadium_rel_hour", "messe_public", "messe_trade",
            "messe_halls_public", "messe_halls_trade", "messe_music"]
PRESENCE = ["stadium_any", "messe_any"]
COUNT = ["tw7d_n"]
MODES = {"baseline": [], "presence": PRESENCE, "calendar": CALENDAR, "count7d": COUNT,
         "calendar+count7d": CALENDAR + COUNT}
COMPARISONS = [("calendar", "baseline", "primary"), ("calendar", "presence", "secondary"),
               ("calendar", "count7d", "secondary"), ("calendar+count7d", "calendar", "secondary")]
SUBSETS = [("peak days (hourly)", "peak"), ("all days", "all"), ("non-peak days (hourly)", "nonpeak")]
CONFIGS = ["tuned", "fixed"]
N_BOOT, BOOT_SEED = 10_000, 20261204


# ----------------------------------------------------------------------------- models
def predict_fixed(crowd: pd.DataFrame, X: pd.DataFrame, frozen: dict) -> pd.DataFrame:
    """Frozen per-fold settings and tree counts, refit on all known rows (as lgbm.predict_residual)."""
    rows = crowd[["station_id", "datetime", "population"]].reset_index(drop=True)
    y, b, t = rows["population"].to_numpy(float), X["ref_target"].to_numpy(float), rows["datetime"]
    ok, parts = ~np.isnan(b), []
    for f in FOLDS:
        m = masks(f, t)
        kn, te = m["known"] & ok, m["test"]
        r = frozen[f.name]
        params = {"num_leaves": int(r.num_leaves), "min_data_in_leaf": int(r.min_data_in_leaf),
                  "lambda_l2": float(r.lambda_l2)}
        mod = lgbm.fit(params, X[kn].reset_index(drop=True), y[kn] - b[kn], int(r.trees))
        parts.append(rows.loc[te, ["station_id", "datetime"]].assign(pred=b[te] + mod.predict(X[te])))
    return pd.concat(parts, ignore_index=True)


def check_frozen(p: pd.DataFrame, frozen: pd.DataFrame, label: str) -> float:
    chk = frozen.merge(p, on=["station_id", "datetime"], suffixes=("_frozen", "_new"))
    diff = float((chk["pred_frozen"] - chk["pred_new"]).abs().max())
    if len(chk) != len(frozen) or len(p) != len(frozen) or not diff < 1e-6:
        raise SystemExit(f"{label} baseline does not reproduce the frozen predictions "
                         f"(rows {len(chk)}/{len(frozen)}, max |diff| {diff}); stopped")
    return diff


# ----------------------------------------------------------------------------- statistics
def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    adj, run = np.full(len(p), np.nan), 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def block_bootstrap(diff: np.ndarray, base: np.ndarray, week: np.ndarray) -> dict:
    """Resample whole calendar weeks (Mon-Sun) with replacement; mean daily MAE difference and
    relative difference (%) with percentile 95 % intervals."""
    weeks = np.unique(week)
    s_d = np.array([diff[week == w].sum() for w in weeks])
    s_b = np.array([base[week == w].sum() for w in weeks])
    n = np.array([(week == w).sum() for w in weeks])
    pick = np.random.default_rng(BOOT_SEED).integers(0, len(weeks), size=(N_BOOT, len(weeks)))
    d = s_d[pick].sum(1) / n[pick].sum(1)
    rel = 100 * s_d[pick].sum(1) / s_b[pick].sum(1)
    return {"n_weeks": len(weeks), "diff": diff.mean(), "diff_lo": np.percentile(d, 2.5),
            "diff_hi": np.percentile(d, 97.5), "rel": 100 * diff.sum() / base.sum(),
            "rel_lo": np.percentile(rel, 2.5), "rel_hi": np.percentile(rel, 97.5)}


def mk_days(p: pd.DataFrame) -> pd.DataFrame:
    d = daily_mae(p)
    d = d[d["station_id"] == MK].set_index("date").sort_index()
    d["week"] = [pd.Timestamp(x) - pd.Timedelta(days=pd.Timestamp(x).weekday()) for x in d.index]
    return d


def comparisons(preds: dict) -> pd.DataFrame:
    rows = []
    for cfg in CONFIGS:
        days = {m: mk_days(preds[(m, cfg)]) for m in MODES}
        for sub, key in SUBSETS:
            part = []
            for a, b, role in COMPARISONS:
                da, db = days[a], days[b].loc[days[a].index]
                keep = (np.ones(len(da), bool) if key == "all" else
                        da["is_peak_hourly"].to_numpy() if key == "peak" else ~da["is_peak_hourly"].to_numpy())
                x, y = da["mae"].to_numpy()[keep], db["mae"].to_numpy()[keep]
                bb = block_bootstrap(x - y, y, da["week"].to_numpy()[keep])
                part.append({"config": cfg, "subset": sub, "role": role, "A": a, "B": b, "n_days": int(keep.sum()),
                             "mae_A": x.mean(), "mae_B": y.mean(), **bb,
                             "p_t": stats.ttest_rel(x, y).pvalue,
                             "p_w": stats.wilcoxon(x, y).pvalue if (x != y).any() else np.nan,
                             "days_A_better": int((x < y).sum())})
            r = pd.DataFrame(part)
            r["p_t_holm"], r["p_w_holm"] = holm(r["p_t"]), holm(r["p_w"])
            rows.append(r)
    return pd.concat(rows, ignore_index=True)


# ----------------------------------------------------------------------------- descriptive
def day_category(days: pd.DataFrame) -> pd.Series:
    c = np.select([days["stadium_type"] == 3, days["stadium_type"] == 1, days["stadium_type"] == 2,
                   days["messe_public"] == 1, days["messe_trade"] == 1],
                  ["big show", "NPB game", "other baseball", "Messe public (no stadium)", "Messe trade only"],
                  default="no event")
    return pd.Series(c, index=days["date"].dt.date)


def descriptive(preds: dict, cat: pd.Series) -> list[str]:
    order = ["NPB game", "big show", "other baseball", "Messe public (no stadium)", "Messe trade only", "no event"]
    base = mk_days(preds[("baseline", "tuned")])
    base["cat"] = base.index.map(cat)
    out = ["", "## Descriptive: Kaihin-Makuhari MAE by day category (tuned; no tests)", "",
           "| category | days (peak) | " + " | ".join(MODES) + " |", "|---" * (len(MODES) + 2) + "|"]
    dm = {m: mk_days(preds[(m, "tuned")])["mae"] for m in MODES}
    for c in order:
        ix = base.index[base["cat"] == c]
        if len(ix) == 0:
            continue
        out.append(f"| {c} | {len(ix)} ({int(base.loc[ix, 'is_peak_hourly'].sum())}) | "
                   + " | ".join(f"{dm[m].loc[ix].mean():.1f}" for m in MODES) + " |")
    out += ["", "## Descriptive: peak days, daily-peak underestimate and peak-hour error (tuned; no tests)", "",
            "Underestimate = (max actual − max forecast) / max actual; hour error = |hour of actual max − hour of "
            "forecast max|.", "",
            "| category | peak days | " + " | ".join(f"{m} under / hour err" for m in MODES) + " |",
            "|---" * (len(MODES) + 2) + "|"]
    per = {}
    for m in MODES:
        a = attach(preds[(m, "tuned")])
        a = a[(a["station_id"] == MK) & a["is_peak_hourly"]]
        g = a.groupby("date")
        amax_h = g.apply(lambda d: d.loc[d["actual"].idxmax(), "hour"], include_groups=False)
        pmax_h = g.apply(lambda d: d.loc[d["pred"].idxmax(), "hour"], include_groups=False)
        per[m] = pd.DataFrame({"under": 100 * (g["actual"].max() - g["pred"].max()) / g["actual"].max(),
                               "herr": (amax_h - pmax_h).abs()})
    pk = per["baseline"].index
    cats = pd.Series([cat.get(d, "no event") for d in pk], index=pk)
    for c in order + ["all"]:
        ix = pk if c == "all" else pk[cats == c]
        if len(ix) == 0:
            continue
        out.append(f"| {c} | {len(ix)} | " + " | ".join(
            f"{per[m].loc[ix, 'under'].mean():+.1f}% / {per[m].loc[ix, 'herr'].mean():.1f} h" for m in MODES) + " |")
    d813 = pd.Timestamp("2026-08-13").date()
    out += ["", "## Error case: 2026-08-13 (peak day with no calendar event)", "",
            "| mode | MAE | daily-peak under |", "|---|---|---|"]
    for m in MODES:
        a = attach(preds[(m, "tuned")])
        a = a[(a["station_id"] == MK) & (a["date"] == d813)]
        out.append(f"| {m} | {a['ae'].mean():.1f} | "
                   f"{100 * (a['actual'].max() - a['pred'].max()) / a['actual'].max():+.1f}% |")
    return out


# ----------------------------------------------------------------------------- report
def table(tabs: dict, station: str, subset: str, cfg: str) -> list[str]:
    get = lambda m: tabs[(m, cfg)][(tabs[(m, cfg)].station == station) & (tabs[(m, cfg)].subset == subset)].iloc[0]
    o = get("baseline")
    out = ["", f"## Test ({cfg}): {station}, {subset} ({o.n_days} days)", "",
           "| Mode | MAE (Δ vs baseline) | RMSE (Δ) | MAPE | R² | daily-peak under |", "|---|---|---|---|---|---|"]
    for m in MODES:
        r = get(m)
        d = "" if m == "baseline" else f" ({100 * (r.MAE / o.MAE - 1):+.1f}%)"
        dr = "" if m == "baseline" else f" ({100 * (r.RMSE / o.RMSE - 1):+.1f}%)"
        out.append(f"| {m} | {r.MAE:.1f}{d} | {r.RMSE:.1f}{dr} | {r.MAPE:.2f}% | {r.R2:.4f} | {r.peak_under_pct:+.1f}% |")
    return out


def report(preds, tunes, comp, cat, checks):
    tabs = {k: score(p) for k, p in preds.items()}
    prim = comp[(comp.config == "tuned") & (comp.subset == "peak days (hourly)") & (comp.role == "primary")].iloc[0]
    fixed = comp[(comp.config == "fixed") & (comp.subset == "peak days (hourly)") & (comp.role == "primary")].iloc[0]
    c1, c2 = prim["diff_hi"] < 0, fixed["diff"] < 0
    verdict = ("SUPPORTED" if c1 and c2 else "NOT SUPPORTED")
    out = ["# Event calendar experiment — results", "",
           "Frozen LightGBM residual + calendar features of Kaihin-Makuhari (README.md, fixed before running).", "",
           f"Baselines reproduce the frozen predictions: tuned max |diff| {checks['tuned']:.1e}, "
           f"fixed max |diff| {checks['fixed']:.1e}.", "",
           "## Primary hypothesis: calendar vs baseline, Kaihin-Makuhari peak days", "",
           f"- tuned: MAE {prim.mae_A:.1f} vs {prim.mae_B:.1f}, difference {prim['diff']:+.1f} "
           f"[95% weekly-block CI {prim.diff_lo:+.1f}, {prim.diff_hi:+.1f}], relative {prim.rel:+.1f}% "
           f"[{prim.rel_lo:+.1f}%, {prim.rel_hi:+.1f}%], {prim.n_weeks} weeks -> interval entirely below 0: "
           f"{'yes' if c1 else 'no'}",
           f"- fixed: MAE {fixed.mae_A:.1f} vs {fixed.mae_B:.1f} ({fixed.rel:+.1f}%) -> same direction: "
           f"{'yes' if c2 else 'no'}",
           f"- **verdict (both required): {verdict}**", "",
           "## LightGBM settings chosen (tuned; validation MAE, both stations)", "",
           "| mode | fold | leaves | min data | lambda | trees | validation MAE | val MK |", "|---|---|---|---|---|---|---|---|"]
    for r in tunes[tunes["chosen"]].itertuples():
        out.append(f"| {r.mode} | {r.fold} | {r.num_leaves} | {r.min_data_in_leaf} | {r.lambda_l2} | {r.trees} | "
                   f"{r.val_mae:.1f} | {r.val_MK:.1f} |")
    for cfg in CONFIGS:
        for sub, _ in SUBSETS:
            out += table(tabs, "Kaihin-Makuhari", sub, cfg)
        out += table(tabs, "Shin-Yokohama", "all days", cfg)
    out += ["", "## Comparisons, Kaihin-Makuhari (A − B; weekly-block bootstrap 95% CI is the main evidence; "
            "t / Wilcoxon / Holm over the 4 comparisons for reference)", "",
            "| config | days | role | A | B | MAE A | MAE B | diff [95% CI] | rel % [95% CI] | weeks | "
            "p t (Holm) | p W (Holm) | days A better |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in comp.itertuples():
        out.append(f"| {r.config} | {r.subset} ({r.n_days}) | {r.role} | {r.A} | {r.B} | {r.mae_A:.1f} | {r.mae_B:.1f} | "
                   f"{r.diff:+.1f} [{r.diff_lo:+.1f}, {r.diff_hi:+.1f}] | {r.rel:+.1f} [{r.rel_lo:+.1f}, {r.rel_hi:+.1f}] | "
                   f"{r.n_weeks} | {r.p_t:.3f} ({r.p_t_holm:.3f}) | {r.p_w:.3f} ({r.p_w_holm:.3f}) | "
                   f"{r.days_A_better}/{r.n_days} |")
    out += descriptive(preds, cat)
    (OUT / "RESULTS.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    crowd = load_crowd()
    rows = crowd[["station_id", "datetime"]].reset_index(drop=True)
    X0 = make_features(crowd, rows, HORIZON)
    ext = (rows.merge(pd.read_csv(CAL, parse_dates=["datetime"]), on=["station_id", "datetime"], how="left")
           .merge(pd.read_csv(TWEETS, parse_dates=["datetime"])[["station_id", "datetime", *COUNT]],
                  on=["station_id", "datetime"], how="left"))
    if len(ext) != len(rows) or not (ext[["station_id", "datetime"]].to_numpy() == rows.to_numpy()).all():
        raise SystemExit("feature tables do not align with the crowd rows")
    if ext.loc[ext["station_id"] == MK, ["stadium_type", "messe_any", *COUNT]].isna().any().any():
        raise SystemExit("Kaihin-Makuhari rows without calendar or tweet-count values")

    tune = pd.read_csv(FROZEN_TUNE)
    frozen_cfg = {r.fold: r for r in tune[tune["chosen"]].itertuples()}
    frozen_pred = pd.read_csv(FROZEN_PRED, parse_dates=["datetime"])
    preds, tunes, checks = {}, [], {}
    for mode, cols in MODES.items():
        X = X0.copy()
        for c in cols:
            X[c] = ext[c].to_numpy(float)
        p, tab = lgbm.predict_residual(crowd, X)
        preds[(mode, "tuned")] = p
        tunes.append(tab.assign(mode=mode))
        preds[(mode, "fixed")] = predict_fixed(crowd, X, frozen_cfg)
        if mode == "baseline":
            checks = {cfg: check_frozen(preds[(mode, cfg)], frozen_pred, cfg) for cfg in CONFIGS}
            print(f"baselines reproduce the frozen predictions {checks}", flush=True)
        print(f"  {mode} done ({time.time() - t0:.0f}s)", flush=True)

    for (m, cfg), p in preds.items():
        p.to_csv(OUT / f"pred_{m.replace('+', '_')}_{cfg}.csv", index=False, encoding="utf-8-sig")
    tunes = pd.concat(tunes, ignore_index=True)
    tunes.to_csv(OUT / "lgbm_tuning.csv", index=False, encoding="utf-8-sig")
    comp = comparisons(preds)
    comp.to_csv(OUT / "comparisons.csv", index=False, encoding="utf-8-sig")
    cat = day_category(pd.read_csv(DAYS, parse_dates=["date"]))
    report(preds, tunes, comp, cat, checks)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
