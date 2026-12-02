"""
Summarise every finished v3 variant into RESULTS.md (fixed table format).

For each variant folder with Data/event_day_predictions_sig.csv (written by
event_day_eval_sig.py: 10 seeds x 4 modes, walk-forward Aug/Sep/Oct folds,
is_event = daily peak >= station p80), per station and day type:

  Mode | MAE ± std (Δ%, p) | RMSE ± std (Δ%, p) | MAPE | R² | days won

Metrics are computed per seed, then mean ± std over seeds. Δ% is vs `off`
(the no-emotion baseline, same seeds). p = one-sided paired t-test over seeds
(H1: mode < off). "days won" = days whose seed-averaged MAE beats off.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).parent
MODES = ["off", "polarity", "emotion8", "both"]
STATIONS = {0: "Shin-Yokohama", 1: "Kaihin-Makuhari"}
VARIANT_ORDER = ["A_all", "A_exact", "B_all", "B_exact", "C_all", "C_exact"]
VARIANT_DESC = {
    "A": "station keyword (新横浜駅 / 海浜幕張駅)",
    "B": "venue names (横浜アリーナ・横アリ・日産スタジアム / 幕張メッセ・ZOZOマリン)",
    "C": "area name + event words",
}


def per_seed(sub: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (mode, seed), g in sub.groupby(["mode", "seed"]):
        e = g["pred"].to_numpy() - g["actual"].to_numpy()
        a = g["actual"].to_numpy()
        ss_tot = ((a - a.mean()) ** 2).sum()
        rows.append({"mode": mode, "seed": seed, "mae": np.abs(e).mean(),
                     "rmse": np.sqrt((e ** 2).mean()),
                     "mape": 100 * np.mean(np.abs(e) / np.clip(np.abs(a), 1e-6, None)),
                     "r2": 1 - (e ** 2).sum() / ss_tot if ss_tot > 0 else np.nan})
    return pd.DataFrame(rows)


def one_sided_p(x: np.ndarray, base: np.ndarray) -> float:
    _, p = stats.ttest_rel(x, base)
    return p / 2 if x.mean() < base.mean() else 1 - p / 2


def table(df: pd.DataFrame, sid: int, event: bool) -> tuple[str, dict]:
    sub = df[(df.station_id == sid) & (df.is_event == event)]
    ps = per_seed(sub)
    off = ps[ps["mode"] == "off"].set_index("seed").sort_index()
    day = sub.pivot_table(index="date", columns="mode", values="ae", aggfunc="mean")
    lines = ["| Mode | MAE (Δ) | RMSE (Δ) | MAPE | R² | days won |", "|---|---|---|---|---|---|"]
    key = {}
    for m in MODES:
        x = ps[ps["mode"] == m].set_index("seed").sort_index()
        mae, rmse = x.mae.mean(), x.rmse.mean()
        if m == "off":
            lines.append(f"| off | {mae:.1f} ± {x.mae.std():.1f} | {rmse:.1f} ± {x.rmse.std():.1f} | "
                         f"{x.mape.mean():.2f}% | {x.r2.mean():.4f} | — |")
            continue
        dmae = 100 * (x.mae - off.mae) / off.mae
        drmse = 100 * (x.rmse - off.rmse) / off.rmse
        pm, pr = one_sided_p(x.mae.to_numpy(), off.mae.to_numpy()), one_sided_p(x.rmse.to_numpy(), off.rmse.to_numpy())
        won = int((day[m] < day["off"]).sum())
        star = lambda p: "**" if p < 0.05 else ""
        lines.append(f"| {m} | {star(pm)}{mae:.1f} ± {x.mae.std():.1f} ({dmae.mean():+.1f}%, p={pm:.3f}){star(pm)} | "
                     f"{star(pr)}{rmse:.1f} ± {x.rmse.std():.1f} ({drmse.mean():+.1f}%, p={pr:.3f}){star(pr)} | "
                     f"{x.mape.mean():.2f}% | {x.r2.mean():.4f} | {won}/{len(day)} |")
        key[m] = (dmae.mean(), pm, drmse.mean(), pr, won, len(day))
    return "\n".join(lines), key


def main() -> None:
    out = ["# Event Model v3 — results", "",
           "24h-ahead, walk-forward folds (test Aug / Sep / Oct 2026), 10 seeds × 4 modes, 50 epochs.",
           "Δ and p are vs `off` (no-emotion baseline, same seeds); p = one-sided paired t-test over seeds; "
           "**bold** = p < 0.05. Event day = daily peak ≥ station p80.", ""]
    summary = []
    for v in VARIANT_ORDER:
        f = ROOT / v / "Data" / "event_day_predictions_sig.csv"
        if not f.exists():
            out += [f"## {v}", "", "_not run yet_", ""]
            continue
        df = pd.read_csv(f, parse_dates=["datetime"])
        scheme, kind = v.split("_")
        out += [f"## {v} — scheme {scheme}: {VARIANT_DESC[scheme]}; "
                f"{'exact keyword matches only' if kind == 'exact' else 'all tweets'}", ""]
        for sid, sname in STATIONS.items():
            for event in (True, False):
                t, key = table(df, sid, event)
                out += [f"### {sname} — {'event' if event else 'normal'} days", "", t, ""]
                if event:
                    for m, (dm, pm, dr, pr, won, n) in key.items():
                        fp = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
                        summary.append({"variant": v, "station": sname, "mode": m, "MAE Δ%": f"{dm:+.1f}",
                                        "p(MAE)": fp(pm), "RMSE Δ%": f"{dr:+.1f}", "p(RMSE)": fp(pr),
                                        "days won": f"{won}/{n}"})
    if summary:
        s = pd.DataFrame(summary)
        out += ["## Cross-variant summary — event days", ""]
        for sname in STATIONS.values():
            t = s[s.station == sname].drop(columns="station")
            md = ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
            md += ["| " + " | ".join(str(v) for v in row) + " |" for row in t.itertuples(index=False)]
            out += [f"### {sname}", "", "\n".join(md), ""]
    (ROOT / "RESULTS.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
