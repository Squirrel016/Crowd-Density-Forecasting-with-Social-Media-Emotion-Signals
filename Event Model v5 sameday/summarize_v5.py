"""
Summarise the horizon sweep for Kaihin-Makuhari (station 1) into RESULTS.md.

Horizons 1/3/6/12 h from this folder, 24 h from "Event Model v4/A_all" (same code,
same corrected data, same seeds). For each horizon and subset:
  all days | event days (p80, as in v4) | normal days |
  evening targets 17-23 h on event days | evening targets 17-23 h on all days
Δ% = mean over seeds of (mode MAE - off MAE) / off MAE; p = one-sided paired t-test
over the 10 seeds (H1: mode < off). Bold = p < 0.05.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).parent
SOURCES = {"1 h same-day": HERE / "h01", "1 h rolling-24h (v4)": HERE.parent / "Event Model v4 horizon" / "h01",
           "3 h same-day": HERE / "h03", "3 h rolling-24h (v4)": HERE.parent / "Event Model v4 horizon" / "h03"}
EMO = ["volume", "polarity", "emotion8", "both"]
STATION = 1  # Kaihin-Makuhari


def subsets(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    eve = df.datetime.dt.hour.between(17, 23)
    return {"all days": df, "event days": df[df.is_event], "normal days": df[~df.is_event],
            "evening 17-23h, event days": df[df.is_event & eve], "evening 17-23h, all days": df[eve]}


def row(sub: pd.DataFrame) -> dict:
    ps = sub.groupby(["mode", "seed"]).ae.mean().unstack(0)
    off = ps["off"]
    out = {"off MAE": f"{off.mean():.0f}"}
    for m in [m for m in EMO if m in ps.columns]:
        d = 100 * ((ps[m] - off) / off).mean()
        _, p = stats.ttest_rel(ps[m], off)
        p1 = p / 2 if ps[m].mean() < off.mean() else 1 - p / 2
        txt = f"{d:+.1f}% (p={'<0.001' if p1 < 0.001 else f'{p1:.3f}'})"
        out[m] = f"**{txt}**" if p1 < 0.05 else txt
    return out


def main() -> None:
    data = {}
    for h, folder in SOURCES.items():
        f = folder / "Data" / "event_day_predictions_sig.csv"
        if f.exists():
            df = pd.read_csv(f, parse_dates=["datetime"])
            data[h] = df[df.station_id == STATION]
    lines = ["# v5 same-day tweet features vs v4 rolling-24h — Kaihin-Makuhari, scheme A_all", "",
             "Same model, seeds (10), epochs (50), walk-forward folds (test Aug/Sep/Oct) as v4; only the "
             "prediction horizon differs. 24 h = Event Model v4/A_all. Δ vs `off`; one-sided paired t-test "
             "over seeds; **bold** = p < 0.05. Event day = daily peak ≥ p80 (as in v4).", ""]
    names = list(subsets(next(iter(data.values()))).keys())
    for name in names:
        lines += [f"## {name}", "", "| features | off MAE | volume | polarity | emotion8 | both |", "|---|---|---|---|---|---|"]
        for h, df in data.items():
            r = row(subsets(df)[name])
            lines.append(f"| {h} | {r['off MAE']} | {r.get('volume', 'n/a')} | {r['polarity']} | {r['emotion8']} | {r['both']} |")
        lines.append("")
    (HERE / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
