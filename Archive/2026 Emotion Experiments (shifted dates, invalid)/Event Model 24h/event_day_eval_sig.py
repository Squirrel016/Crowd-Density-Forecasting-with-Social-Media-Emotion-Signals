"""
Significance version of the walk-forward event-day evaluation (24h-ahead).

Runs 10 seeds, KEEPS the per-seed dimension (the plain event_day_eval.py averages
it away), and tests whether emotion8 beats off on event-day error:

  1. Paired t-test across seeds   -> robust to initialization
  2. Sign / Wilcoxon across event days (seed-averaged) -> consistency over events

Does not overwrite event_day_eval.py or its output.
Output: Data/event_day_predictions_sig.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from dataset import CrowdDataset
from event_day_eval import FOLD_CUTS, STATIONS, label_event_days, train_and_predict
from train import get_device

OUT_DIR = Path(__file__).parent / "Data"
MODES = ["off", "polarity", "emotion8", "both"]
EMO_MODES = ["polarity", "emotion8", "both"]
SEEDS = list(range(42, 52))  # 10 seeds


def collect(mode: str, device) -> pd.DataFrame:
    ds = CrowdDataset(emotion_mode=mode)
    tdt = pd.to_datetime(ds._target_datetimes)
    rows = []
    for cut in FOLD_CUTS:
        cut = pd.Timestamp(cut)
        nxt = cut + pd.offsets.MonthBegin(1)
        tr = np.where(tdt < cut)[0]
        te = np.where((tdt >= cut) & (tdt < nxt))[0]
        if len(te) == 0:
            continue
        for seed in SEEDS:
            pred = train_and_predict(ds, tr, te, seed, device)
            for j, ti in enumerate(te):
                rows.append({
                    "mode": mode, "seed": seed, "datetime": tdt[ti],
                    "station_id": int(ds._station_ids[ti]),
                    "actual": float(ds._targets[ti]), "pred": float(pred[j]),
                })
        print(f"  [{mode}] {cut:%b}: {len(te)} samples x {len(SEEDS)} seeds done", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    device = get_device()
    print(f"Device: {device} | {len(SEEDS)} seeds")
    df = pd.concat([collect(m, device) for m in MODES], ignore_index=True)
    df = label_event_days(df)
    df["ae"] = (df["pred"] - df["actual"]).abs()
    OUT_DIR.mkdir(exist_ok=True)
    df.to_csv(OUT_DIR / "event_day_predictions_sig.csv", index=False, encoding="utf-8-sig")

    for sid in [1, 0]:
        for day_type, mask in [("EVENT", df.is_event), ("NORMAL", ~df.is_event)]:
            sub = df[(df.station_id == sid) & mask]
            print("\n" + "=" * 72)
            print(f"{STATIONS[sid]}  —  {day_type} days  ({len(SEEDS)} seeds)")
            print("=" * 72)
            per_seed = sub.groupby(["seed", "mode"])["ae"].mean().unstack("mode")
            off_m = per_seed["off"]
            print(f"  off  MAE : {off_m.mean():7.1f} +/- {off_m.std(ddof=1):.1f}")
            for m in EMO_MODES:
                mm = per_seed[m]
                pct = 100 * (mm - off_m) / off_m
                t, p_two = stats.ttest_rel(mm, off_m)
                p_one = p_two / 2 if mm.mean() < off_m.mean() else 1 - p_two / 2
                # per-day sign test (seed-averaged), only meaningful for event days
                pv = sub.pivot_table(index="date", columns="mode", values="ae", aggfunc="mean")
                wins = int((pv[m] < pv["off"]).sum())
                n = len(pv)
                print(
                    f"  {m:9s} MAE={mm.mean():7.1f} +/- {mm.std(ddof=1):4.1f}  "
                    f"{pct.mean():+6.1f}% +/- {pct.std(ddof=1):4.1f}  "
                    f"paired-t p={p_one:.4g}  days {wins}/{n}"
                )


if __name__ == "__main__":
    main()
