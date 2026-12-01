"""
Walk-forward event-day evaluation.

The standard chronological split puts the test window in October, which has no
real events, so it cannot measure whether emotion helps on event days. This
script instead uses expanding-window folds so that the summer/autumn event days
get out-of-sample predictions, then stratifies the error by event vs normal days.

Folds (train -> test), target-datetime based:
    < Aug 1   -> Aug   (captures 8/2 etc.)
    < Sep 1   -> Sep   (captures 9/6, 9/20, 9/21)
    < Oct 1   -> Oct
For each mode (off, emotion8) and a few seeds, collect per-sample OOS predictions,
average over seeds, label each day as event/normal by the station's own daily-peak
percentile, and compare MAE/RMSE on each group.

Output: Data/event_day_predictions.csv  and a printed comparison.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from dataset import CrowdDataset
from model import CrowdLSTM
from scaling import fit_population_scaler_on_indices, inverse_population
from train import get_device, run_epoch, set_seed

OUT_DIR = Path(__file__).parent / "Data"
MODES = ["off", "polarity", "emotion8", "both"]
SEEDS = [42, 43, 44]
EPOCHS = 50
BATCH_SIZE = 32
LR = 0.001
FOLD_CUTS = ["2026-08-01", "2026-09-01", "2026-10-01"]
EVENT_PCTL = 80  # a day is "event/high" if its peak >= this per-station percentile
STATIONS = {0: "shinyokohama", 1: "kaihinmakuhari"}


def train_and_predict(ds, train_idx, test_idx, seed, device):
    set_seed(seed)
    scaler = fit_population_scaler_on_indices(ds._seq, ds._targets, train_idx)
    ds.set_population_scaler(scaler)
    tr_loader = DataLoader(Subset(ds, train_idx), batch_size=BATCH_SIZE, shuffle=True)
    te_loader = DataLoader(Subset(ds, test_idx), batch_size=BATCH_SIZE, shuffle=False)

    model = CrowdLSTM(num_stations=2, seq_feature_dim=ds.seq_feature_dim).to(device)
    crit = nn.HuberLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    for _ in range(EPOCHS):
        run_epoch(model, tr_loader, crit, opt, device)

    model.eval()
    preds = []
    with torch.no_grad():
        for x, sid, ct, y, th in te_loader:
            p = model(x.to(device), sid.to(device), ct.to(device)).cpu().numpy()
            preds.append(p)
    return inverse_population(scaler, np.concatenate(preds))  # real scale, in test_idx order


def collect_predictions(mode, device) -> pd.DataFrame:
    ds = CrowdDataset(emotion_mode=mode)
    tdt = pd.to_datetime(ds._target_datetimes)
    rows = []
    for cut in FOLD_CUTS:
        cut = pd.Timestamp(cut)
        nxt = cut + pd.offsets.MonthBegin(1)
        train_idx = np.where(tdt < cut)[0]
        test_idx = np.where((tdt >= cut) & (tdt < nxt))[0]
        if len(test_idx) == 0:
            continue
        seed_preds = np.zeros((len(SEEDS), len(test_idx)))
        for k, seed in enumerate(SEEDS):
            seed_preds[k] = train_and_predict(ds, train_idx, test_idx, seed, device)
        mean_pred = seed_preds.mean(axis=0)
        for j, ti in enumerate(test_idx):
            rows.append(
                {
                    "mode": mode,
                    "datetime": tdt[ti],
                    "station_id": int(ds._station_ids[ti]),
                    "actual": float(ds._targets[ti]),
                    "pred": float(mean_pred[j]),
                }
            )
        print(f"  [{mode}] fold test {cut:%b}: {len(test_idx)} samples done")
    return pd.DataFrame(rows)


def label_event_days(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = df["datetime"].dt.date
    df["is_event"] = False
    for sid, g in df.groupby("station_id"):
        daily_peak = g.groupby("date")["actual"].max()
        thr = np.percentile(daily_peak, EVENT_PCTL)
        event_dates = set(daily_peak[daily_peak >= thr].index)
        mask = (df["station_id"] == sid) & (df["date"].isin(event_dates))
        df.loc[mask, "is_event"] = True
    return df


def metrics(sub: pd.DataFrame) -> tuple[float, float]:
    e = sub["pred"] - sub["actual"]
    return float(e.abs().mean()), float(np.sqrt((e**2).mean()))


def main() -> None:
    device = get_device()
    print(f"Device: {device} | seeds={SEEDS} epochs={EPOCHS}")
    all_df = pd.concat([collect_predictions(m, device) for m in MODES], ignore_index=True)
    all_df = label_event_days(all_df)
    OUT_DIR.mkdir(exist_ok=True)
    all_df.to_csv(OUT_DIR / "event_day_predictions.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 68)
    print(f"OOS error by day type (event = daily peak >= p{EVENT_PCTL} per station)")
    print("=" * 68)
    piv = all_df.pivot_table(index=["mode"], values="actual", aggfunc="count")
    for grp_name, grp in [("ALL days", all_df), ("EVENT days", all_df[all_df.is_event]),
                          ("NORMAL days", all_df[~all_df.is_event])]:
        print(f"\n--- {grp_name} ---  (n_samples per mode = {len(grp)//len(MODES)})")
        base = None
        for m in MODES:
            mae, rmse = metrics(grp[grp["mode"] == m])
            tag = ""
            if m == "off":
                base = mae
            else:
                tag = f"  ({100*(mae-base)/base:+.1f}% MAE vs off)"
            print(f"    {m:9s} MAE={mae:7.1f}  RMSE={rmse:7.1f}{tag}")

    print("\n" + "=" * 68)
    print("Per event day: off vs emotion8 MAE (station, date)")
    print("=" * 68)
    ev = all_df[all_df.is_event]
    for (sid, d), g in ev.groupby(["station_id", "date"]):
        r = {}
        for m in MODES:
            gm = g[g["mode"] == m]
            r[m] = (gm["pred"] - gm["actual"]).abs().mean()
        peak = g["actual"].max()
        print(f"  {STATIONS[sid]:14s} {d} peak={peak:6.0f}  off={r['off']:6.0f}  "
              f"emotion8={r['emotion8']:6.0f}  ({100*(r['emotion8']-r['off'])/r['off']:+.0f}%)")


if __name__ == "__main__":
    main()
