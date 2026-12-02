"""
LSTM baseline for step 6 (versions L0 .. L6).

L0 = the Event Model v4 baseline (A_all, mode "off") with nothing changed except that the
training rows are passed in, so the training boundary can be corrected:
  input   24 hourly rows ending at O = T - 24 (population, sin/cos hour and day of week)
  target  population at T; one MinMax scaler for both stations, fitted on training rows only
  model   2-layer LSTM (64), station embedding, target-hour encoding joined at the last layer
  train   nn.HuberLoss (delta = 1, so plain squared error on 0..1 data), Adam 1e-3,
          batch 32, 50 epochs
The only implementation change is speed: rows are scaled once instead of one by one. The
random numbers are drawn in the same order as in v4 (same DataLoader calls), so with the old
boundary it must reproduce the v4 predictions (checked in Archive/2026 Baseline Development,
run_step6_batch1.py). The frozen baselines use L0, L3 and L6 (run_baselines.py).

Later versions (each adds one change; see VERSIONS):
  L1  number of epochs chosen on a chronological validation block, then refit on all known rows
  L2  + one 0..1 scale per station (0..1 keeps nn.HuberLoss equal to squared error)
  L3  + nonlinear output head: Linear -> ReLU -> Linear instead of one Linear layer
  L4  + the 15 LightGBM features (features.py) joined to the head input. People-type features use
      the station's 0..1 scale, anomaly ratios use log(clip(r, 0.2, 5)); missing values get the
      training mean of the station plus a missing flag per feature
  L5  + L1 loss (nn.L1Loss on the scaled target) instead of squared error
  L6  + residual target: (y - ref_target) / station range; rows without ref_target are dropped
      from training
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from scaling import fit_minmax_scaler, inverse_population, transform_population
from time_encoding import TIME_FEATURE_DIM, encode_time_features

WINDOW, HORIZON = 24, 24
EPOCHS, BATCH, LR = 50, 32, 1e-3
EMBEDDING_DIM = 4
HEAD_HIDDEN = 32


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ------------------------------------------------------------------------------- data
@dataclass
class Samples:
    """One row per (station, target hour) that has a full input window."""
    station: np.ndarray      # (n,)
    target_time: np.ndarray  # (n,) datetime64
    pop: np.ndarray          # (n, 24) people, rows O-23 .. O
    time: np.ndarray         # (n, 24, 4) sin/cos encodings of the input rows
    target_enc: np.ndarray   # (n, 4) sin/cos encoding of the target hour
    y: np.ndarray            # (n,) people


def build_samples(crowd: pd.DataFrame) -> Samples:
    parts = []
    for sid, g in crowd.groupby("station_id", sort=True):
        g = g.sort_values("datetime")
        pop = g["population"].to_numpy(np.float32)
        enc = encode_time_features(g["hour"].to_numpy(np.float32), g["dow"].to_numpy(np.float32)).astype(np.float32)
        starts = np.arange(len(g) - WINDOW - HORIZON + 1)
        win = starts[:, None] + np.arange(WINDOW)
        ti = starts + WINDOW + HORIZON - 1
        parts.append(Samples(np.full(len(starts), sid, np.int64), g["datetime"].to_numpy()[ti],
                             pop[win], enc[win], enc[ti], pop[ti]))
    return Samples(*[np.concatenate([getattr(p, f) for p in parts]) for f in Samples.__dataclass_fields__])


# ------------------------------------------------------------------------------ model
class CrowdLSTM(nn.Module):
    """Identical to Event Model v4/A_all/model.py (same layer order = same initial weights)."""

    def __init__(self, num_stations: int = 2, hidden: int = 64, layers: int = 2, head: str = "linear",
                 n_feat: int = 0) -> None:
        super().__init__()
        self.station_embedding = nn.Embedding(num_stations, EMBEDDING_DIM)
        self.lstm = nn.LSTM(1 + TIME_FEATURE_DIM + EMBEDDING_DIM, hidden, layers, batch_first=True)
        d = hidden + TIME_FEATURE_DIM + n_feat
        self.fc = (nn.Linear(d, 1) if head == "linear"
                   else nn.Sequential(nn.Linear(d, HEAD_HIDDEN), nn.ReLU(), nn.Linear(HEAD_HIDDEN, 1)))

    def forward(self, x_seq, station_id, current_time, feats=None):
        emb = self.station_embedding(station_id).unsqueeze(1).expand(-1, x_seq.size(1), -1)
        out, _ = self.lstm(torch.cat([x_seq, emb], dim=-1))
        parts = [out[:, -1, :], current_time] + ([] if feats is None else [feats])
        return self.fc(torch.cat(parts, dim=-1)).squeeze(-1)


# ------------------------------------------------------------------------------ train
def _batches(n: int, shuffle: bool) -> DataLoader:
    """Index batches; the same DataLoader settings as v4, so the same random draws."""
    return DataLoader(range(n), batch_size=BATCH, shuffle=shuffle, collate_fn=torch.tensor)


def scaled_tensors(s: Samples, idx: np.ndarray, scaler):
    pop = transform_population(s.pop[idx], scaler)
    y = transform_population(s.y[idx], scaler)
    x = np.concatenate([pop[..., None], s.time[idx]], axis=-1)
    return (torch.from_numpy(x), torch.from_numpy(s.station[idx]), torch.from_numpy(s.target_enc[idx]),
            torch.from_numpy(y))


def train_l0(s: Samples, tr: np.ndarray, te: np.ndarray, seed: int, epochs: int = EPOCHS) -> np.ndarray:
    """Train on rows `tr`, return predictions (people) for rows `te`."""
    set_seed(seed)
    scaler = fit_minmax_scaler(np.concatenate([s.pop[tr].ravel(), s.y[tr]]))
    x, sid, enc, y = scaled_tensors(s, tr, scaler)
    loader = _batches(len(tr), shuffle=True)
    model, crit = CrowdLSTM(), nn.HuberLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    model.train()
    for _ in range(epochs):
        for b in loader:
            opt.zero_grad()
            crit(model(x[b], sid[b], enc[b]), y[b]).backward()
            opt.step()
    model.eval()
    xt, sidt, enct, _ = scaled_tensors(s, te, scaler)
    with torch.no_grad():
        p = torch.cat([model(xt[i:i + BATCH], sidt[i:i + BATCH], enct[i:i + BATCH])
                       for i in range(0, len(te), BATCH)]).numpy()
    return inverse_population(scaler, p)


# ------------------------------------------------------------------ versions (batch 2 on)
@dataclass(frozen=True)
class Config:
    per_station_scale: bool = False
    head: str = "linear"          # "linear" | "mlp"
    features: bool = False
    loss: str = "huber"           # "huber" | "l1"
    target: str = "direct"        # "direct" | "residual"


VERSIONS = {"L1": Config(), "L2": Config(per_station_scale=True),
            "L3": Config(per_station_scale=True, head="mlp"),
            "L4": Config(per_station_scale=True, head="mlp", features=True),
            "L5": Config(per_station_scale=True, head="mlp", features=True, loss="l1"),
            "L6": Config(per_station_scale=True, head="mlp", features=True, loss="l1", target="residual")}

POP_FEATS = ["lag_24", "lag_48", "lag_168", "lag_336", "recent_mean_24", "recent_max_24", "recent_mean_168", "ref_target"]
RATIO_FEATS = ["anom_origin", "anom_recent_24"]


def build_features(crowd: pd.DataFrame, s: Samples) -> pd.DataFrame:
    """features.py rows aligned with the samples (same station and target hour)."""
    from features import make_features
    t = pd.DataFrame({"station_id": s.station, "datetime": pd.to_datetime(s.target_time)})
    f = make_features(crowd, t, HORIZON).reset_index(drop=True)
    return f.assign(day_type=f["day_type"].astype(int), station_id=f["station_id"].astype(int))


def _feature_matrix(fx: pd.DataFrame, s: Samples, tr: np.ndarray, idx: np.ndarray, scaler) -> np.ndarray:
    """(len(idx), 25) float32: 10 numeric + 10 missing flags + station, holiday, day type x 3."""
    cols = []
    for c in POP_FEATS + RATIO_FEATS:
        v = fx[c].to_numpy(float)
        z = np.full(len(v), np.nan)
        ok = ~np.isnan(v)
        if c in POP_FEATS:
            z[ok] = scaler.forward(v[ok], s.station[ok])
        else:
            z[ok] = np.log(np.clip(v[ok], 0.2, 5.0))
        for k in (0, 1):                                   # fill with the station's training mean
            m = s.station == k
            fill = np.nanmean(z[tr][s.station[tr] == k]) if (~np.isnan(z[tr][s.station[tr] == k])).any() else 0.0
            z[m & np.isnan(z)] = fill
        cols.append(z[idx])
    flags = [np.isnan(fx[c].to_numpy(float))[idx].astype(float) for c in POP_FEATS + RATIO_FEATS]
    dt = fx["day_type"].to_numpy()[idx]
    cal = [s.station[idx].astype(float), fx["is_holiday"].to_numpy(float)[idx], *[(dt == k).astype(float) for k in (0, 1, 2)]]
    return np.stack(cols + flags + cal, axis=1).astype(np.float32)


class PopScaler:
    """0..1 scaling fitted on training rows only: one scale, or one per station."""

    def __init__(self, s: Samples, tr: np.ndarray, per_station: bool) -> None:
        sid = s.station[tr]
        lo, hi = np.zeros(2), np.zeros(2)
        for k in (0, 1):
            m = (sid == k) if per_station else np.ones(len(tr), bool)
            v = np.concatenate([s.pop[tr][m].ravel(), s.y[tr][m]]).astype(float)
            lo[k], hi[k] = v.min(), v.max()
        self.scale = 1.0 / (hi - lo)
        self.shift = -lo * self.scale

    def forward(self, v: np.ndarray, station: np.ndarray) -> np.ndarray:
        shape = (-1,) + (1,) * (v.ndim - 1)
        return (v.astype(float) * self.scale[station].reshape(shape)
                + self.shift[station].reshape(shape)).astype(np.float32)

    def inverse(self, v: np.ndarray, station: np.ndarray) -> np.ndarray:
        return (np.asarray(v, float) - self.shift[station]) / self.scale[station]


def _tensors(s: Samples, idx: np.ndarray, scaler: PopScaler):
    st = s.station[idx]
    x = np.concatenate([scaler.forward(s.pop[idx], st)[..., None], s.time[idx]], axis=-1)
    return (torch.from_numpy(x), torch.from_numpy(st), torch.from_numpy(s.target_enc[idx]),
            torch.from_numpy(scaler.forward(s.y[idx], st)))


def fit_predict(s: Samples, tr: np.ndarray, ev: np.ndarray, seed: int, cfg: Config, epochs: int,
                every_epoch: bool = False, fx: pd.DataFrame | None = None) -> np.ndarray:
    """Train on rows `tr` for `epochs`; predictions (people) for rows `ev`.
    every_epoch=True returns (epochs, len(ev)), the predictions after each epoch. Evaluation
    draws no random numbers, so it does not change the training. fx: build_features() output,
    needed when cfg.features or cfg.target == "residual"."""
    set_seed(seed)
    if cfg.target == "residual":
        tr = tr[~np.isnan(fx["ref_target"].to_numpy(float)[tr])]
    scaler = PopScaler(s, tr, cfg.per_station_scale)
    x, sid, enc, y = _tensors(s, tr, scaler)
    xe, side, ence, _ = _tensors(s, ev, scaler)
    ft = fe = None
    if cfg.features:
        ft = torch.from_numpy(_feature_matrix(fx, s, tr, tr, scaler))
        fe = torch.from_numpy(_feature_matrix(fx, s, tr, ev, scaler))
    b_ev = None
    if cfg.target == "residual":
        b = fx["ref_target"].to_numpy(float)
        y = torch.from_numpy(((s.y[tr].astype(float) - b[tr]) * scaler.scale[s.station[tr]]).astype(np.float32))
        b_ev = b[ev]
    loader = _batches(len(tr), shuffle=True)
    model = CrowdLSTM(head=cfg.head, n_feat=0 if ft is None else ft.shape[1])
    crit = nn.HuberLoss() if cfg.loss == "huber" else nn.L1Loss()
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    def predict():
        model.eval()
        with torch.no_grad():
            p = torch.cat([model(xe[i:i + BATCH], side[i:i + BATCH], ence[i:i + BATCH],
                                 None if fe is None else fe[i:i + BATCH])
                           for i in range(0, len(ev), BATCH)]).numpy()
        model.train()
        if b_ev is not None:
            return b_ev + p.astype(float) / scaler.scale[s.station[ev]]
        return scaler.inverse(p, s.station[ev])

    out = []
    model.train()
    for _ in range(epochs):
        for b in loader:
            opt.zero_grad()
            crit(model(x[b], sid[b], enc[b], None if ft is None else ft[b]), y[b]).backward()
            opt.step()
        if every_epoch:
            out.append(predict())
    return np.stack(out) if every_epoch else predict()
