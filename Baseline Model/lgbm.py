"""
LightGBM baseline (the main baseline, frozen 2026-12-02).

Residual target: the model predicts y - b, b = ref_target (the point-in-time historical median
of the same station x day type x hour); the forecast is b + prediction. L1 loss, the 15 features
of features.py. Settings come from a 12-point grid with early stopping on the fold's validation
block (protocol.py); the lowest validation MAE wins, ties within 1 % go to the simpler setting;
then the model is refit on all known rows.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import FOLDS
from features import HORIZON, make_features
from protocol import masks

MAX_ROUNDS, PATIENCE = 3000, 100
PARAMS = dict(objective="regression_l1", metric="l1", learning_rate=0.03, feature_fraction=0.9, bagging_fraction=1.0,
              bagging_freq=0, verbose=-1, seed=0, deterministic=True, force_col_wise=True, num_threads=8)
GRID = [dict(num_leaves=nl, min_data_in_leaf=md, lambda_l2=l2)
        for nl in (7, 15, 31) for md in (20, 60) for l2 in (0.0, 5.0)]


def fit(params, X, y, rounds, Xv=None, yv=None):
    ds = lgb.Dataset(X, y, categorical_feature=["station_id", "day_type"], free_raw_data=False)
    if Xv is None:
        return lgb.train({**PARAMS, **params}, ds, num_boost_round=rounds)
    return lgb.train({**PARAMS, **params}, ds, num_boost_round=rounds,
                     valid_sets=[lgb.Dataset(Xv, yv, reference=ds)],
                     callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])


def predict_residual(crowd: pd.DataFrame, X: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(test predictions, tuning table). X: optional feature table (same rows as `crowd`), so
    that extra information can be added to the frozen baseline; default = the 15 features."""
    rows = crowd[["station_id", "datetime", "population"]].reset_index(drop=True)
    X = make_features(crowd, rows[["station_id", "datetime"]], HORIZON) if X is None else X
    y, b, t, sid = (rows["population"].to_numpy(float), X["ref_target"].to_numpy(float), rows["datetime"],
                    rows["station_id"].to_numpy())
    ok, parts, tabs = ~np.isnan(b), [], []
    for f in FOLDS:
        m = masks(f, t)
        tr, va, kn, te = m["inner"] & ok, m["val"] & ok, m["known"] & ok, m["test"]
        g = []
        for gp in GRID:
            mod = fit(gp, X[tr].reset_index(drop=True), y[tr] - b[tr], MAX_ROUNDS,
                      X[va].reset_index(drop=True), y[va] - b[va])
            e = np.abs(b[va] + mod.predict(X[va], num_iteration=mod.best_iteration) - y[va])
            g.append({**gp, "trees": mod.best_iteration, "val_mae": e.mean(),
                      "val_MK": e[sid[va] == 1].mean(), "val_SY": e[sid[va] == 0].mean()})
        g = pd.DataFrame(g)
        near = g[g.val_mae <= g.val_mae.min() * 1.01]
        best = near.sort_values(["num_leaves", "min_data_in_leaf", "lambda_l2"], ascending=[True, False, False]).iloc[0]
        g["chosen"] = g.index == best.name
        tabs.append(g.assign(fold=f.name))
        params = {"num_leaves": int(best.num_leaves), "min_data_in_leaf": int(best.min_data_in_leaf),
                  "lambda_l2": float(best.lambda_l2)}
        mod = fit(params, X[kn].reset_index(drop=True), y[kn] - b[kn], int(best.trees))
        parts.append(rows.loc[te, ["station_id", "datetime"]].assign(pred=b[te] + mod.predict(X[te])))
    return pd.concat(parts, ignore_index=True), pd.concat(tabs, ignore_index=True)
