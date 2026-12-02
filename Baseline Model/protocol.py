"""
Fixed evaluation protocol of the frozen baseline (do not change after 2026-12-02).

Training labels  : only those known when a fold's first test forecast is issued
                   (t <= first test hour - 24 h), Fold.label_known.
Validation block : the last whole days of that period, 7 days for Aug, 14 for Sep and Oct
                   (Aug 7/24-7/30, Sep 8/17-8/30, Oct 9/16-9/29); the inner training labels
                   end 24 h before the block. Same block for both stations, all seeds and
                   every model.
Refit            : every model is refit on all known rows before predicting the test month.

Verified by the step-6 scripts (Archive/2026 Baseline Development), from which the code is
taken unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from common import STATIONS
from evaluate import attach, compare_days

HORIZON = 24
H = pd.Timedelta(hours=HORIZON)
SEEDS = list(range(42, 52))
VAL_DAYS = {"Aug": 7, "Sep": 14, "Oct": 14}
MAX_EPOCHS, PATIENCE = 100, 10


def val_bounds(f):
    end = f.test_start - H                                  # exclusive; last known label is `end` itself
    return end - pd.Timedelta(days=VAL_DAYS[f.name]), end


def masks(f, t: pd.Series) -> dict:
    """Boolean rows of a fold: known (refit), inner (training before validation), val, test."""
    v0, v1 = val_bounds(f)
    return {"known": f.label_known(t).to_numpy(), "inner": (t <= v0 - H).to_numpy(),
            "val": ((t >= v0) & (t < v1)).to_numpy(), "test": f.is_test(t).to_numpy()}


def best_epoch(v: np.ndarray) -> int:
    """Best epoch (1-based) when training would stop after PATIENCE epochs without improvement."""
    best, at = np.inf, 0
    for i, x in enumerate(v, 1):
        if x < best:
            best, at = x, i
        elif i - at >= PATIENCE:
            break
    return at


# --------------------------------------------------------------------------- comparisons
def seed_mae(p, sid, flt):
    m = attach(p)
    m = m[m.station_id == sid]
    if flt:
        m = m[m[flt]]
    return m.groupby("seed")["ae"].mean().to_numpy()


def compare_line(models, a, b, sid, flt, lab):
    """One markdown row: day-level paired tests and the test over seeds. A difference counts
    only if days AND seeds agree (day-level tests ignore training randomness)."""
    r = compare_days(models[a], models[b], sid, flt)
    sa, sb = seed_mae(models[a], sid, flt), seed_mae(models[b], sid, flt)
    if len(sa) > 1 and len(sb) > 1:
        ps = stats.ttest_ind(sa, sb, equal_var=False).pvalue
    elif len(sa) > 1 or len(sb) > 1:
        ps = stats.ttest_1samp(sa, sb[0]).pvalue if len(sa) > 1 else stats.ttest_1samp(sb, sa[0]).pvalue
    else:
        ps = np.nan
    return (f"| {STATIONS[sid]} | {lab} ({r['n_days']}) | {a} | {b} | {r['mae_a']:.1f} | {r['mae_b']:.1f} | "
            f"{r['delta_pct']:+.1f}% | {r['p_t_two_sided']:.3f} | {r['p_wilcoxon_two_sided']:.3f} | "
            f"{ps:.3f} | {r['days_a_better']}/{r['n_days']} |")
