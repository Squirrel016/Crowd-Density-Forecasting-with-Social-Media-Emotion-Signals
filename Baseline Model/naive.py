"""
Naive reference forecasts for the common test set (no training).

historical_median : median of the same station x day type x hour over the labels known at the
                    fold's first test forecast (Fold.label_known)
lag(hours)        : the observed value `hours` before the target (24 = same hour
                    yesterday, 168 = same hour last week). Only valid as a forecast when
                    hours >= the forecast horizon.
"""

from __future__ import annotations

import pandas as pd

from common import FOLDS, load_crowd, test_targets


def historical_median(crowd: pd.DataFrame | None = None) -> pd.DataFrame:
    crowd = load_crowd() if crowd is None else crowd
    test = test_targets(crowd)
    parts = []
    for f in FOLDS:
        hist = crowd[f.label_known(crowd["datetime"])]
        base = hist.groupby(["station_id", "day_type", "hour"])["population"].median().rename("pred")
        t = test[test["fold"] == f.name].join(base, on=["station_id", "day_type", "hour"])
        parts.append(t[["station_id", "datetime", "pred"]])
    return pd.concat(parts, ignore_index=True)


def lag(hours: int, crowd: pd.DataFrame | None = None) -> pd.DataFrame:
    crowd = load_crowd() if crowd is None else crowd
    test = test_targets(crowd)
    series = crowd.set_index(["station_id", "datetime"])["population"]
    keys = pd.MultiIndex.from_arrays([test["station_id"], test["datetime"] - pd.Timedelta(hours=hours)])
    return pd.DataFrame({"station_id": test["station_id"], "datetime": test["datetime"],
                         "pred": series.reindex(keys).to_numpy()})
