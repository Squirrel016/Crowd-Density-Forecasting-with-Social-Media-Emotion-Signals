"""
Shared data access and split rules for every model in the comparison
(LightGBM, LSTM, naive methods). One definition of the data, holidays and folds,
so all models are trained and scored on exactly the same targets.

Data   : corrected hourly crowd table ../Crowd Data/crowd_hourly.csv (preprocess_crowd_data.py,
         date fix of 2026-12-02), two event stations re-encoded as
         0 = Shin-Yokohama (新横浜駅周辺), 1 = Kaihin-Makuhari (海浜幕張駅周辺).
Period : 2026-07-01 00:00 .. 2026-10-31 23:00 (study period).
Folds  : walk-forward by TARGET time. Fold k tests one month and may train on any
         target before that month:
           fold 1: test 2026-08 | fold 2: test 2026-09 | fold 3: test 2026-10
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CROWD_TABLE = ROOT / "Crowd Data" / "crowd_hourly.csv"
STATION_MAPPING = ROOT / "Crowd Data" / "station_mapping.csv"

STUDY_START = pd.Timestamp("2026-07-01 00:00")
STUDY_END = pd.Timestamp("2026-11-01 00:00")  # exclusive
STATIONS = {0: "Shin-Yokohama", 1: "Kaihin-Makuhari"}
STATION_JP = {0: "新横浜駅周辺", 1: "海浜幕張駅周辺"}

# Japanese national holidays, Jul-Nov 2026 (Cabinet Office rules; none falls on a Sunday,
# so there are no substitute holidays). 9/22 lies between two holidays -> citizens' holiday.
HOLIDAYS = {pd.Timestamp(d).date() for d in [
    "2026-07-20",  # Marine Day
    "2026-08-11",  # Mountain Day
    "2026-09-21",  # Respect for the Aged Day
    "2026-09-22",  # citizens' holiday
    "2026-09-23",  # Autumnal Equinox Day
    "2026-10-12",  # Sports Day
    "2026-11-03",  # Culture Day
    "2026-11-23",  # Labour Thanksgiving Day
]}


@dataclass(frozen=True)
class Fold:
    name: str
    test_start: pd.Timestamp
    test_end: pd.Timestamp  # exclusive

    def is_train(self, t: pd.Series) -> pd.Series:
        return t < self.test_start

    def label_known(self, t: pd.Series, horizon: int = 24) -> pd.Series:
        """Stricter training rule (step 6): the label at t is already known when the fold's
        FIRST test forecast is issued, i.e. t <= origin of the first test hour. `is_train`
        is kept unchanged because the day labels in evaluate.py and steps 1-5 use it."""
        return t <= self.test_start - pd.Timedelta(hours=horizon)

    def is_test(self, t: pd.Series) -> pd.Series:
        return (t >= self.test_start) & (t < self.test_end)


FOLDS = [
    Fold("Aug", pd.Timestamp("2026-08-01"), pd.Timestamp("2026-09-01")),
    Fold("Sep", pd.Timestamp("2026-09-01"), pd.Timestamp("2026-10-01")),
    Fold("Oct", pd.Timestamp("2026-10-01"), pd.Timestamp("2026-11-01")),
]


def day_type(d) -> str:
    """weekday | saturday | sunday_holiday (national holidays count as Sunday)."""
    if d in HOLIDAYS or d.weekday() == 6:
        return "sunday_holiday"
    return "saturday" if d.weekday() == 5 else "weekday"


def load_crowd() -> pd.DataFrame:
    """Hourly crowd of the two event stations with calendar columns.

    Columns: station_id, datetime, population, date, hour, dow, is_holiday, day_type.
    """
    mapping = pd.read_csv(STATION_MAPPING)
    jp_to_code = dict(zip(mapping["station_jp"], mapping["station_name"]))
    code_to_id = {jp_to_code[jp]: sid for sid, jp in STATION_JP.items()}
    df = pd.read_csv(CROWD_TABLE, parse_dates=["datetime"])
    df = df[df["station_name"].isin(code_to_id)]
    df = df[(df["datetime"] >= STUDY_START) & (df["datetime"] < STUDY_END)].copy()
    df["station_id"] = df["station_name"].map(code_to_id)
    df = df[["station_id", "datetime", "population"]].sort_values(["station_id", "datetime"])
    df = df.reset_index(drop=True)
    df["date"] = df["datetime"].dt.date
    df["hour"] = df["datetime"].dt.hour
    df["dow"] = df["datetime"].dt.dayofweek
    df["is_holiday"] = df["date"].isin(HOLIDAYS)
    df["day_type"] = df["date"].map(day_type)
    _check_complete(df)
    return df


def _check_complete(df: pd.DataFrame) -> None:
    expected = pd.date_range(STUDY_START, STUDY_END - pd.Timedelta(hours=1), freq="h")
    for sid, g in df.groupby("station_id"):
        if len(g) != len(expected) or not (g["datetime"].to_numpy() == expected.to_numpy()).all():
            raise ValueError(f"station {sid}: hourly series is not complete over the study period")


def test_targets(crowd: pd.DataFrame | None = None) -> pd.DataFrame:
    """Every (station, hour) of the three test months, with its fold and actual value.

    This is THE common test set: every model must predict exactly these rows.
    """
    crowd = load_crowd() if crowd is None else crowd
    parts = []
    for f in FOLDS:
        sub = crowd[f.is_test(crowd["datetime"])].copy()
        sub["fold"] = f.name
        parts.append(sub)
    out = pd.concat(parts, ignore_index=True)
    return out.rename(columns={"population": "actual"})
