"""
Set up the v3 Event-Model experiments (one folder per collection variant).

Each folder under "Event Model v3/" is a self-contained copy of the 24h-ahead
event-day model ("Event Model 24h/*.py", unchanged code) plus its own inputs:
  processed_data.csv   Shin-Yokohama (0) + Kaihin-Makuhari (1) crowd,
                       2026-07-01 11:00 .. 2026-10-31 23:00 (study period)
  emotion_features.csv from build_emotion_features_v3.py for that variant

Variants: scheme A/B/C (station / venue / area+event words) x {all, exact}.

Run order:
  1. python preprocess_new_data.py            # raw crowd -> new_data_processed.csv
  2. python make_v3_experiments.py --crowd    # folders + code + processed_data.csv
  3. (after Emotion Analyze Model/score_tweets.py)
     python make_v3_experiments.py --emotion  # emotion_features.csv per folder
  4. cd "Event Model v3/<variant>" && python event_day_eval_sig.py
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
SRC_CODE = ROOT / "Event Model 24h"
EXP_ROOT = ROOT / "Event Model v3"
FULL_TABLE = ROOT / "new_data_processed.csv"
MAPPING = ROOT / "station_mapping.csv"
BUILDER = ROOT / "Emotion Analyze Model" / "build_emotion_features_v3.py"
STUDY_END = pd.Timestamp("2026-11-01 00:00")  # exclusive

EVENT_STATIONS = {"新横浜駅周辺": 0, "海浜幕張駅周辺": 1}
VARIANTS = [(s, exact) for s in "ABC" for exact in (False, True)]


def folder(scheme: str, exact: bool) -> Path:
    return EXP_ROOT / f"{scheme}_{'exact' if exact else 'all'}"


def setup_crowd() -> None:
    mapping = pd.read_csv(MAPPING)
    name_to_id = dict(zip(mapping["station_jp"], mapping["station_name"]))
    recode = {name_to_id[n]: new for n, new in EVENT_STATIONS.items()}
    df = pd.read_csv(FULL_TABLE, parse_dates=["datetime"])
    sub = df[df["station_name"].isin(recode) & (df["datetime"] < STUDY_END)].copy()
    sub["station_name"] = sub["station_name"].map(recode)
    sub = sub.sort_values(["station_name", "datetime"]).reset_index(drop=True)
    print(f"crowd subset: {len(sub)} rows, {sub.datetime.min()} .. {sub.datetime.max()}, "
          f"per station {sub.station_name.value_counts().sort_index().to_dict()}")

    code_files = sorted(SRC_CODE.glob("*.py"))
    for scheme, exact in VARIANTS:
        dst = folder(scheme, exact)
        dst.mkdir(parents=True, exist_ok=True)
        for f in code_files:
            shutil.copy2(f, dst / f.name)
        sub.to_csv(dst / "processed_data.csv", index=False, encoding="utf-8-sig")
        print(f"  {dst.name}: {len(code_files)} code files + processed_data.csv")


def setup_emotion() -> None:
    for scheme, exact in VARIANTS:
        dst = folder(scheme, exact)
        cmd = [sys.executable, str(BUILDER), "--scheme", scheme, "--out", str(dst / "emotion_features.csv")]
        if exact:
            cmd.append("--exact")
        subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crowd", action="store_true")
    ap.add_argument("--emotion", action="store_true")
    args = ap.parse_args()
    if not (args.crowd or args.emotion):
        ap.error("pass --crowd and/or --emotion")
    if args.crowd:
        setup_crowd()
    if args.emotion:
        setup_emotion()


if __name__ == "__main__":
    main()
