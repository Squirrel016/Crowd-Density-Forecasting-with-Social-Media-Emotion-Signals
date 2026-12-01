"""
v5: same-day tweet features (build_emotion_features_sameday.py), horizons 1 h and 3 h, scheme A_all.

Folders h01 / h03 / h06 / h12 are copies of "Event Model v4/A_all" with ONLY
dataset.PREDICTION_HORIZON changed (1, 3, 6, 12 hours). The 24 h result is the
existing "Event Model v4/A_all". Every (horizon, mode) pair runs as its own process
with 1 torch thread; each worker calls the folder's unchanged
event_day_eval_sig.collect(mode, device) and saves Data/pred_<mode>.csv; merge()
rebuilds Data/event_day_predictions_sig.csv (same as event_day_eval_sig.main()).

  python run_horizon.py --threads 1
  python run_horizon.py --merge-only
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
MODES = ["off", "volume", "polarity", "emotion8", "both"]
FOLDERS = ["h01", "h03"]
JOBS = [(f, m) for f in FOLDERS for m in MODES]


def log(msg: str) -> None:
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(HERE / "run_v5.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def worker(folder_name: str, mode: str) -> None:
    folder = HERE / folder_name
    os.chdir(folder)
    sys.path.insert(0, str(folder))
    import dataset
    import event_day_eval_sig as E
    from train import get_device

    print(f"PREDICTION_HORIZON={dataset.PREDICTION_HORIZON}", flush=True)
    df = E.collect(mode, get_device())
    (folder / "Data").mkdir(exist_ok=True)
    df.to_csv(folder / "Data" / f"pred_{mode}.csv", index=False, encoding="utf-8-sig")


def merge() -> None:
    import pandas as pd

    for name in FOLDERS:
        folder = HERE / name
        sys.path.insert(0, str(folder))
        from event_day_eval import label_event_days  # identical code in every folder

        df = pd.concat([pd.read_csv(folder / "Data" / f"pred_{m}.csv", parse_dates=["datetime"]) for m in MODES],
                       ignore_index=True)
        df = label_event_days(df)
        df["ae"] = (df["pred"] - df["actual"]).abs()
        df.to_csv(folder / "Data" / "event_day_predictions_sig.csv", index=False, encoding="utf-8-sig")
        log(f"merged {name}: {len(df)} rows")
        sys.path.remove(str(folder))
    subprocess.run([sys.executable, "-W", "ignore", "summarize_v5.py"], cwd=HERE,
                   stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, check=True)
    log("RESULTS.md written")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--worker", nargs=2)
    args = ap.parse_args()
    if args.worker:
        worker(*args.worker)
        return
    if not args.merge_only:
        env = {**os.environ, "OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads),
               "PYTHONIOENCODING": "utf-8"}
        log(f"start {len(JOBS)} jobs x {args.threads} threads")
        procs = []
        for f, m in JOBS:
            fh = open(HERE / f / f"run_{m}.log", "w", encoding="utf-8")
            p = subprocess.Popen([sys.executable, "-W", "ignore", __file__, "--worker", f, m],
                                 env=env, stdout=fh, stderr=subprocess.STDOUT)
            procs.append((f, m, p, fh, time.time()))
            log(f"launched {f}/{m} (pid {p.pid})")
        failed = []
        for f, m, p, fh, t0 in procs:
            p.wait()
            fh.close()
            mins = (time.time() - t0) / 60
            if p.returncode == 0:
                log(f"finished {f}/{m} in {mins:.0f} min")
            else:
                failed.append(f"{f}/{m}")
                log(f"FAILED {f}/{m} (exit {p.returncode}) — see {f}/run_{m}.log")
        if failed:
            log(f"stopping before merge; failed={failed}")
            raise SystemExit(1)
    merge()
    log("all done")


if __name__ == "__main__":
    main()
