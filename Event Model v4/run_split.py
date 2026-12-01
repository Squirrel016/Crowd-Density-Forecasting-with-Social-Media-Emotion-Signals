"""
Run the v4 significance evaluation split by emotion mode, so the modes of one
variant train in parallel processes. The model code is NOT modified: each worker
imports the folder's own event_day_eval_sig.collect(mode, device), which is exactly
what event_day_eval_sig.main() calls for each mode in turn (same seeds, folds,
epochs), and saves Data/pred_<mode>.csv. merge() then rebuilds the same
Data/event_day_predictions_sig.csv that main() would write.

`off` does not read emotion features, so its predictions are identical in
A_all and A_exact (confirmed in v3); it is run once (in A_all) and reused.

  python run_split.py --threads 2         # run all jobs, then merge + summarize
  python run_split.py --merge-only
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
MODES = ["off", "polarity", "emotion8", "both"]
JOBS = [("A_all", m) for m in MODES] + [("A_exact", m) for m in MODES if m != "off"]
OFF_SOURCE = {"A_all": "A_all", "A_exact": "A_all"}


def log(msg: str) -> None:
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(HERE / "run_split.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def worker(variant: str, mode: str) -> None:
    folder = HERE / variant
    os.chdir(folder)
    sys.path.insert(0, str(folder))
    import event_day_eval_sig as E
    from train import get_device

    df = E.collect(mode, get_device())
    (folder / "Data").mkdir(exist_ok=True)
    df.to_csv(folder / "Data" / f"pred_{mode}.csv", index=False, encoding="utf-8-sig")


def merge() -> None:
    import pandas as pd

    for variant, off_src in OFF_SOURCE.items():
        folder = HERE / variant
        sys.path.insert(0, str(folder))
        from event_day_eval import label_event_days  # identical code in every folder

        parts = []
        for m in MODES:
            src = HERE / (off_src if m == "off" else variant) / "Data" / f"pred_{m}.csv"
            parts.append(pd.read_csv(src, parse_dates=["datetime"]))
        df = pd.concat(parts, ignore_index=True)
        df = label_event_days(df)
        df["ae"] = (df["pred"] - df["actual"]).abs()
        df.to_csv(folder / "Data" / "event_day_predictions_sig.csv", index=False, encoding="utf-8-sig")
        log(f"merged {variant}: {len(df)} rows")
        sys.path.remove(str(folder))
    subprocess.run([sys.executable, "-W", "ignore", "summarize_v4.py"], cwd=HERE,
                   stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, check=True)
    log("RESULTS.md written")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--worker", nargs=2)
    args = ap.parse_args()
    if args.worker:
        worker(*args.worker)
        return
    if not args.merge_only:
        env = {**os.environ, "OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads),
               "PYTHONIOENCODING": "utf-8"}
        log(f"start {len(JOBS)} jobs x {args.threads} threads: {JOBS}")
        procs = []
        for v, m in JOBS:
            fh = open(HERE / v / f"run_{m}.log", "w", encoding="utf-8")
            p = subprocess.Popen([sys.executable, "-W", "ignore", __file__, "--worker", v, m],
                                 env=env, stdout=fh, stderr=subprocess.STDOUT)
            procs.append((v, m, p, fh, time.time()))
            log(f"launched {v}/{m} (pid {p.pid})")
        failed = []
        for v, m, p, fh, t0 in procs:
            p.wait()
            fh.close()
            mins = (time.time() - t0) / 60
            if p.returncode == 0:
                log(f"finished {v}/{m} in {mins:.0f} min")
            else:
                failed.append(f"{v}/{m}")
                log(f"FAILED {v}/{m} (exit {p.returncode}) — see {v}/run_{m}.log")
        if failed:
            log(f"stopping before merge; failed={failed}")
            raise SystemExit(1)
    merge()
    log("all done")


if __name__ == "__main__":
    main()
