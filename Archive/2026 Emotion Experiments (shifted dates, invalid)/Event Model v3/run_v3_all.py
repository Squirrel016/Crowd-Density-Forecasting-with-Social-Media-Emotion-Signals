"""
Run the full significance evaluation (event_day_eval_sig.py: 10 seeds x 4 modes,
walk-forward Aug/Sep/Oct) for every v3 variant, several at a time on the CPU.

  python run_v3_all.py --workers 3 --threads 4

Each variant runs in its own folder with OMP/MKL threads capped, logs to
<variant>/run.log, and is skipped if its Data/event_day_predictions_sig.csv
already exists (resumable). After every finished variant RESULTS.md is rebuilt
via summarize_v3.py, so partial results are always readable.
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
ORDER = ["A_all", "A_exact", "B_all", "B_exact", "C_all", "C_exact"]


def log(msg: str) -> None:
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(HERE / "run_v3_all.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    env = {**os.environ, "OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads),
           "PYTHONIOENCODING": "utf-8"}

    queue = [v for v in ORDER if not (HERE / v / "Data" / "event_day_predictions_sig.csv").exists()]
    for v in ORDER:
        if v not in queue:
            log(f"skip {v} (already done)")
        elif not (HERE / v / "emotion_features.csv").exists():
            raise SystemExit(f"{v}: emotion_features.csv missing — run make_v3_experiments.py --emotion")
    log(f"start: {queue} | workers={args.workers} threads={args.threads}")

    running: dict[str, tuple[subprocess.Popen, float, object]] = {}
    failed = []
    while queue or running:
        while queue and len(running) < args.workers:
            v = queue.pop(0)
            fh = open(HERE / v / "run.log", "w", encoding="utf-8")
            p = subprocess.Popen([sys.executable, "-W", "ignore", "event_day_eval_sig.py"],
                                 cwd=HERE / v, env=env, stdout=fh, stderr=subprocess.STDOUT)
            running[v] = (p, time.time(), fh)
            log(f"launched {v} (pid {p.pid})")
        time.sleep(20)
        for v, (p, t0, fh) in list(running.items()):
            if p.poll() is None:
                continue
            fh.close()
            del running[v]
            mins = (time.time() - t0) / 60
            if p.returncode == 0:
                log(f"finished {v} in {mins:.0f} min")
                subprocess.run([sys.executable, "-W", "ignore", "summarize_v3.py"], cwd=HERE, env=env,
                               stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
                log("RESULTS.md updated")
            else:
                failed.append(v)
                log(f"FAILED {v} (exit {p.returncode}) after {mins:.0f} min — see {v}/run.log")
    log(f"all done; failed={failed}")


if __name__ == "__main__":
    main()
