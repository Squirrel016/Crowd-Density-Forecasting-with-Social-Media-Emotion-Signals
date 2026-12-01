"""
Benchmark CPU parallelism for the v3 runs: how many experiment processes to run
at once, and how many torch threads each should get.

Each worker trains the real model (event_day_eval.train_and_predict, mode "off",
train < Sep 1 -> test Sep) for a few epochs; nothing is written to disk.
Throughput = processes * epochs / wall time  (higher is better).

Usage: python bench_parallel.py            (runs all configs)
       python bench_parallel.py --worker T E   (internal)
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
WORK_DIR = HERE / "A_all"
CONFIGS = [(1, 8), (1, 16), (2, 4), (3, 4), (4, 2), (4, 4), (6, 2)]  # (processes, threads each)
EPOCHS = 4


def worker(threads: int, epochs: int) -> None:
    sys.path.insert(0, str(WORK_DIR))
    import numpy as np
    import pandas as pd
    import torch

    torch.set_num_threads(threads)
    import event_day_eval as ev
    from dataset import CrowdDataset

    ev.EPOCHS = epochs
    ds = CrowdDataset(emotion_mode="off")
    tdt = pd.to_datetime(ds._target_datetimes)
    tr = np.where(tdt < pd.Timestamp("2026-09-01"))[0]
    te = np.where((tdt >= pd.Timestamp("2026-09-01")) & (tdt < pd.Timestamp("2026-10-01")))[0]
    t0 = time.perf_counter()
    ev.train_and_predict(ds, tr, te, 42, torch.device("cpu"))
    print(f"threads={torch.get_num_threads()} train_samples={len(tr)} secs={time.perf_counter() - t0:.1f}")


def main() -> None:
    print(f"{'procs':>5} {'threads':>7} {'wall s':>7} {'epochs/s':>9} {'speedup':>8}")
    base = None
    for procs, threads in CONFIGS:
        env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
        t0 = time.perf_counter()
        ps = [subprocess.Popen([sys.executable, __file__, "--worker", str(threads), str(EPOCHS)],
                               env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
              for _ in range(procs)]
        outs = [p.communicate()[0].strip() for p in ps]
        wall = time.perf_counter() - t0
        thr = procs * EPOCHS / wall
        base = base or thr
        print(f"{procs:5d} {threads:7d} {wall:7.1f} {thr:9.3f} {thr / base:7.2f}x   | {outs[0]}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(int(sys.argv[2]), int(sys.argv[3]))
    else:
        main()
