"""
Step 1 calibration: check that the shared framework (common.py, evaluate.py, naive.py)
reproduces numbers we already trust, before any new model is trained.

Checks
  1. crowd data from common.load_crowd() == "Event Model v4/A_all/processed_data.csv"
  2. common test set size == 2 stations x 92 days x 24 h
  3. p80 day labels == the is_event column of the v4 predictions
  4. v4 LSTM (off) re-scored == "Event Model v4/RESULTS.md"
  5. naive methods re-scored == the numbers computed ad hoc on 2026-12-02
  6. new hourly peak-day labels on the corrected data (counts only, no reference)
  7. demo of the day-level paired test (v4 off vs v4 emotion8)

Writes CALIBRATION_step1.md next to this file. Reads only; trains nothing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import naive
from common import ROOT, STATIONS, load_crowd, test_targets
from evaluate import compare_days, labeled_test_set, score

HERE = Path(__file__).parent
V4 = ROOT / "Event Model v4" / "A_all"

# Event Model v4/RESULTS.md, off rows (MAE, RMSE, MAPE %, R2)
REF_LSTM = {
    ("Shin-Yokohama", "event days (p80)"): (612.7, 922.9, 7.47, 0.9605),
    ("Shin-Yokohama", "normal days (p80)"): (744.3, 1291.8, 11.83, 0.8650),
    ("Kaihin-Makuhari", "event days (p80)"): (947.5, 1561.7, 22.38, 0.8267),
    ("Kaihin-Makuhari", "normal days (p80)"): (481.6, 762.1, 21.48, 0.9177),
}
# ad-hoc naive MAEs from 2026-12-02 (24 h section), rounded to whole people
REF_NAIVE = {
    "historical median": {("Kaihin-Makuhari", "all days"): 554, ("Kaihin-Makuhari", "event days (p80)"): 1186,
                          ("Kaihin-Makuhari", "normal days (p80)"): 389, ("Shin-Yokohama", "all days"): 612,
                          ("Shin-Yokohama", "event days (p80)"): 675, ("Shin-Yokohama", "normal days (p80)"): 596},
    "same hour yesterday (t-24)": {("Kaihin-Makuhari", "all days"): 655, ("Kaihin-Makuhari", "event days (p80)"): 829,
                                   ("Kaihin-Makuhari", "normal days (p80)"): 609, ("Shin-Yokohama", "all days"): 1039,
                                   ("Shin-Yokohama", "event days (p80)"): 766, ("Shin-Yokohama", "normal days (p80)"): 1110},
    "same hour last week (t-168)": {("Kaihin-Makuhari", "all days"): 797, ("Kaihin-Makuhari", "event days (p80)"): 1266,
                                    ("Kaihin-Makuhari", "normal days (p80)"): 675, ("Shin-Yokohama", "all days"): 886,
                                    ("Shin-Yokohama", "event days (p80)"): 656, ("Shin-Yokohama", "normal days (p80)"): 947},
}


def ok(flag: bool) -> str:
    return "✅ 一致 / match" if flag else "❌ 不一致 / MISMATCH"


def main() -> None:
    out = ["# 第一步校准报告 / Step 1 calibration report", "",
           "Shared framework: `common.py`, `evaluate.py`, `naive.py`. This script only reads data; "
           "it trains nothing.", ""]
    all_ok = True

    # 1. data
    crowd = load_crowd()
    v4 = pd.read_csv(V4 / "processed_data.csv", parse_dates=["datetime"]).rename(columns={"station_name": "station_id"})
    j = crowd.merge(v4[["station_id", "datetime", "population"]], on=["station_id", "datetime"], suffixes=("", "_v4"))
    c1 = len(j) == len(crowd) == len(v4) and np.allclose(j["population"], j["population_v4"])
    all_ok &= c1
    out += ["## 1. 数据 / Data", "",
            f"- rows: framework {len(crowd)}, v4 {len(v4)}, matched {len(j)} — {ok(c1)}",
            f"- period {crowd.datetime.min()} .. {crowd.datetime.max()}; holidays in period: "
            f"{int(crowd.drop_duplicates('date').is_holiday.sum())} days", ""]

    # 2. test set
    test = labeled_test_set()
    c2 = len(test) == 2 * 92 * 24
    all_ok &= c2
    out += ["## 2. 共用测试集 / Common test set", "",
            f"- {len(test)} rows (expected 2 × 92 × 24 = 4416) — {ok(c2)}",
            f"- per fold: {test.groupby('fold', sort=False).size().to_dict()}", ""]

    # 3. p80 labels vs v4
    pv4 = pd.read_csv(V4 / "Data" / "event_day_predictions_sig.csv", parse_dates=["datetime"])
    off = pv4[pv4["mode"] == "off"]
    lab = off.drop_duplicates(["station_id", "datetime"])[["station_id", "datetime", "is_event"]]
    jj = test.merge(lab, on=["station_id", "datetime"])
    c3 = len(jj) == len(test) and (jj["is_event_p80"] == jj["is_event"]).all()
    all_ok &= c3
    n_ev = test.drop_duplicates(["station_id", "date"]).groupby("station_id")["is_event_p80"].sum()
    out += ["## 3. p80 活动日标签 / p80 event-day labels", "",
            f"- identical to v4 `is_event` on all {len(jj)} rows — {ok(c3)}",
            f"- event days: " + ", ".join(f"{STATIONS[s]} {int(n)}" for s, n in n_ev.items()), ""]

    # 4. LSTM off re-scored
    tab = score(off[["station_id", "datetime", "seed", "pred"]])
    out += ["## 4. v4 LSTM（off）重新打分 / v4 LSTM (off) re-scored", "",
            "| station | subset | MAE (new / ref) | RMSE (new / ref) | MAPE (new / ref) | R² (new / ref) | |",
            "|---|---|---|---|---|---|---|"]
    for (st, sub), ref in REF_LSTM.items():
        r = tab[(tab.station == st) & (tab.subset == sub)].iloc[0]
        new = (round(r.MAE, 1), round(r.RMSE, 1), round(r.MAPE, 2), round(r.R2, 4))
        c = all(abs(a - b) < 1e-6 for a, b in zip(new, ref))
        all_ok &= c
        out.append(f"| {st} | {sub} | {new[0]} / {ref[0]} | {new[1]} / {ref[1]} | {new[2]}% / {ref[2]}% | "
                   f"{new[3]} / {ref[3]} | {'✅' if c else '❌'} |")
    alld = tab[tab.subset == "all days"].set_index("station")
    out += ["", f"- all days (no RESULTS.md reference; earlier ad-hoc check gave 717 / 578): "
                f"Shin-Yokohama {alld.loc['Shin-Yokohama', 'MAE']:.1f}, Kaihin-Makuhari {alld.loc['Kaihin-Makuhari', 'MAE']:.1f}", ""]

    # 5. naive
    preds = {"historical median": naive.historical_median(crowd),
             "same hour yesterday (t-24)": naive.lag(24, crowd),
             "same hour last week (t-168)": naive.lag(168, crowd)}
    out += ["## 5. 简单方法重新打分 / Naive methods re-scored (MAE)", "",
            "| method | station | subset | new | ref (rounded) | |", "|---|---|---|---|---|---|"]
    naive_tabs = {}
    for name, p in preds.items():
        t = score(p)
        naive_tabs[name] = t
        for (st, sub), ref in REF_NAIVE[name].items():
            v = t[(t.station == st) & (t.subset == sub)].iloc[0].MAE
            c = round(v) == ref
            all_ok &= c
            out.append(f"| {name} | {st} | {sub} | {v:.1f} | {ref} | {'✅' if c else '❌'} |")
    out.append("")

    # 6. hourly peak labels
    days = test.drop_duplicates(["station_id", "date"])
    out += ["## 6. 分时段高峰日（修正后数据）/ Hourly peak days (corrected data)", "",
            f"Rule: ≥ 2 hours in 7–23 h with population ≥ 1.3 × the training-period median of the same "
            f"station × day type × hour. No reference value (the earlier list used the shifted data).", ""]
    for sid, g in days.groupby("station_id"):
        pk = g[g["is_peak_hourly"]]
        both = int((g["is_peak_hourly"] & g["is_event_p80"]).sum())
        out.append(f"- **{STATIONS[sid]}**: {len(pk)} peak days of 92 (also p80 event days: {both}); "
                   f"per fold {pk.groupby('fold', sort=False).size().to_dict()}")
        out.append("  - " + ", ".join(pd.Timestamp(d).strftime("%m/%d") for d in pk["date"]))
    out.append("")

    # 7. day-level paired test demo
    emo = pv4[pv4["mode"] == "emotion8"][["station_id", "datetime", "seed", "pred"]]
    offp = off[["station_id", "datetime", "seed", "pred"]]
    out += ["## 7. 按天配对检验示例 / Day-level paired test (demo: v4 emotion8 vs v4 off)", "",
            "| station | days | MAE emotion8 | MAE off | Δ | p (t, one-sided: emotion8 < off) | p (Wilcoxon) | days emotion8 better |",
            "|---|---|---|---|---|---|---|---|"]
    for sid in [1, 0]:
        for filt, label in [(None, "all"), ("is_event_p80", "p80 event"), ("is_peak_hourly", "hourly peak")]:
            r = compare_days(emo, offp, sid, filt)
            out.append(f"| {STATIONS[sid]} | {label} ({r['n_days']}) | {r['mae_a']:.1f} | {r['mae_b']:.1f} | "
                       f"{r['delta_pct']:+.1f}% | {r['p_t_one_sided']:.3f} | {r['p_wilcoxon_two_sided']:.3f} | "
                       f"{r['days_a_better']}/{r['n_days']} |")
    out += ["", "## 结论 / Verdict", "",
            "**全部校准项一致 / all calibration checks match.**" if all_ok else "**有不一致项，需要检查 / some checks FAILED.**"]

    (HERE / "CALIBRATION_step1.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
