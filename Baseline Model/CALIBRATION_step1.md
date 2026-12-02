# 第一步校准报告 / Step 1 calibration report

Shared framework: `common.py`, `evaluate.py`, `naive.py`. This script only reads data; it trains nothing.

## 1. 数据 / Data

- rows: framework 5904, v4 5904, matched 5904 — ✅ 一致 / match
- period 2026-07-01 00:00:00 .. 2026-10-31 23:00:00; holidays in period: 6 days

## 2. 共用测试集 / Common test set

- 4416 rows (expected 2 × 92 × 24 = 4416) — ✅ 一致 / match
- per fold: {'Aug': 1488, 'Sep': 1440, 'Oct': 1488}

## 3. p80 活动日标签 / p80 event-day labels

- identical to v4 `is_event` on all 4416 rows — ✅ 一致 / match
- event days: Shin-Yokohama 19, Kaihin-Makuhari 19

## 4. v4 LSTM（off）重新打分 / v4 LSTM (off) re-scored

| station | subset | MAE (new / ref) | RMSE (new / ref) | MAPE (new / ref) | R² (new / ref) | |
|---|---|---|---|---|---|---|
| Shin-Yokohama | event days (p80) | 612.7 / 612.7 | 922.9 / 922.9 | 7.47% / 7.47% | 0.9605 / 0.9605 | ✅ |
| Shin-Yokohama | normal days (p80) | 744.3 / 744.3 | 1291.8 / 1291.8 | 11.83% / 11.83% | 0.865 / 0.865 | ✅ |
| Kaihin-Makuhari | event days (p80) | 947.5 / 947.5 | 1561.7 / 1561.7 | 22.38% / 22.38% | 0.8267 / 0.8267 | ✅ |
| Kaihin-Makuhari | normal days (p80) | 481.6 / 481.6 | 762.1 / 762.1 | 21.48% / 21.48% | 0.9177 / 0.9177 | ✅ |

- all days (no RESULTS.md reference; earlier ad-hoc check gave 717 / 578): Shin-Yokohama 717.2, Kaihin-Makuhari 577.8

## 5. 简单方法重新打分 / Naive methods re-scored (MAE)

| method | station | subset | new | ref (rounded) | |
|---|---|---|---|---|---|
| historical median | Kaihin-Makuhari | all days | 553.7 | 554 | ✅ |
| historical median | Kaihin-Makuhari | event days (p80) | 1185.8 | 1186 | ✅ |
| historical median | Kaihin-Makuhari | normal days (p80) | 389.1 | 389 | ✅ |
| historical median | Shin-Yokohama | all days | 611.9 | 612 | ✅ |
| historical median | Shin-Yokohama | event days (p80) | 674.7 | 675 | ✅ |
| historical median | Shin-Yokohama | normal days (p80) | 595.5 | 596 | ✅ |
| same hour yesterday (t-24) | Kaihin-Makuhari | all days | 654.8 | 655 | ✅ |
| same hour yesterday (t-24) | Kaihin-Makuhari | event days (p80) | 829.2 | 829 | ✅ |
| same hour yesterday (t-24) | Kaihin-Makuhari | normal days (p80) | 609.4 | 609 | ✅ |
| same hour yesterday (t-24) | Shin-Yokohama | all days | 1039.0 | 1039 | ✅ |
| same hour yesterday (t-24) | Shin-Yokohama | event days (p80) | 765.6 | 766 | ✅ |
| same hour yesterday (t-24) | Shin-Yokohama | normal days (p80) | 1110.2 | 1110 | ✅ |
| same hour last week (t-168) | Kaihin-Makuhari | all days | 797.2 | 797 | ✅ |
| same hour last week (t-168) | Kaihin-Makuhari | event days (p80) | 1266.0 | 1266 | ✅ |
| same hour last week (t-168) | Kaihin-Makuhari | normal days (p80) | 675.2 | 675 | ✅ |
| same hour last week (t-168) | Shin-Yokohama | all days | 886.5 | 886 | ✅ |
| same hour last week (t-168) | Shin-Yokohama | event days (p80) | 655.6 | 656 | ✅ |
| same hour last week (t-168) | Shin-Yokohama | normal days (p80) | 946.6 | 947 | ✅ |

## 6. 分时段高峰日（修正后数据）/ Hourly peak days (corrected data)

Rule: ≥ 2 hours in 7–23 h with population ≥ 1.3 × the training-period median of the same station × day type × hour. No reference value (the earlier list used the shifted data).

- **Shin-Yokohama**: 6 peak days of 92 (also p80 event days: 2); per fold {'Aug': 1, 'Sep': 1, 'Oct': 4}
  - 08/07, 09/13, 10/01, 10/11, 10/12, 10/25
- **Kaihin-Makuhari**: 29 peak days of 92 (also p80 event days: 16); per fold {'Aug': 16, 'Sep': 10, 'Oct': 3}
  - 08/01, 08/02, 08/04, 08/05, 08/06, 08/07, 08/13, 08/14, 08/15, 08/16, 08/21, 08/22, 08/23, 08/25, 08/28, 08/29, 09/05, 09/06, 09/10, 09/17, 09/18, 09/19, 09/20, 09/22, 09/26, 09/28, 10/01, 10/02, 10/31

## 7. 按天配对检验示例 / Day-level paired test (demo: v4 emotion8 vs v4 off)

| station | days | MAE emotion8 | MAE off | Δ | p (t, one-sided: emotion8 < off) | p (Wilcoxon) | days emotion8 better |
|---|---|---|---|---|---|---|---|
| Kaihin-Makuhari | all (92) | 583.0 | 577.8 | +0.9% | 0.719 | 0.311 | 42/92 |
| Kaihin-Makuhari | p80 event (19) | 1029.6 | 947.5 | +8.7% | 1.000 | 0.000 | 0/19 |
| Kaihin-Makuhari | hourly peak (29) | 874.2 | 815.7 | +7.2% | 1.000 | 0.000 | 5/29 |
| Shin-Yokohama | all (92) | 732.3 | 717.2 | +2.1% | 0.804 | 0.346 | 44/92 |
| Shin-Yokohama | p80 event (19) | 671.0 | 612.7 | +9.5% | 0.980 | 0.073 | 8/19 |
| Shin-Yokohama | hourly peak (6) | 945.2 | 886.9 | +6.6% | 0.817 | 0.562 | 2/6 |

## 结论 / Verdict

**全部校准项一致 / all calibration checks match.**