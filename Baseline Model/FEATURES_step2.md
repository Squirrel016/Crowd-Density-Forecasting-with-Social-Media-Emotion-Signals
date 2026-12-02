# 第二步（修订版）：特征与防泄漏检查 / Step 2 (revised): features and leakage checks

Horizon H = 24 h; newest crowd row used = T − 24. All reference medians are point-in-time (only observations known at the time), fallback (station, day type, hour) → (station, hour) → missing, minimum 2 observations per cell. No model is trained.

## 特征 / Features

| # | feature | uses data from |
|---|---|---|
| 1 | `station_id` | — |
| 2 | `hour` | calendar of T |
| 3 | `dow` | calendar of T |
| 4 | `is_holiday` | calendar of T |
| 5 | `day_type` | calendar of T |
| 6 | `lag_24` | row T−24 |
| 7 | `lag_48` | row T−48 |
| 8 | `lag_168` | row T−168 |
| 9 | `lag_336` | row T−336 |
| 10 | `recent_mean_24` | rows O−23 … O |
| 11 | `recent_max_24` | rows O−23 … O |
| 12 | `recent_mean_168` | rows O−167 … O |
| 13 | `ref_target` | observations ≤ O in the target's cell (day type & hour of T) |
| 14 | `anom_origin` | y(O) ÷ median of observations before O in O's own cell |
| 15 | `anom_recent_24` | same ratio for each row O−23 … O, then the mean of valid ratios |

## A. 防泄漏检查 / Leakage check

- 300 random targets (Jul–Oct, both stations); all crowd values after each origin replaced by garbage; features changed: **0** — ✅

## B. 验收测试 1：只改目标值 / Acceptance test 1: change only the row's own target

| station | target T | original y(T) | changed to | features unchanged |
|---|---|---|---|---|
| 1 | 2026-07-11 18:00 | 6,250 | 62,500 | ✅ |
| 1 | 2026-08-15 21:00 | 5,647 | 56,470 | ✅ |
| 0 | 2026-09-19 08:00 | 5,216 | 52,160 | ✅ |
| 1 | 2026-09-20 12:00 | 10,819 | 108,190 | ✅ |

## C. 验收测试 2：周六 → 周日 / Acceptance test 2: Saturday → Sunday

Target T = 2026-08-23 18:00:00 (Sunday), origin O = 2026-08-22 18:00:00 (Saturday), Kaihin-Makuhari.

| feature | should use | by hand | from features.py | |
|---|---|---|---|---|
| `ref_target` | median of Sunday/holiday 18:00 observations ≤ O (9 obs: 07/05, 07/12, 07/19, 07/20, 07/26, 08/02, 08/09, 08/11, 08/16) | 4,799.0 | 4,799.0 | ✅ |
| `anom_origin` | y(Sat 08/22 18:00) = 6,695 ÷ median of Saturday 18:00 observations before O (7 obs) | 1.148 | 1.148 | ✅ |

## D. 缺失值 / Missing values per month (rows per month: 2 stations × days × 24)

| month | `lag_24` | `lag_48` | `lag_168` | `lag_336` | `recent_mean_24` | `recent_max_24` | `recent_mean_168` | `ref_target` | `anom_origin` | `anom_recent_24` |
|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 48 | 96 | 336 | 672 | 94 | 94 | 382 | 96 | 144 | 166 |
| 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Share of rows whose `ref_target` had to fall back to (station, hour): month 7: 19%, month 8: 0%, month 9: 0%, month 10: 0%

## E. 示例 / Example: Kaihin-Makuhari, 2026-08-15 21:00:00 (Summer Sonic day 2)

Actual population: **5,647**

| feature | value |
|---|---|
| `station_id` | 1.0 |
| `hour` | 21.0 |
| `dow` | 5.0 |
| `is_holiday` | 0.0 |
| `day_type` | 1.0 |
| `lag_24` | 6753.0 |
| `lag_48` | 3341.0 |
| `lag_168` | 3075.0 |
| `lag_336` | 10517.0 |
| `recent_mean_24` | 4101.583 |
| `recent_max_24` | 8477.0 |
| `recent_mean_168` | 3432.333 |
| `ref_target` | 2557.5 |
| `anom_origin` | 3.456 |
| `anom_recent_24` | 1.418 |

## 结论 / Verdict

**全部检查通过 / all checks passed.**