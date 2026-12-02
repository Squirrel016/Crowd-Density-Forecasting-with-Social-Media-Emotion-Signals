# 第三步：LightGBM 基准 / Step 3: LightGBM baseline (H = 24 h)

Common test set: every hour of Aug–Oct 2026 at both stations (walk-forward folds). LightGBM is deterministic (one model per fold); LSTM is the mean ± std over 10 seeds. `daily-peak under` = how far the forecast's daily maximum is below the actual one (positive = underestimation); `peak-hour under` = the same at the hour of the actual peak.

## Kaihin-Makuhari

### all days

| model | days | MAE | RMSE | MAPE | R² | daily-peak under | peak-hour under |
|---|---|---|---|---|---|---|---|
| LightGBM direct | 92 | 578.1 | 1067.3 | 18.14% | 0.8694 | +1.0% | +4.5% |
| LightGBM residual | 92 | 566.6 | 1049.5 | 17.86% | 0.8737 | +0.9% | +4.1% |
| LSTM v4 (10 seeds) | 92 | 577.8 ± 19.9 | 982.5 | 21.66% | 0.8893 | +0.3% | +3.6% |
| historical median | 92 | 553.7 | 1067.6 | 16.08% | 0.8693 | +1.6% | +5.3% |
| same hour yesterday | 92 | 654.8 | 1264.3 | 22.18% | 0.8168 | -5.3% | +1.2% |
| same hour last week | 92 | 797.2 | 1439.5 | 23.81% | 0.7625 | -4.3% | +0.8% |

### peak days (hourly)

| model | days | MAE | RMSE | MAPE | R² | daily-peak under | peak-hour under |
|---|---|---|---|---|---|---|---|
| LightGBM direct | 29 | 909.6 | 1552.3 | 20.58% | 0.7947 | +16.4% | +20.3% |
| LightGBM residual | 29 | 935.6 | 1574.6 | 21.14% | 0.7888 | +15.9% | +19.4% |
| LSTM v4 (10 seeds) | 29 | 815.7 ± 44.6 | 1365.5 | 22.54% | 0.8410 | +13.6% | +16.5% |
| historical median | 29 | 967.0 | 1650.8 | 20.49% | 0.7678 | +15.7% | +20.5% |
| same hour yesterday | 29 | 870.2 | 1535.5 | 22.27% | 0.7991 | +7.0% | +13.7% |
| same hour last week | 29 | 1181.6 | 1941.9 | 27.62% | 0.6787 | +12.3% | +19.2% |

### non-peak days (hourly)

| model | days | MAE | RMSE | MAPE | R² | daily-peak under | peak-hour under |
|---|---|---|---|---|---|---|---|
| LightGBM direct | 63 | 425.6 | 744.5 | 17.01% | 0.9220 | -6.1% | -2.8% |
| LightGBM residual | 63 | 396.8 | 683.6 | 16.35% | 0.9343 | -5.9% | -3.0% |
| LSTM v4 (10 seeds) | 63 | 468.3 ± 19.9 | 741.6 | 21.26% | 0.9225 | -5.8% | -2.3% |
| historical median | 63 | 363.4 | 640.3 | 14.05% | 0.9423 | -5.0% | -1.7% |
| same hour yesterday | 63 | 555.6 | 1117.5 | 22.14% | 0.8244 | -11.0% | -4.6% |
| same hour last week | 63 | 620.3 | 1135.8 | 22.05% | 0.8185 | -11.9% | -7.6% |

### evening 17-23h, peak days

| model | days | MAE | RMSE | MAPE | R² | daily-peak under | peak-hour under |
|---|---|---|---|---|---|---|---|
| LightGBM direct | 29 | 1240.0 | 1901.0 | 26.97% | 0.5495 | +15.6% | +18.7% |
| LightGBM residual | 29 | 1297.4 | 1941.3 | 27.52% | 0.5302 | +16.7% | +19.8% |
| LSTM v4 (10 seeds) | 29 | 1125.6 ± 34.0 | 1754.0 | 26.17% | 0.6162 | +11.8% | +14.5% |
| historical median | 29 | 1378.8 | 2114.3 | 27.49% | 0.4427 | +18.5% | +21.7% |
| same hour yesterday | 29 | 1365.9 | 2095.8 | 35.64% | 0.4525 | +5.7% | +7.5% |
| same hour last week | 29 | 1620.5 | 2400.9 | 35.22% | 0.2814 | +12.8% | +17.1% |

### event days (p80)

| model | days | MAE | RMSE | MAPE | R² | daily-peak under | peak-hour under |
|---|---|---|---|---|---|---|---|
| LightGBM direct | 19 | 1063.4 | 1789.0 | 19.82% | 0.7728 | +24.8% | +28.6% |
| LightGBM residual | 19 | 1102.4 | 1809.4 | 21.15% | 0.7676 | +24.8% | +28.3% |
| LSTM v4 (10 seeds) | 19 | 947.5 ± 50.7 | 1561.7 | 22.38% | 0.8267 | +20.3% | +23.0% |
| historical median | 19 | 1185.8 | 1928.5 | 21.06% | 0.7360 | +25.4% | +29.9% |
| same hour yesterday | 19 | 829.2 | 1380.7 | 18.97% | 0.8647 | +11.7% | +14.8% |
| same hour last week | 19 | 1266.0 | 2132.0 | 26.67% | 0.6773 | +14.5% | +21.1% |

### normal days (p80)

| model | days | MAE | RMSE | MAPE | R² | daily-peak under | peak-hour under |
|---|---|---|---|---|---|---|---|
| LightGBM direct | 73 | 451.8 | 776.3 | 17.70% | 0.9147 | -5.2% | -1.8% |
| LightGBM residual | 73 | 427.2 | 732.2 | 17.01% | 0.9241 | -5.3% | -2.2% |
| LSTM v4 (10 seeds) | 73 | 481.6 ± 17.3 | 762.1 | 21.48% | 0.9177 | -4.9% | -1.4% |
| historical median | 73 | 389.1 | 684.4 | 14.79% | 0.9337 | -4.7% | -1.1% |
| same hour yesterday | 73 | 609.4 | 1232.1 | 23.02% | 0.7851 | -9.7% | -2.4% |
| same hour last week | 73 | 675.2 | 1195.1 | 23.06% | 0.7979 | -9.2% | -4.4% |

## Shin-Yokohama

### all days

| model | days | MAE | RMSE | MAPE | R² | daily-peak under | peak-hour under |
|---|---|---|---|---|---|---|---|
| LightGBM direct | 92 | 524.2 | 885.7 | 7.50% | 0.9471 | +3.4% | +6.2% |
| LightGBM residual | 92 | 504.8 | 892.2 | 7.24% | 0.9463 | +3.8% | +6.2% |
| LSTM v4 (10 seeds) | 92 | 717.2 ± 36.0 | 1225.4 | 10.93% | 0.8987 | -1.8% | +0.7% |
| historical median | 92 | 611.9 | 1024.5 | 9.17% | 0.9292 | -1.5% | +1.2% |
| same hour yesterday | 92 | 1039.0 | 1938.2 | 14.05% | 0.7467 | -3.9% | +1.9% |
| same hour last week | 92 | 886.5 | 1704.3 | 12.48% | 0.8042 | -2.9% | +2.5% |

### peak days (hourly)

| model | days | MAE | RMSE | MAPE | R² | daily-peak under | peak-hour under |
|---|---|---|---|---|---|---|---|
| LightGBM direct | 6 | 970.6 | 1426.2 | 11.91% | 0.8615 | +23.6% | +27.1% |
| LightGBM residual | 6 | 942.9 | 1399.1 | 11.69% | 0.8667 | +20.9% | +26.5% |
| LSTM v4 (10 seeds) | 6 | 886.9 ± 59.1 | 1325.6 | 12.22% | 0.8799 | +11.4% | +15.3% |
| historical median | 6 | 914.1 | 1341.8 | 11.43% | 0.8774 | +20.8% | +25.3% |
| same hour yesterday | 6 | 614.6 | 963.5 | 8.82% | 0.9368 | +6.0% | +11.3% |
| same hour last week | 6 | 1159.4 | 1828.2 | 14.81% | 0.7724 | +13.5% | +18.7% |

### non-peak days (hourly)

| model | days | MAE | RMSE | MAPE | R² | daily-peak under | peak-hour under |
|---|---|---|---|---|---|---|---|
| LightGBM direct | 86 | 493.0 | 835.0 | 7.19% | 0.9530 | +2.0% | +4.8% |
| LightGBM residual | 86 | 474.2 | 845.6 | 6.93% | 0.9518 | +2.6% | +4.8% |
| LSTM v4 (10 seeds) | 86 | 705.3 ± 35.7 | 1218.0 | 10.84% | 0.8999 | -2.7% | -0.3% |
| historical median | 86 | 590.8 | 998.6 | 9.01% | 0.9328 | -3.0% | -0.4% |
| same hour yesterday | 86 | 1068.6 | 1988.4 | 14.42% | 0.7336 | -4.6% | +1.2% |
| same hour last week | 86 | 867.4 | 1695.3 | 12.31% | 0.8064 | -4.1% | +1.4% |

### evening 17-23h, peak days

| model | days | MAE | RMSE | MAPE | R² | daily-peak under | peak-hour under |
|---|---|---|---|---|---|---|---|
| LightGBM direct | 6 | 1234.3 | 1581.7 | 16.04% | 0.6796 | +19.2% | +19.2% |
| LightGBM residual | 6 | 1250.6 | 1618.7 | 16.27% | 0.6645 | +18.8% | +18.8% |
| LSTM v4 (10 seeds) | 6 | 901.8 ± 90.9 | 1351.8 | 11.73% | 0.7647 | +6.6% | +6.6% |
| historical median | 6 | 1166.6 | 1566.1 | 14.69% | 0.6859 | +16.8% | +16.8% |
| same hour yesterday | 6 | 944.2 | 1334.6 | 13.80% | 0.7719 | +3.8% | +4.8% |
| same hour last week | 6 | 1327.0 | 1812.1 | 16.85% | 0.5795 | +11.6% | +11.8% |

### event days (p80)

| model | days | MAE | RMSE | MAPE | R² | daily-peak under | peak-hour under |
|---|---|---|---|---|---|---|---|
| LightGBM direct | 19 | 599.6 | 943.0 | 6.36% | 0.9591 | +8.0% | +11.2% |
| LightGBM residual | 19 | 641.9 | 989.2 | 6.70% | 0.9549 | +10.2% | +12.9% |
| LSTM v4 (10 seeds) | 19 | 612.7 ± 77.1 | 922.9 | 7.47% | 0.9605 | +8.2% | +10.4% |
| historical median | 19 | 674.7 | 971.3 | 8.02% | 0.9566 | +8.8% | +11.7% |
| same hour yesterday | 19 | 765.6 | 1580.5 | 8.24% | 0.8850 | +7.7% | +10.4% |
| same hour last week | 19 | 655.6 | 1173.4 | 7.35% | 0.9366 | +5.8% | +8.9% |

### normal days (p80)

| model | days | MAE | RMSE | MAPE | R² | daily-peak under | peak-hour under |
|---|---|---|---|---|---|---|---|
| LightGBM direct | 73 | 504.5 | 870.2 | 7.79% | 0.9388 | +2.2% | +4.9% |
| LightGBM residual | 73 | 469.1 | 865.2 | 7.38% | 0.9395 | +2.1% | +4.5% |
| LSTM v4 (10 seeds) | 73 | 744.3 ± 42.5 | 1291.8 | 11.83% | 0.8650 | -4.4% | -1.8% |
| historical median | 73 | 595.5 | 1037.9 | 9.47% | 0.9130 | -4.2% | -1.5% |
| same hour yesterday | 73 | 1110.2 | 2020.9 | 15.56% | 0.6702 | -6.9% | -0.4% |
| same hour last week | 73 | 946.6 | 1817.2 | 13.81% | 0.7333 | -5.2% | +0.9% |

## 按天配对检验 / Day-level paired tests (A vs B; Δ = A relative to B; p one-sided: A < B)

| station | days | A | B | MAE A | MAE B | Δ | p (t) | p (Wilcoxon, two-sided) | days A better |
|---|---|---|---|---|---|---|---|---|---|
| Kaihin-Makuhari | all (92) | LightGBM direct | LSTM v4 (10 seeds) | 578.1 | 577.8 | +0.1% | 0.506 | 0.251 | 53/92 |
| Kaihin-Makuhari | hourly peak (29) | LightGBM direct | LSTM v4 (10 seeds) | 909.6 | 815.7 | +11.5% | 0.991 | 0.039 | 11/29 |
| Kaihin-Makuhari | all (92) | LightGBM direct | historical median | 578.1 | 553.7 | +4.4% | 0.846 | 0.879 | 47/92 |
| Kaihin-Makuhari | hourly peak (29) | LightGBM direct | historical median | 909.6 | 967.0 | -5.9% | 0.074 | 0.121 | 18/29 |
| Kaihin-Makuhari | all (92) | LightGBM direct | same hour yesterday | 578.1 | 654.8 | -11.7% | 0.073 | 0.115 | 53/92 |
| Kaihin-Makuhari | hourly peak (29) | LightGBM direct | same hour yesterday | 909.6 | 870.2 | +4.5% | 0.628 | 0.455 | 11/29 |
| Kaihin-Makuhari | all (92) | LightGBM residual | LightGBM direct | 566.6 | 578.1 | -2.0% | 0.162 | 0.538 | 50/92 |
| Kaihin-Makuhari | hourly peak (29) | LightGBM residual | LightGBM direct | 935.6 | 909.6 | +2.9% | 0.868 | 0.084 | 12/29 |
| Shin-Yokohama | all (92) | LightGBM direct | LSTM v4 (10 seeds) | 524.2 | 717.2 | -26.9% | 0.000 | 0.000 | 75/92 |
| Shin-Yokohama | hourly peak (6) | LightGBM direct | LSTM v4 (10 seeds) | 970.6 | 886.9 | +9.4% | 0.806 | 0.688 | 3/6 |
| Shin-Yokohama | all (92) | LightGBM direct | historical median | 524.2 | 611.9 | -14.3% | 0.001 | 0.007 | 57/92 |
| Shin-Yokohama | hourly peak (6) | LightGBM direct | historical median | 970.6 | 914.1 | +6.2% | 0.776 | 0.562 | 2/6 |
| Shin-Yokohama | all (92) | LightGBM direct | same hour yesterday | 524.2 | 1039.0 | -49.6% | 0.000 | 0.000 | 61/92 |
| Shin-Yokohama | hourly peak (6) | LightGBM direct | same hour yesterday | 970.6 | 614.6 | +57.9% | 0.948 | 0.156 | 1/6 |
| Shin-Yokohama | all (92) | LightGBM residual | LightGBM direct | 504.8 | 524.2 | -3.7% | 0.098 | 0.062 | 54/92 |
| Shin-Yokohama | hourly peak (6) | LightGBM residual | LightGBM direct | 942.9 | 970.6 | -2.8% | 0.288 | 0.844 | 3/6 |

## 选出的参数 / Chosen settings (cross-validation inside each training period)

| fold | target | num_leaves | min_data_in_leaf | lambda_l2 | trees | CV MAE | CV MAE (high hours) |
|---|---|---|---|---|---|---|---|
| Aug | direct | 7 | 20 | 5.0 | 789 | 725.0 | 1378.9 |
| Aug | residual | 31 | 20 | 5.0 | 488 | 538.2 | 1338.2 |
| Sep | direct | 31 | 20 | 5.0 | 535 | 629.7 | 1184.1 |
| Sep | residual | 31 | 20 | 0.0 | 523 | 536.6 | 1300.1 |
| Oct | direct | 31 | 20 | 0.0 | 465 | 617.9 | 1402.5 |
| Oct | residual | 31 | 20 | 5.0 | 232 | 541.6 | 1501.6 |

## 特征重要性 / Feature importance (direct model, gain share summed over folds)

| feature | share |
|---|---|
| `ref_target` | 47.5% |
| `lag_24` | 18.9% |
| `recent_mean_168` | 4.6% |
| `anom_recent_24` | 3.8% |
| `anom_origin` | 3.8% |
| `recent_mean_24` | 3.5% |
| `hour` | 3.4% |
| `lag_168` | 3.0% |
| `recent_max_24` | 2.7% |
| `dow` | 2.7% |
| `lag_336` | 2.3% |
| `lag_48` | 2.2% |
| `day_type` | 1.0% |
| `station_id` | 0.4% |
| `is_holiday` | 0.2% |