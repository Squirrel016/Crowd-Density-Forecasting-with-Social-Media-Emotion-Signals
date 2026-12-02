# 第四步：损失函数比较 / Step 4: loss functions (LightGBM, H = 24 h)

Same features, folds, test hours and cross-validation as step 3. MAE / RMSE in people; `peak under` = daily-peak underestimation (positive = too low). Bold = best LightGBM variant per column.

## Kaihin-Makuhari

| model | all days: MAE / RMSE / peak under | peak days (hourly): MAE / RMSE / peak under | evening 17-23h, peak days: MAE / RMSE / peak under | non-peak days (hourly): MAE / RMSE / peak under |
|---|---|---|---|---|
| L1 direct | 578 / 1067 / +1.0% | **910** / 1552 / +16.4% | 1240 / 1901 / +15.6% | 426 / 744 / -6.1% |
| L1 residual | **567** / 1050 / +0.9% | 936 / 1575 / +15.9% | 1297 / 1941 / +16.7% | **397** / 684 / -5.9% |
| L2 direct | 657 / 1132 / +0.4% | 974 / 1603 / +17.1% | 1238 / 1861 / +15.3% | 511 / 829 / -7.3% |
| L2 residual | 628 / 1104 / +0.2% | 985 / 1592 / +16.0% | 1310 / 1899 / +15.3% | 463 / 784 / -7.1% |
| Huber direct | 597 / 1035 / +1.6% | 923 / 1502 / +16.0% | **1221** / 1778 / +15.5% | 446 / 725 / -5.0% |
| Huber residual | 576 / 1022 / +1.1% | 926 / 1519 / +15.3% | 1249 / 1832 / +15.7% | 416 / 681 / -5.4% |
| rule-selected | **567** / 1050 / +0.9% | 936 / 1575 / +15.9% | 1297 / 1941 / +16.7% | **397** / 684 / -5.9% |
| LSTM v4 (10 seeds) | 578 / 983 / +0.3% | 816 / 1365 / +13.6% | 1126 / 1754 / +11.8% | 468 / 742 / -5.8% |
| historical median | 554 / 1068 / +1.6% | 967 / 1651 / +15.7% | 1379 / 2114 / +18.5% | 363 / 640 / -5.0% |
| same hour yesterday | 655 / 1264 / -5.3% | 870 / 1535 / +7.0% | 1366 / 2096 / +5.7% | 556 / 1117 / -11.0% |

## Shin-Yokohama

| model | all days: MAE / RMSE / peak under | peak days (hourly): MAE / RMSE / peak under | evening 17-23h, peak days: MAE / RMSE / peak under | non-peak days (hourly): MAE / RMSE / peak under |
|---|---|---|---|---|
| L1 direct | 524 / 886 / +3.4% | 971 / 1426 / +23.6% | 1234 / 1582 / +19.2% | 493 / 835 / +2.0% |
| L1 residual | **505** / 892 / +3.8% | 943 / 1399 / +20.9% | 1251 / 1619 / +18.8% | **474** / 846 / +2.6% |
| L2 direct | 544 / 933 / +3.1% | **927** / 1376 / +22.1% | **1101** / 1460 / +18.2% | 517 / 894 / +1.7% |
| L2 residual | 529 / 916 / +3.7% | 959 / 1442 / +22.3% | 1177 / 1565 / +19.1% | 499 / 867 / +2.4% |
| Huber direct | 548 / 951 / +2.2% | 960 / 1426 / +22.7% | 1167 / 1510 / +18.7% | 519 / 909 / +0.7% |
| Huber residual | 525 / 926 / +3.9% | 1018 / 1497 / +23.2% | 1319 / 1650 / +20.8% | 491 / 872 / +2.6% |
| rule-selected | **505** / 892 / +3.8% | 943 / 1399 / +20.9% | 1251 / 1619 / +18.8% | **474** / 846 / +2.6% |
| LSTM v4 (10 seeds) | 717 / 1225 / -1.8% | 887 / 1326 / +11.4% | 902 / 1352 / +6.6% | 705 / 1218 / -2.7% |
| historical median | 612 / 1024 / -1.5% | 914 / 1342 / +20.8% | 1167 / 1566 / +16.8% | 591 / 999 / -3.0% |
| same hour yesterday | 1039 / 1938 / -3.9% | 615 / 963 / +6.0% | 944 / 1335 / +3.8% | 1069 / 1988 / -4.6% |

## 事先定好的选择规则选了谁 / What the pre-declared rule picked (training-period CV only)

| fold | picked | cv L1 direct | cv L1 residual | cv L2 direct | cv L2 residual | cv Huber direct | cv Huber residual |
|---|---|---|---|---|---|---|---|
| Aug | L1 residual | 725.0 | 538.2 | 736.4 | 567.9 | 709.5 | 555.5 |
| Sep | L1 residual | 629.7 | 536.6 | 645.4 | 568.1 | 641.3 | 562.3 |
| Oct | L1 residual | 617.9 | 541.6 | 627.8 | 557.2 | 621.0 | 547.2 |

## 按天配对检验 / Day-level paired tests (A vs B, p one-sided A < B)

| station | days | A | B | MAE A | MAE B | Δ | p (t) | p (Wilcoxon) | days A better |
|---|---|---|---|---|---|---|---|---|---|
| Kaihin-Makuhari | all (92) | rule-selected | LSTM v4 (10 seeds) | 566.6 | 577.8 | -1.9% | 0.306 | 0.084 | 59/92 |
| Kaihin-Makuhari | hourly peak (29) | rule-selected | LSTM v4 (10 seeds) | 935.6 | 815.7 | +14.7% | 0.995 | 0.033 | 9/29 |
| Kaihin-Makuhari | all (92) | rule-selected | historical median | 566.6 | 553.7 | +2.3% | 0.746 | 0.833 | 47/92 |
| Kaihin-Makuhari | hourly peak (29) | rule-selected | historical median | 935.6 | 967.0 | -3.2% | 0.214 | 0.417 | 18/29 |
| Kaihin-Makuhari | all (92) | L2 direct | L1 direct | 656.7 | 578.1 | +13.6% | 1.000 | 0.000 | 26/92 |
| Kaihin-Makuhari | hourly peak (29) | L2 direct | L1 direct | 974.3 | 909.6 | +7.1% | 0.971 | 0.009 | 8/29 |
| Kaihin-Makuhari | all (92) | Huber direct | L1 direct | 596.6 | 578.1 | +3.2% | 0.915 | 0.017 | 34/92 |
| Kaihin-Makuhari | hourly peak (29) | Huber direct | L1 direct | 923.0 | 909.6 | +1.5% | 0.710 | 0.369 | 12/29 |
| Shin-Yokohama | all (92) | rule-selected | LSTM v4 (10 seeds) | 504.8 | 717.2 | -29.6% | 0.000 | 0.000 | 75/92 |
| Shin-Yokohama | hourly peak (6) | rule-selected | LSTM v4 (10 seeds) | 942.9 | 886.9 | +6.3% | 0.691 | 1.000 | 4/6 |
| Shin-Yokohama | all (92) | rule-selected | historical median | 504.8 | 611.9 | -17.5% | 0.000 | 0.000 | 60/92 |
| Shin-Yokohama | hourly peak (6) | rule-selected | historical median | 942.9 | 914.1 | +3.2% | 0.616 | 0.844 | 3/6 |
| Shin-Yokohama | all (92) | L2 direct | L1 direct | 544.1 | 524.2 | +3.8% | 0.955 | 0.090 | 39/92 |
| Shin-Yokohama | hourly peak (6) | L2 direct | L1 direct | 926.9 | 970.6 | -4.5% | 0.092 | 0.219 | 5/6 |
| Shin-Yokohama | all (92) | Huber direct | L1 direct | 548.1 | 524.2 | +4.6% | 0.964 | 0.214 | 40/92 |
| Shin-Yokohama | hourly peak (6) | Huber direct | L1 direct | 960.2 | 970.6 | -1.1% | 0.371 | 0.844 | 3/6 |