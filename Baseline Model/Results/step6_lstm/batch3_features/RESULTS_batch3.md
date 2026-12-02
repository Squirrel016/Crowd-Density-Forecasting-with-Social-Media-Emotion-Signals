# Step 6, batch 3: information and objective (L4-L6); final comparison of all models

## Guards

- lag_24 == last window row, max |diff|: 0.0
- L3 vs batch 2, max |diff|: 1.8189894035458565e-12
- head features finite: True
- training head features unchanged by future overwrite, max |diff|: 0.0

Missing share of features in the training rows (filled + flagged):

| feature | Aug | Sep | Oct |
|---|---|---|---|
| lag_24 | 0.0% | 0.0% | 0.0% |
| lag_48 | 0.1% | 0.1% | 0.0% |
| lag_168 | 18.0% | 8.5% | 5.7% |
| lag_336 | 42.9% | 20.4% | 13.5% |
| recent_mean_24 | 0.0% | 0.0% | 0.0% |
| recent_max_24 | 0.0% | 0.0% | 0.0% |
| recent_mean_168 | 21.4% | 10.2% | 6.7% |
| ref_target | 0.1% | 0.1% | 0.0% |
| anom_origin | 3.7% | 1.8% | 1.2% |
| anom_recent_24 | 5.3% | 2.5% | 1.7% |

## Epochs (median over 10 seeds of the best epoch)

| version | Aug | Sep | Oct |
|---|---|---|---|
| L0 | 50 | 50 | 50 |
| L1 | 36 | 30 | 22 |
| L2 | 26 | 36 | 20 |
| L3 | 20 | 30 | 16 |
| L4 | 28 | 18 | 5 |
| L5 | 25 | 20 | 5 |
| L6 | 30 | 12 | 4 |

## Validation MAE in people (the only basis for the choice)

| model | Aug | Sep | Oct | mean | MK mean | SY mean |
|---|---|---|---|---|---|---|
| L0 | 602.2 | 443.3 | 861.8 | 635.8 | 633.9 | 637.6 |
| L1 | 620.9 | 462.5 | 862.3 | 648.6 | 666.2 | 630.9 |
| L2 | 605.2 | 469.0 | 870.3 | 648.1 | 651.7 | 644.6 |
| L3 | 543.2 | 425.2 | 869.5 | 612.6 | 630.4 | 594.8 |
| L4 | 530.4 | 445.9 | 772.6 | 583.0 | 674.7 | 491.2 |
| L5 | 461.0 | 397.2 | 759.1 | 539.1 | 613.5 | 464.6 |
| L6 | 426.3 | 393.3 | 692.1 | 503.9 | 569.5 | 438.3 |
| LightGBM direct | 496.7 | 399.5 | 707.0 | 534.4 | 605.7 | 463.1 |
| LightGBM residual | 430.6 | 353.8 | 646.8 | 477.1 | 560.9 | 393.2 |

## Choice by the pre-declared rule (validation only)

| fold | LSTM pick | LightGBM pick | lower validation MAE |
|---|---|---|---|
| Aug | L6 (426.3) | LightGBM residual (430.6) | L6 |
| Sep | L5 (397.2) | LightGBM residual (353.8) | LightGBM residual |
| Oct | L6 (692.1) | LightGBM residual (646.8) | LightGBM residual |

## Test: Kaihin-Makuhari, all days (92 days)

| Mode | MAE (Δ vs L0) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| L0 | 593.4 ± 19 | 1010.8 | 22.86% | 0.8828 | -0.2% |
| L1 | 604.9 ± 17 (+1.9%) | 1015.0 (+0.4%) | 23.51% | 0.8819 | +0.5% |
| L2 | 595.7 ± 24 (+0.4%) | 1009.9 (-0.1%) | 22.12% | 0.8830 | -0.0% |
| L3 | 583.0 ± 22 (-1.8%) | 1009.1 (-0.2%) | 20.68% | 0.8832 | +0.0% |
| L4 | 636.9 ± 14 (+7.3%) | 1090.5 (+7.9%) | 23.24% | 0.8636 | +1.7% |
| L5 | 594.5 ± 22 (+0.2%) | 1104.1 (+9.2%) | 19.40% | 0.8601 | +3.0% |
| L6 | 581.8 ± 18 (-2.0%) | 1092.4 (+8.1%) | 18.69% | 0.8631 | +1.1% |
| LightGBM direct | 554.0 (-6.6%) | 1041.8 (+3.1%) | 17.51% | 0.8756 | +3.7% |
| LightGBM residual | 541.3 (-8.8%) | 1034.2 (+2.3%) | 16.68% | 0.8774 | +2.3% |
| historical median | 554.2 (-6.6%) | 1067.8 (+5.6%) | 16.17% | 0.8693 | +1.5% |
| LSTM rule-selected | 602.2 ± 21 (+1.5%) | 1137.1 (+12.5%) | 19.48% | 0.8516 | +2.0% |
| LightGBM rule-selected | 541.3 (-8.8%) | 1034.2 (+2.3%) | 16.68% | 0.8774 | +2.3% |

## Test: Kaihin-Makuhari, peak days (hourly) (29 days)

| Mode | MAE (Δ vs L0) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| L0 | 844.9 ± 21 | 1409.8 | 23.08% | 0.8306 | +13.7% |
| L1 | 840.9 ± 38 (-0.5%) | 1397.0 (-0.9%) | 23.56% | 0.8335 | +14.4% |
| L2 | 820.3 ± 23 (-2.9%) | 1384.3 (-1.8%) | 22.15% | 0.8366 | +13.4% |
| L3 | 821.1 ± 26 (-2.8%) | 1408.9 (-0.1%) | 20.64% | 0.8307 | +13.9% |
| L4 | 928.3 ± 56 (+9.9%) | 1571.9 (+11.5%) | 23.86% | 0.7889 | +16.1% |
| L5 | 971.3 ± 41 (+15.0%) | 1687.3 (+19.7%) | 22.52% | 0.7570 | +18.0% |
| L6 | 963.3 ± 45 (+14.0%) | 1671.5 (+18.6%) | 22.68% | 0.7615 | +16.5% |
| LightGBM direct | 935.9 (+10.8%) | 1608.1 (+14.1%) | 20.55% | 0.7797 | +19.8% |
| LightGBM residual | 935.6 (+10.7%) | 1602.8 (+13.7%) | 20.51% | 0.7811 | +16.9% |
| historical median | 970.7 (+14.9%) | 1651.6 (+17.2%) | 20.65% | 0.7676 | +15.7% |
| LSTM rule-selected | 997.4 ± 41 (+18.1%) | 1745.2 (+23.8%) | 23.48% | 0.7401 | +17.8% |
| LightGBM rule-selected | 935.6 (+10.7%) | 1602.8 (+13.7%) | 20.51% | 0.7811 | +16.9% |

## Test: Kaihin-Makuhari, non-peak days (hourly) (63 days)

| Mode | MAE (Δ vs L0) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| L0 | 477.7 ± 30 | 758.9 | 22.76% | 0.9188 | -6.6% |
| L1 | 496.3 ± 21 (+3.9%) | 777.5 (+2.5%) | 23.49% | 0.9149 | -5.8% |
| L2 | 492.4 ± 36 (+3.1%) | 777.7 (+2.5%) | 22.11% | 0.9145 | -6.2% |
| L3 | 473.4 ± 28 (-0.9%) | 756.0 (-0.4%) | 20.69% | 0.9193 | -6.4% |
| L4 | 502.8 ± 35 (+5.3%) | 771.4 (+1.7%) | 22.96% | 0.9160 | -4.9% |
| L5 | 421.1 ± 22 (-11.9%) | 684.6 (-9.8%) | 17.96% | 0.9339 | -3.8% |
| L6 | 406.1 ± 11 (-15.0%) | 674.9 (-11.1%) | 16.86% | 0.9359 | -5.9% |
| LightGBM direct | 378.2 (-20.8%) | 628.0 (-17.2%) | 16.12% | 0.9445 | -3.6% |
| LightGBM residual | 359.7 (-24.7%) | 616.1 (-18.8%) | 14.92% | 0.9466 | -4.4% |
| historical median | 362.4 (-24.1%) | 639.9 (-15.7%) | 14.10% | 0.9424 | -5.0% |
| LSTM rule-selected | 420.2 ± 16 (-12.0%) | 696.6 (-8.2%) | 17.64% | 0.9316 | -5.3% |
| LightGBM rule-selected | 359.7 (-24.7%) | 616.1 (-18.8%) | 14.92% | 0.9466 | -4.4% |

## Test: Shin-Yokohama, all days (92 days)

| Mode | MAE (Δ vs L0) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| L0 | 692.4 ± 26 | 1215.6 | 10.55% | 0.9003 | -2.3% |
| L1 | 700.4 ± 46 (+1.2%) | 1194.8 (-1.7%) | 10.78% | 0.9035 | -1.7% |
| L2 | 727.9 ± 28 (+5.1%) | 1252.1 (+3.0%) | 11.02% | 0.8943 | -2.7% |
| L3 | 720.3 ± 46 (+4.0%) | 1259.4 (+3.6%) | 10.78% | 0.8929 | -3.7% |
| L4 | 594.4 ± 33 (-14.2%) | 1000.0 (-17.7%) | 9.04% | 0.9324 | +2.0% |
| L5 | 537.3 ± 26 (-22.4%) | 939.3 (-22.7%) | 8.01% | 0.9404 | +2.4% |
| L6 | 534.5 ± 21 (-22.8%) | 930.0 (-23.5%) | 7.95% | 0.9416 | +2.6% |
| LightGBM direct | 543.5 (-21.5%) | 916.6 (-24.6%) | 7.67% | 0.9434 | +4.4% |
| LightGBM residual | 533.5 (-23.0%) | 937.1 (-22.9%) | 7.69% | 0.9408 | +3.1% |
| historical median | 617.8 (-10.8%) | 1031.4 (-15.2%) | 9.23% | 0.9283 | -1.6% |
| LSTM rule-selected | 555.6 ± 16 (-19.8%) | 964.1 (-20.7%) | 8.25% | 0.9373 | +2.8% |
| LightGBM rule-selected | 533.5 (-23.0%) | 937.1 (-22.9%) | 7.69% | 0.9408 | +3.1% |

## Test: Shin-Yokohama, peak days (hourly) (6 days)

| Mode | MAE (Δ vs L0) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| L0 | 866.6 ± 58 | 1315.2 | 11.89% | 0.8819 | +11.4% |
| L1 | 884.8 ± 55 (+2.1%) | 1333.6 (+1.4%) | 12.30% | 0.8785 | +12.4% |
| L2 | 872.6 ± 57 (+0.7%) | 1332.6 (+1.3%) | 11.95% | 0.8788 | +12.3% |
| L3 | 885.5 ± 49 (+2.2%) | 1357.3 (+3.2%) | 11.94% | 0.8742 | +12.3% |
| L4 | 809.9 ± 57 (-6.5%) | 1212.5 (-7.8%) | 10.64% | 0.8996 | +19.4% |
| L5 | 777.7 ± 66 (-10.3%) | 1187.0 (-9.8%) | 9.78% | 0.9036 | +19.5% |
| L6 | 870.0 ± 49 (+0.4%) | 1311.1 (-0.3%) | 11.02% | 0.8826 | +21.6% |
| LightGBM direct | 954.3 (+10.1%) | 1451.5 (+10.4%) | 11.43% | 0.8565 | +24.7% |
| LightGBM residual | 937.3 (+8.2%) | 1400.7 (+6.5%) | 11.39% | 0.8664 | +22.7% |
| historical median | 915.6 (+5.7%) | 1343.1 (+2.1%) | 11.45% | 0.8771 | +20.8% |
| LSTM rule-selected | 864.4 ± 47 (-0.3%) | 1307.2 (-0.6%) | 10.91% | 0.8834 | +21.7% |
| LightGBM rule-selected | 937.3 (+8.2%) | 1400.7 (+6.5%) | 11.39% | 0.8664 | +22.7% |

## Test: Shin-Yokohama, non-peak days (hourly) (86 days)

| Mode | MAE (Δ vs L0) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| L0 | 680.3 ± 27 | 1208.2 | 10.46% | 0.9016 | -3.3% |
| L1 | 687.5 ± 51 (+1.1%) | 1184.1 (-2.0%) | 10.67% | 0.9052 | -2.7% |
| L2 | 717.8 ± 29 (+5.5%) | 1246.3 (+3.1%) | 10.96% | 0.8953 | -3.8% |
| L3 | 708.8 ± 49 (+4.2%) | 1252.1 (+3.6%) | 10.70% | 0.8942 | -4.8% |
| L4 | 579.4 ± 34 (-14.8%) | 983.3 (-18.6%) | 8.93% | 0.9347 | +0.8% |
| L5 | 520.6 ± 28 (-23.5%) | 919.2 (-23.9%) | 7.89% | 0.9429 | +1.2% |
| L6 | 511.1 ± 21 (-24.9%) | 897.2 (-25.7%) | 7.74% | 0.9457 | +1.3% |
| LightGBM direct | 514.9 (-24.3%) | 867.0 (-28.2%) | 7.40% | 0.9494 | +3.0% |
| LightGBM residual | 505.3 (-25.7%) | 895.9 (-25.9%) | 7.43% | 0.9459 | +1.7% |
| historical median | 597.0 (-12.2%) | 1006.0 (-16.7%) | 9.08% | 0.9318 | -3.1% |
| LSTM rule-selected | 534.0 ± 16 (-21.5%) | 935.3 (-22.6%) | 8.07% | 0.9410 | +1.5% |
| LightGBM rule-selected | 505.3 (-25.7%) | 895.9 (-25.9%) | 7.43% | 0.9459 | +1.7% |

## Paired tests (two-sided); `p seeds` as in batch 2. A difference counts only if days AND seeds agree.

| station | days | A | B | MAE A | MAE B | delta | p days (t) | p days (Wilcoxon) | p seeds | days A better |
|---|---|---|---|---|---|---|---|---|---|---|
| Kaihin-Makuhari | all (92) | L4 | L3 | 636.9 | 583.0 | +9.2% | 0.034 | 0.096 | 0.000 | 42/92 |
| Kaihin-Makuhari | all (92) | L5 | L4 | 594.5 | 636.9 | -6.7% | 0.004 | 0.001 | 0.000 | 64/92 |
| Kaihin-Makuhari | all (92) | L6 | L5 | 581.8 | 594.5 | -2.1% | 0.464 | 0.411 | 0.172 | 53/92 |
| Kaihin-Makuhari | all (92) | L6 | L0 | 581.8 | 593.4 | -2.0% | 0.617 | 0.012 | 0.170 | 65/92 |
| Kaihin-Makuhari | all (92) | LSTM rule-selected | L0 | 602.2 | 593.4 | +1.5% | 0.776 | 0.039 | 0.334 | 62/92 |
| Kaihin-Makuhari | all (92) | LSTM rule-selected | LightGBM rule-selected | 602.2 | 541.3 | +11.3% | 0.052 | 0.136 | 0.000 | 42/92 |
| Kaihin-Makuhari | all (92) | LSTM rule-selected | historical median | 602.2 | 554.2 | +8.7% | 0.157 | 0.315 | 0.000 | 41/92 |
| Kaihin-Makuhari | all (92) | LightGBM rule-selected | historical median | 541.3 | 554.2 | -2.3% | 0.273 | 0.177 | nan | 54/92 |
| Kaihin-Makuhari | all (92) | L6 | LightGBM residual | 581.8 | 541.3 | +7.5% | 0.085 | 0.105 | 0.000 | 39/92 |
| Kaihin-Makuhari | all (92) | L4 | LightGBM direct | 636.9 | 554.0 | +15.0% | 0.003 | 0.001 | 0.000 | 29/92 |
| Kaihin-Makuhari | hourly peak (29) | L4 | L3 | 928.3 | 821.1 | +13.1% | 0.075 | 0.076 | 0.000 | 11/29 |
| Kaihin-Makuhari | hourly peak (29) | L5 | L4 | 971.3 | 928.3 | +4.6% | 0.044 | 0.101 | 0.067 | 13/29 |
| Kaihin-Makuhari | hourly peak (29) | L6 | L5 | 963.3 | 971.3 | -0.8% | 0.825 | 0.966 | 0.681 | 14/29 |
| Kaihin-Makuhari | hourly peak (29) | L6 | L0 | 963.3 | 844.9 | +14.0% | 0.044 | 0.137 | 0.000 | 13/29 |
| Kaihin-Makuhari | hourly peak (29) | LSTM rule-selected | L0 | 997.4 | 844.9 | +18.1% | 0.047 | 0.088 | 0.000 | 12/29 |
| Kaihin-Makuhari | hourly peak (29) | LSTM rule-selected | LightGBM rule-selected | 997.4 | 935.6 | +6.6% | 0.475 | 0.639 | 0.001 | 16/29 |
| Kaihin-Makuhari | hourly peak (29) | LSTM rule-selected | historical median | 997.4 | 970.7 | +2.8% | 0.764 | 0.609 | 0.071 | 16/29 |
| Kaihin-Makuhari | hourly peak (29) | LightGBM rule-selected | historical median | 935.6 | 970.7 | -3.6% | 0.118 | 0.149 | nan | 19/29 |
| Kaihin-Makuhari | hourly peak (29) | L6 | LightGBM residual | 963.3 | 935.6 | +3.0% | 0.681 | 0.442 | 0.085 | 16/29 |
| Kaihin-Makuhari | hourly peak (29) | L4 | LightGBM direct | 928.3 | 935.9 | -0.8% | 0.893 | 0.468 | 0.682 | 15/29 |
| Shin-Yokohama | all (92) | L4 | L3 | 594.4 | 720.3 | -17.5% | 0.004 | 0.000 | 0.000 | 68/92 |
| Shin-Yokohama | all (92) | L5 | L4 | 537.3 | 594.4 | -9.6% | 0.000 | 0.000 | 0.000 | 74/92 |
| Shin-Yokohama | all (92) | L6 | L5 | 534.5 | 537.3 | -0.5% | 0.844 | 0.821 | 0.793 | 45/92 |
| Shin-Yokohama | all (92) | L6 | L0 | 534.5 | 692.4 | -22.8% | 0.002 | 0.000 | 0.000 | 63/92 |
| Shin-Yokohama | all (92) | LSTM rule-selected | L0 | 555.6 | 692.4 | -19.8% | 0.005 | 0.000 | 0.000 | 64/92 |
| Shin-Yokohama | all (92) | LSTM rule-selected | LightGBM rule-selected | 555.6 | 533.5 | +4.1% | 0.313 | 0.392 | 0.002 | 43/92 |
| Shin-Yokohama | all (92) | LSTM rule-selected | historical median | 555.6 | 617.8 | -10.1% | 0.032 | 0.004 | 0.000 | 55/92 |
| Shin-Yokohama | all (92) | LightGBM rule-selected | historical median | 533.5 | 617.8 | -13.7% | 0.000 | 0.000 | nan | 56/92 |
| Shin-Yokohama | all (92) | L6 | LightGBM residual | 534.5 | 533.5 | +0.2% | 0.947 | 0.752 | 0.877 | 43/92 |
| Shin-Yokohama | all (92) | L4 | LightGBM direct | 594.4 | 543.5 | +9.4% | 0.062 | 0.203 | 0.001 | 42/92 |
| Shin-Yokohama | hourly peak (6) | L4 | L3 | 809.9 | 885.5 | -8.5% | 0.394 | 0.562 | 0.005 | 4/6 |
| Shin-Yokohama | hourly peak (6) | L5 | L4 | 777.7 | 809.9 | -4.0% | 0.393 | 0.844 | 0.258 | 3/6 |
| Shin-Yokohama | hourly peak (6) | L6 | L5 | 870.0 | 777.7 | +11.9% | 0.236 | 0.094 | 0.002 | 1/6 |
| Shin-Yokohama | hourly peak (6) | L6 | L0 | 870.0 | 866.6 | +0.4% | 0.923 | 1.000 | 0.889 | 3/6 |
| Shin-Yokohama | hourly peak (6) | LSTM rule-selected | L0 | 864.4 | 866.6 | -0.3% | 0.950 | 0.844 | 0.928 | 4/6 |
| Shin-Yokohama | hourly peak (6) | LSTM rule-selected | LightGBM rule-selected | 864.4 | 937.3 | -7.8% | 0.490 | 0.312 | 0.001 | 5/6 |
| Shin-Yokohama | hourly peak (6) | LSTM rule-selected | historical median | 864.4 | 915.6 | -5.6% | 0.678 | 0.438 | 0.007 | 4/6 |
| Shin-Yokohama | hourly peak (6) | LightGBM rule-selected | historical median | 937.3 | 915.6 | +2.4% | 0.641 | 0.438 | nan | 2/6 |
| Shin-Yokohama | hourly peak (6) | L6 | LightGBM residual | 870.0 | 937.3 | -7.2% | 0.526 | 0.562 | 0.002 | 4/6 |
| Shin-Yokohama | hourly peak (6) | L4 | LightGBM direct | 809.9 | 954.3 | -15.1% | 0.140 | 0.156 | 0.000 | 5/6 |