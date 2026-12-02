# Step 6, batch 2: training procedure and structure (L1-L3), same validation for LightGBM

- guard: generic trainer with L0 settings vs batch-1 L0 (seed 42), max |diff| 1.82e-12

## Splits

| fold | inner training to | validation | training to (refit) | first test origin | inner rows | validation rows | refit rows | guard |
|---|---|---|---|---|---|---|---|---|
| Aug | 2026-07-23 00:00:00 | 07-24 00 .. 07-30 23 | 2026-07-31 00:00:00 | 2026-07-31 00:00:00 | 964 | 336 | 1348 | True |
| Sep | 2026-08-16 00:00:00 | 08-17 00 .. 08-30 23 | 2026-08-31 00:00:00 | 2026-08-31 00:00:00 | 2116 | 672 | 2836 | True |
| Oct | 2026-09-15 00:00:00 | 09-16 00 .. 09-29 23 | 2026-09-30 00:00:00 | 2026-09-30 00:00:00 | 3556 | 672 | 4276 | True |

## Epochs: best per seed (patience 10), median used for the refit

| version | fold | min | median (used) | max | seeds at the 100-epoch limit |
|---|---|---|---|---|---|
| L1 | Aug | 13 | 36 | 50 | 0 |
| L1 | Oct | 13 | 22 | 28 | 0 |
| L1 | Sep | 17 | 30 | 52 | 0 |
| L2 | Aug | 22 | 26 | 39 | 0 |
| L2 | Oct | 14 | 20 | 40 | 0 |
| L2 | Sep | 23 | 36 | 45 | 0 |
| L3 | Aug | 12 | 20 | 32 | 0 |
| L3 | Oct | 10 | 16 | 22 | 0 |
| L3 | Sep | 14 | 30 | 34 | 0 |

## Validation MAE (people; LSTM: mean over 10 seeds at the epochs used). No test data involved.

| model | Aug | Sep | Oct | mean | MK mean | SY mean |
|---|---|---|---|---|---|---|
| L0 | 602.2 | 443.3 | 861.8 | 635.8 | 633.9 | 637.6 |
| L1 | 620.9 | 462.5 | 862.3 | 648.6 | 666.2 | 630.9 |
| L2 | 605.2 | 469.0 | 870.3 | 648.1 | 651.7 | 644.6 |
| L3 | 543.2 | 425.2 | 869.5 | 612.6 | 630.4 | 594.8 |
| LightGBM direct | 496.7 | 399.5 | 707.0 | 534.4 | 605.7 | 463.1 |
| LightGBM residual | 430.6 | 353.8 | 646.8 | 477.1 | 560.9 | 393.2 |

## LightGBM settings chosen

| target | fold | leaves | min data | lambda | trees | validation MAE |
|---|---|---|---|---|---|---|
| direct | Aug | 7 | 20 | 5.0 | 154 | 496.7 |
| direct | Sep | 7 | 60 | 5.0 | 951 | 399.5 |
| direct | Oct | 7 | 60 | 5.0 | 188 | 707.0 |
| residual | Aug | 7 | 60 | 5.0 | 33 | 430.6 |
| residual | Sep | 7 | 60 | 0.0 | 532 | 353.8 |
| residual | Oct | 7 | 60 | 5.0 | 89 | 646.8 |

## Test: Kaihin-Makuhari, all days (92 days)

| Mode | MAE (Δ vs L0) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| L0 (50 epochs) | 593.4 ± 19 | 1010.8 | 22.86% | 0.8828 | -0.2% |
| L1 | 604.9 ± 17 (+1.9%) | 1015.0 (+0.4%) | 23.51% | 0.8819 | +0.5% |
| L2 | 595.7 ± 24 (+0.4%) | 1009.9 (-0.1%) | 22.12% | 0.8830 | -0.0% |
| L3 | 583.0 ± 22 (-1.8%) | 1009.1 (-0.2%) | 20.68% | 0.8832 | +0.0% |
| LightGBM direct | 554.0 (-6.6%) | 1041.8 (+3.1%) | 17.51% | 0.8756 | +3.7% |
| LightGBM residual | 541.3 (-8.8%) | 1034.2 (+2.3%) | 16.68% | 0.8774 | +2.3% |
| historical median | 554.2 (-6.6%) | 1067.8 (+5.6%) | 16.17% | 0.8693 | +1.5% |

## Test: Kaihin-Makuhari, peak days (hourly) (29 days)

| Mode | MAE (Δ vs L0) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| L0 (50 epochs) | 844.9 ± 21 | 1409.8 | 23.08% | 0.8306 | +13.7% |
| L1 | 840.9 ± 38 (-0.5%) | 1397.0 (-0.9%) | 23.56% | 0.8335 | +14.4% |
| L2 | 820.3 ± 23 (-2.9%) | 1384.3 (-1.8%) | 22.15% | 0.8366 | +13.4% |
| L3 | 821.1 ± 26 (-2.8%) | 1408.9 (-0.1%) | 20.64% | 0.8307 | +13.9% |
| LightGBM direct | 935.9 (+10.8%) | 1608.1 (+14.1%) | 20.55% | 0.7797 | +19.8% |
| LightGBM residual | 935.6 (+10.7%) | 1602.8 (+13.7%) | 20.51% | 0.7811 | +16.9% |
| historical median | 970.7 (+14.9%) | 1651.6 (+17.2%) | 20.65% | 0.7676 | +15.7% |

## Test: Kaihin-Makuhari, non-peak days (hourly) (63 days)

| Mode | MAE (Δ vs L0) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| L0 (50 epochs) | 477.7 ± 30 | 758.9 | 22.76% | 0.9188 | -6.6% |
| L1 | 496.3 ± 21 (+3.9%) | 777.5 (+2.5%) | 23.49% | 0.9149 | -5.8% |
| L2 | 492.4 ± 36 (+3.1%) | 777.7 (+2.5%) | 22.11% | 0.9145 | -6.2% |
| L3 | 473.4 ± 28 (-0.9%) | 756.0 (-0.4%) | 20.69% | 0.9193 | -6.4% |
| LightGBM direct | 378.2 (-20.8%) | 628.0 (-17.2%) | 16.12% | 0.9445 | -3.6% |
| LightGBM residual | 359.7 (-24.7%) | 616.1 (-18.8%) | 14.92% | 0.9466 | -4.4% |
| historical median | 362.4 (-24.1%) | 639.9 (-15.7%) | 14.10% | 0.9424 | -5.0% |

## Test: Shin-Yokohama, all days (92 days)

| Mode | MAE (Δ vs L0) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| L0 (50 epochs) | 692.4 ± 26 | 1215.6 | 10.55% | 0.9003 | -2.3% |
| L1 | 700.4 ± 46 (+1.2%) | 1194.8 (-1.7%) | 10.78% | 0.9035 | -1.7% |
| L2 | 727.9 ± 28 (+5.1%) | 1252.1 (+3.0%) | 11.02% | 0.8943 | -2.7% |
| L3 | 720.3 ± 46 (+4.0%) | 1259.4 (+3.6%) | 10.78% | 0.8929 | -3.7% |
| LightGBM direct | 543.5 (-21.5%) | 916.6 (-24.6%) | 7.67% | 0.9434 | +4.4% |
| LightGBM residual | 533.5 (-23.0%) | 937.1 (-22.9%) | 7.69% | 0.9408 | +3.1% |
| historical median | 617.8 (-10.8%) | 1031.4 (-15.2%) | 9.23% | 0.9283 | -1.6% |

## Test: Shin-Yokohama, peak days (hourly) (6 days)

| Mode | MAE (Δ vs L0) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| L0 (50 epochs) | 866.6 ± 58 | 1315.2 | 11.89% | 0.8819 | +11.4% |
| L1 | 884.8 ± 55 (+2.1%) | 1333.6 (+1.4%) | 12.30% | 0.8785 | +12.4% |
| L2 | 872.6 ± 57 (+0.7%) | 1332.6 (+1.3%) | 11.95% | 0.8788 | +12.3% |
| L3 | 885.5 ± 49 (+2.2%) | 1357.3 (+3.2%) | 11.94% | 0.8742 | +12.3% |
| LightGBM direct | 954.3 (+10.1%) | 1451.5 (+10.4%) | 11.43% | 0.8565 | +24.7% |
| LightGBM residual | 937.3 (+8.2%) | 1400.7 (+6.5%) | 11.39% | 0.8664 | +22.7% |
| historical median | 915.6 (+5.7%) | 1343.1 (+2.1%) | 11.45% | 0.8771 | +20.8% |

## Test: Shin-Yokohama, non-peak days (hourly) (86 days)

| Mode | MAE (Δ vs L0) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| L0 (50 epochs) | 680.3 ± 27 | 1208.2 | 10.46% | 0.9016 | -3.3% |
| L1 | 687.5 ± 51 (+1.1%) | 1184.1 (-2.0%) | 10.67% | 0.9052 | -2.7% |
| L2 | 717.8 ± 29 (+5.5%) | 1246.3 (+3.1%) | 10.96% | 0.8953 | -3.8% |
| L3 | 708.8 ± 49 (+4.2%) | 1252.1 (+3.6%) | 10.70% | 0.8942 | -4.8% |
| LightGBM direct | 514.9 (-24.3%) | 867.0 (-28.2%) | 7.40% | 0.9494 | +3.0% |
| LightGBM residual | 505.3 (-25.7%) | 895.9 (-25.9%) | 7.43% | 0.9459 | +1.7% |
| historical median | 597.0 (-12.2%) | 1006.0 (-16.7%) | 9.08% | 0.9318 | -3.1% |

## Paired tests (two-sided). `p seeds`: Welch t-test over seeds (LSTM vs LSTM) or one-sample t-test against the deterministic model. A difference counts only if days AND seeds agree.

| station | days | A | B | MAE A | MAE B | delta | p days (t) | p days (Wilcoxon) | p seeds | days A better |
|---|---|---|---|---|---|---|---|---|---|---|
| Kaihin-Makuhari | all (92) | L1 | L0 (50 epochs) | 604.9 | 593.4 | +1.9% | 0.019 | 0.000 | 0.169 | 26/92 |
| Kaihin-Makuhari | all (92) | L2 | L1 | 595.7 | 604.9 | -1.5% | 0.081 | 0.062 | 0.331 | 56/92 |
| Kaihin-Makuhari | all (92) | L3 | L2 | 583.0 | 595.7 | -2.1% | 0.002 | 0.002 | 0.226 | 58/92 |
| Kaihin-Makuhari | all (92) | L3 | L0 (50 epochs) | 583.0 | 593.4 | -1.8% | 0.048 | 0.048 | 0.268 | 53/92 |
| Kaihin-Makuhari | all (92) | L3 | LightGBM direct | 583.0 | 554.0 | +5.2% | 0.163 | 0.095 | 0.002 | 37/92 |
| Kaihin-Makuhari | all (92) | L3 | LightGBM residual | 583.0 | 541.3 | +7.7% | 0.031 | 0.013 | 0.000 | 33/92 |
| Kaihin-Makuhari | all (92) | LightGBM residual | historical median | 541.3 | 554.2 | -2.3% | 0.273 | 0.177 | nan | 54/92 |
| Kaihin-Makuhari | hourly peak (29) | L1 | L0 (50 epochs) | 840.9 | 844.9 | -0.5% | 0.668 | 0.966 | 0.778 | 15/29 |
| Kaihin-Makuhari | hourly peak (29) | L2 | L1 | 820.3 | 840.9 | -2.5% | 0.071 | 0.101 | 0.163 | 20/29 |
| Kaihin-Makuhari | hourly peak (29) | L3 | L2 | 821.1 | 820.3 | +0.1% | 0.920 | 0.932 | 0.938 | 14/29 |
| Kaihin-Makuhari | hourly peak (29) | L3 | L0 (50 epochs) | 821.1 | 844.9 | -2.8% | 0.025 | 0.007 | 0.037 | 20/29 |
| Kaihin-Makuhari | hourly peak (29) | L3 | LightGBM direct | 821.1 | 935.9 | -12.3% | 0.001 | 0.001 | 0.000 | 22/29 |
| Kaihin-Makuhari | hourly peak (29) | L3 | LightGBM residual | 821.1 | 935.6 | -12.2% | 0.001 | 0.001 | 0.000 | 23/29 |
| Kaihin-Makuhari | hourly peak (29) | LightGBM residual | historical median | 935.6 | 970.7 | -3.6% | 0.118 | 0.149 | nan | 19/29 |
| Shin-Yokohama | all (92) | L1 | L0 (50 epochs) | 700.4 | 692.4 | +1.2% | 0.358 | 0.003 | 0.642 | 29/92 |
| Shin-Yokohama | all (92) | L2 | L1 | 727.9 | 700.4 | +3.9% | 0.001 | 0.001 | 0.130 | 32/92 |
| Shin-Yokohama | all (92) | L3 | L2 | 720.3 | 727.9 | -1.0% | 0.193 | 0.244 | 0.666 | 47/92 |
| Shin-Yokohama | all (92) | L3 | L0 (50 epochs) | 720.3 | 692.4 | +4.0% | 0.011 | 0.001 | 0.118 | 33/92 |
| Shin-Yokohama | all (92) | L3 | LightGBM direct | 720.3 | 543.5 | +32.5% | 0.000 | 0.000 | 0.000 | 31/92 |
| Shin-Yokohama | all (92) | L3 | LightGBM residual | 720.3 | 533.5 | +35.0% | 0.000 | 0.000 | 0.000 | 30/92 |
| Shin-Yokohama | all (92) | LightGBM residual | historical median | 533.5 | 617.8 | -13.7% | 0.000 | 0.000 | nan | 56/92 |
| Shin-Yokohama | hourly peak (6) | L1 | L0 (50 epochs) | 884.8 | 866.6 | +2.1% | 0.402 | 0.562 | 0.479 | 3/6 |
| Shin-Yokohama | hourly peak (6) | L2 | L1 | 872.6 | 884.8 | -1.4% | 0.366 | 0.688 | 0.630 | 3/6 |
| Shin-Yokohama | hourly peak (6) | L3 | L2 | 885.5 | 872.6 | +1.5% | 0.458 | 0.562 | 0.594 | 2/6 |
| Shin-Yokohama | hourly peak (6) | L3 | L0 (50 epochs) | 885.5 | 866.6 | +2.2% | 0.292 | 0.562 | 0.442 | 2/6 |
| Shin-Yokohama | hourly peak (6) | L3 | LightGBM direct | 885.5 | 954.3 | -7.2% | 0.433 | 0.312 | 0.002 | 5/6 |
| Shin-Yokohama | hourly peak (6) | L3 | LightGBM residual | 885.5 | 937.3 | -5.5% | 0.611 | 0.562 | 0.008 | 4/6 |
| Shin-Yokohama | hourly peak (6) | LightGBM residual | historical median | 937.3 | 915.6 | +2.4% | 0.641 | 0.438 | nan | 2/6 |