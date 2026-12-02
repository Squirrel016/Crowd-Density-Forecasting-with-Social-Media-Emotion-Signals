# Frozen baselines (24 h ahead, walk-forward Aug / Sep / Oct 2026)

Main baseline: LightGBM residual. Controls: LSTM L6, L3, L0, historical median.

LSTM epochs used: L0 Aug 50, L0 Sep 50, L0 Oct 50, L3 Aug 20, L3 Sep 30, L3 Oct 16, L6 Aug 30, L6 Sep 12, L6 Oct 4

## LightGBM settings chosen (validation MAE)

| fold | leaves | min data | lambda | trees | validation MAE |
|---|---|---|---|---|---|
| Aug | 7 | 60 | 5.0 | 33 | 430.6 |
| Sep | 7 | 60 | 0.0 | 532 | 353.8 |
| Oct | 7 | 60 | 5.0 | 89 | 646.8 |

## Test: Kaihin-Makuhari, all days (92 days)

| Mode | MAE (Δ vs LightGBM) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| LightGBM residual | 541.3 | 1034.2 | 16.68% | 0.8774 | +2.3% |
| LSTM L6 | 581.8 ± 18 (+7.5%) | 1092.4 (+5.6%) | 18.69% | 0.8631 | +1.1% |
| LSTM L3 | 583.0 ± 22 (+7.7%) | 1009.1 (-2.4%) | 20.68% | 0.8832 | +0.0% |
| LSTM L0 | 593.4 ± 19 (+9.6%) | 1010.8 (-2.3%) | 22.86% | 0.8828 | -0.2% |
| historical median | 554.2 (+2.4%) | 1067.8 (+3.2%) | 16.17% | 0.8693 | +1.5% |

## Test: Kaihin-Makuhari, peak days (hourly) (29 days)

| Mode | MAE (Δ vs LightGBM) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| LightGBM residual | 935.6 | 1602.8 | 20.51% | 0.7811 | +16.9% |
| LSTM L6 | 963.3 ± 45 (+3.0%) | 1671.5 (+4.3%) | 22.68% | 0.7615 | +16.5% |
| LSTM L3 | 821.1 ± 26 (-12.2%) | 1408.9 (-12.1%) | 20.64% | 0.8307 | +13.9% |
| LSTM L0 | 844.9 ± 21 (-9.7%) | 1409.8 (-12.0%) | 23.08% | 0.8306 | +13.7% |
| historical median | 970.7 (+3.7%) | 1651.6 (+3.0%) | 20.65% | 0.7676 | +15.7% |

## Test: Kaihin-Makuhari, non-peak days (hourly) (63 days)

| Mode | MAE (Δ vs LightGBM) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| LightGBM residual | 359.7 | 616.1 | 14.92% | 0.9466 | -4.4% |
| LSTM L6 | 406.1 ± 11 (+12.9%) | 674.9 (+9.6%) | 16.86% | 0.9359 | -5.9% |
| LSTM L3 | 473.4 ± 28 (+31.6%) | 756.0 (+22.7%) | 20.69% | 0.9193 | -6.4% |
| LSTM L0 | 477.7 ± 30 (+32.8%) | 758.9 (+23.2%) | 22.76% | 0.9188 | -6.6% |
| historical median | 362.4 (+0.8%) | 639.9 (+3.9%) | 14.10% | 0.9424 | -5.0% |

## Test: Shin-Yokohama, all days (92 days)

| Mode | MAE (Δ vs LightGBM) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| LightGBM residual | 533.5 | 937.1 | 7.69% | 0.9408 | +3.1% |
| LSTM L6 | 534.5 ± 21 (+0.2%) | 930.0 (-0.8%) | 7.95% | 0.9416 | +2.6% |
| LSTM L3 | 720.3 ± 46 (+35.0%) | 1259.4 (+34.4%) | 10.78% | 0.8929 | -3.7% |
| LSTM L0 | 692.4 ± 26 (+29.8%) | 1215.6 (+29.7%) | 10.55% | 0.9003 | -2.3% |
| historical median | 617.8 (+15.8%) | 1031.4 (+10.1%) | 9.23% | 0.9283 | -1.6% |

## Test: Shin-Yokohama, peak days (hourly) (6 days)

| Mode | MAE (Δ vs LightGBM) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| LightGBM residual | 937.3 | 1400.7 | 11.39% | 0.8664 | +22.7% |
| LSTM L6 | 870.0 ± 49 (-7.2%) | 1311.1 (-6.4%) | 11.02% | 0.8826 | +21.6% |
| LSTM L3 | 885.5 ± 49 (-5.5%) | 1357.3 (-3.1%) | 11.94% | 0.8742 | +12.3% |
| LSTM L0 | 866.6 ± 58 (-7.5%) | 1315.2 (-6.1%) | 11.89% | 0.8819 | +11.4% |
| historical median | 915.6 (-2.3%) | 1343.1 (-4.1%) | 11.45% | 0.8771 | +20.8% |

## Test: Shin-Yokohama, non-peak days (hourly) (86 days)

| Mode | MAE (Δ vs LightGBM) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| LightGBM residual | 505.3 | 895.9 | 7.43% | 0.9459 | +1.7% |
| LSTM L6 | 511.1 ± 21 (+1.2%) | 897.2 (+0.1%) | 7.74% | 0.9457 | +1.3% |
| LSTM L3 | 708.8 ± 49 (+40.3%) | 1252.1 (+39.8%) | 10.70% | 0.8942 | -4.8% |
| LSTM L0 | 680.3 ± 27 (+34.6%) | 1208.2 (+34.9%) | 10.46% | 0.9016 | -3.3% |
| historical median | 597.0 (+18.2%) | 1006.0 (+12.3%) | 9.08% | 0.9318 | -3.1% |

## Paired tests against LightGBM residual (two-sided; counts only if days AND seeds agree)

| station | days | A | B | MAE A | MAE B | delta | p days (t) | p days (Wilcoxon) | p seeds | days A better |
|---|---|---|---|---|---|---|---|---|---|---|
| Kaihin-Makuhari | all (92) | LSTM L6 | LightGBM residual | 581.8 | 541.3 | +7.5% | 0.085 | 0.105 | 0.000 | 39/92 |
| Kaihin-Makuhari | all (92) | LSTM L3 | LightGBM residual | 583.0 | 541.3 | +7.7% | 0.031 | 0.013 | 0.000 | 33/92 |
| Kaihin-Makuhari | all (92) | LSTM L0 | LightGBM residual | 593.4 | 541.3 | +9.6% | 0.008 | 0.001 | 0.000 | 29/92 |
| Kaihin-Makuhari | all (92) | historical median | LightGBM residual | 554.2 | 541.3 | +2.4% | 0.273 | 0.177 | nan | 38/92 |
| Kaihin-Makuhari | hourly peak (29) | LSTM L6 | LightGBM residual | 963.3 | 935.6 | +3.0% | 0.681 | 0.442 | 0.085 | 16/29 |
| Kaihin-Makuhari | hourly peak (29) | LSTM L3 | LightGBM residual | 821.1 | 935.6 | -12.2% | 0.001 | 0.001 | 0.000 | 23/29 |
| Kaihin-Makuhari | hourly peak (29) | LSTM L0 | LightGBM residual | 844.9 | 935.6 | -9.7% | 0.012 | 0.026 | 0.000 | 20/29 |
| Kaihin-Makuhari | hourly peak (29) | historical median | LightGBM residual | 970.7 | 935.6 | +3.7% | 0.118 | 0.149 | nan | 10/29 |
| Shin-Yokohama | all (92) | LSTM L6 | LightGBM residual | 534.5 | 533.5 | +0.2% | 0.947 | 0.752 | 0.877 | 43/92 |
| Shin-Yokohama | all (92) | LSTM L3 | LightGBM residual | 720.3 | 533.5 | +35.0% | 0.000 | 0.000 | 0.000 | 30/92 |
| Shin-Yokohama | all (92) | LSTM L0 | LightGBM residual | 692.4 | 533.5 | +29.8% | 0.003 | 0.001 | 0.000 | 31/92 |
| Shin-Yokohama | all (92) | historical median | LightGBM residual | 617.8 | 533.5 | +15.8% | 0.000 | 0.000 | nan | 36/92 |
| Shin-Yokohama | hourly peak (6) | LSTM L6 | LightGBM residual | 870.0 | 937.3 | -7.2% | 0.526 | 0.562 | 0.002 | 4/6 |
| Shin-Yokohama | hourly peak (6) | LSTM L3 | LightGBM residual | 885.5 | 937.3 | -5.5% | 0.611 | 0.562 | 0.008 | 4/6 |
| Shin-Yokohama | hourly peak (6) | LSTM L0 | LightGBM residual | 866.6 | 937.3 | -7.5% | 0.492 | 0.438 | 0.004 | 4/6 |
| Shin-Yokohama | hourly peak (6) | historical median | LightGBM residual | 915.6 | 937.3 | -2.3% | 0.641 | 0.438 | nan | 4/6 |