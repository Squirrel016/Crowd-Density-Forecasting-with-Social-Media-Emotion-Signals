# Event calendar experiment — results

Frozen LightGBM residual + calendar features of Kaihin-Makuhari (README.md, fixed before running).

Baselines reproduce the frozen predictions: tuned max |diff| 1.8e-12, fixed max |diff| 1.8e-12.

## Primary hypothesis: calendar vs baseline, Kaihin-Makuhari peak days

- tuned: MAE 862.2 vs 935.6, difference -73.5 [95% weekly-block CI -125.1, -14.5], relative -7.9% [-13.3%, -1.8%], 11 weeks -> interval entirely below 0: yes
- fixed: MAE 891.1 vs 935.6 (-4.8%) -> same direction: yes
- **verdict (both required): SUPPORTED**

## LightGBM settings chosen (tuned; validation MAE, both stations)

| mode | fold | leaves | min data | lambda | trees | validation MAE | val MK |
|---|---|---|---|---|---|---|---|
| baseline | Aug | 7 | 60 | 5.0 | 33 | 430.6 | 373.9 |
| baseline | Sep | 7 | 60 | 0.0 | 532 | 353.8 | 394.4 |
| baseline | Oct | 7 | 60 | 5.0 | 89 | 646.8 | 914.4 |
| presence | Aug | 7 | 60 | 5.0 | 71 | 420.5 | 366.3 |
| presence | Sep | 7 | 20 | 0.0 | 1112 | 337.3 | 362.2 |
| presence | Oct | 7 | 60 | 5.0 | 102 | 649.9 | 916.3 |
| calendar | Aug | 31 | 20 | 5.0 | 73 | 404.3 | 352.6 |
| calendar | Sep | 15 | 60 | 5.0 | 669 | 312.1 | 304.1 |
| calendar | Oct | 15 | 60 | 0.0 | 100 | 643.5 | 899.6 |
| count7d | Aug | 7 | 60 | 5.0 | 119 | 410.4 | 366.1 |
| count7d | Sep | 7 | 20 | 0.0 | 1792 | 319.8 | 342.8 |
| count7d | Oct | 7 | 60 | 5.0 | 141 | 644.0 | 899.2 |
| calendar+count7d | Aug | 7 | 60 | 0.0 | 105 | 413.9 | 365.2 |
| calendar+count7d | Sep | 31 | 20 | 5.0 | 402 | 299.6 | 295.2 |
| calendar+count7d | Oct | 15 | 60 | 5.0 | 93 | 644.1 | 900.4 |

## Test (tuned): Kaihin-Makuhari, peak days (hourly) (29 days)

| Mode | MAE (Δ vs baseline) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| baseline | 935.6 | 1602.8 | 20.51% | 0.7811 | +16.9% |
| presence | 920.8 (-1.6%) | 1565.4 (-2.3%) | 21.10% | 0.7912 | +16.3% |
| calendar | 862.2 (-7.9%) | 1484.8 (-7.4%) | 19.32% | 0.8122 | +14.5% |
| count7d | 876.2 (-6.4%) | 1476.3 (-7.9%) | 21.03% | 0.8143 | +15.6% |
| calendar+count7d | 835.2 (-10.7%) | 1432.4 (-10.6%) | 19.37% | 0.8252 | +14.9% |

## Test (tuned): Kaihin-Makuhari, all days (92 days)

| Mode | MAE (Δ vs baseline) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| baseline | 541.3 | 1034.2 | 16.68% | 0.8774 | +2.3% |
| presence | 536.1 (-1.0%) | 1019.6 (-1.4%) | 17.44% | 0.8808 | +2.4% |
| calendar | 503.9 (-6.9%) | 979.1 (-5.3%) | 16.22% | 0.8901 | +1.6% |
| count7d | 549.5 (+1.5%) | 1010.7 (-2.3%) | 18.97% | 0.8829 | +1.1% |
| calendar+count7d | 509.9 (-5.8%) | 970.7 (-6.1%) | 17.13% | 0.8920 | +1.5% |

## Test (tuned): Kaihin-Makuhari, non-peak days (hourly) (63 days)

| Mode | MAE (Δ vs baseline) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| baseline | 359.7 | 616.1 | 14.92% | 0.9466 | -4.4% |
| presence | 359.0 (-0.2%) | 624.5 (+1.4%) | 15.76% | 0.9451 | -3.9% |
| calendar | 339.1 (-5.7%) | 620.5 (+0.7%) | 14.80% | 0.9458 | -4.3% |
| count7d | 399.2 (+11.0%) | 699.0 (+13.5%) | 18.03% | 0.9313 | -5.5% |
| calendar+count7d | 360.1 (+0.1%) | 657.0 (+6.6%) | 16.09% | 0.9393 | -4.6% |

## Test (tuned): Shin-Yokohama, all days (92 days)

| Mode | MAE (Δ vs baseline) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| baseline | 533.5 | 937.1 | 7.69% | 0.9408 | +3.1% |
| presence | 523.0 (-2.0%) | 917.8 (-2.1%) | 7.51% | 0.9432 | +4.1% |
| calendar | 507.8 (-4.8%) | 898.5 (-4.1%) | 7.29% | 0.9456 | +4.1% |
| count7d | 521.7 (-2.2%) | 908.0 (-3.1%) | 7.49% | 0.9444 | +4.6% |
| calendar+count7d | 521.3 (-2.3%) | 910.7 (-2.8%) | 7.49% | 0.9441 | +4.3% |

## Test (fixed): Kaihin-Makuhari, peak days (hourly) (29 days)

| Mode | MAE (Δ vs baseline) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| baseline | 935.6 | 1602.8 | 20.51% | 0.7811 | +16.9% |
| presence | 905.3 (-3.2%) | 1548.8 (-3.4%) | 20.17% | 0.7956 | +16.1% |
| calendar | 891.1 (-4.8%) | 1521.9 (-5.0%) | 19.92% | 0.8027 | +15.6% |
| count7d | 894.1 (-4.4%) | 1512.0 (-5.7%) | 20.98% | 0.8052 | +16.0% |
| calendar+count7d | 861.9 (-7.9%) | 1471.7 (-8.2%) | 19.82% | 0.8155 | +15.0% |

## Test (fixed): Kaihin-Makuhari, all days (92 days)

| Mode | MAE (Δ vs baseline) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| baseline | 541.3 | 1034.2 | 16.68% | 0.8774 | +2.3% |
| presence | 522.9 (-3.4%) | 1005.8 (-2.8%) | 16.51% | 0.8840 | +2.3% |
| calendar | 517.2 (-4.4%) | 999.8 (-3.3%) | 16.38% | 0.8854 | +2.2% |
| count7d | 538.9 (-0.4%) | 1009.1 (-2.4%) | 17.96% | 0.8833 | +1.7% |
| calendar+count7d | 514.8 (-4.9%) | 986.1 (-4.7%) | 16.91% | 0.8885 | +1.4% |

## Test (fixed): Kaihin-Makuhari, non-peak days (hourly) (63 days)

| Mode | MAE (Δ vs baseline) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| baseline | 359.7 | 616.1 | 14.92% | 0.9466 | -4.4% |
| presence | 346.8 (-3.6%) | 610.9 (-0.9%) | 14.82% | 0.9475 | -4.1% |
| calendar | 345.1 (-4.1%) | 627.4 (+1.8%) | 14.75% | 0.9446 | -4.0% |
| count7d | 375.3 (+4.3%) | 659.3 (+7.0%) | 16.57% | 0.9389 | -5.0% |
| calendar+count7d | 355.0 (-1.3%) | 650.4 (+5.6%) | 15.57% | 0.9405 | -4.8% |

## Test (fixed): Shin-Yokohama, all days (92 days)

| Mode | MAE (Δ vs baseline) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| baseline | 533.5 | 937.1 | 7.69% | 0.9408 | +3.1% |
| presence | 533.4 (-0.0%) | 937.4 (+0.0%) | 7.70% | 0.9408 | +3.2% |
| calendar | 539.6 (+1.2%) | 944.2 (+0.8%) | 7.77% | 0.9399 | +3.1% |
| count7d | 537.0 (+0.7%) | 938.7 (+0.2%) | 7.76% | 0.9406 | +3.2% |
| calendar+count7d | 539.1 (+1.1%) | 943.3 (+0.7%) | 7.78% | 0.9400 | +2.9% |

## Comparisons, Kaihin-Makuhari (A − B; weekly-block bootstrap 95% CI is the main evidence; t / Wilcoxon / Holm over the 4 comparisons for reference)

| config | days | role | A | B | MAE A | MAE B | diff [95% CI] | rel % [95% CI] | weeks | p t (Holm) | p W (Holm) | days A better |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tuned | peak days (hourly) (29) | primary | calendar | baseline | 862.2 | 935.6 | -73.5 [-125.1, -14.5] | -7.9 [-13.3, -1.8] | 11 | 0.004 (0.017) | 0.005 (0.021) | 22/29 |
| tuned | peak days (hourly) (29) | secondary | calendar | presence | 862.2 | 920.8 | -58.6 [-102.8, -9.7] | -6.4 [-12.7, -1.1] | 11 | 0.016 (0.047) | 0.009 (0.028) | 22/29 |
| tuned | peak days (hourly) (29) | secondary | calendar | count7d | 862.2 | 876.2 | -14.0 [-89.7, +59.8] | -1.6 [-12.1, +5.9] | 11 | 0.663 (0.663) | 0.639 (0.738) | 16/29 |
| tuned | peak days (hourly) (29) | secondary | calendar+count7d | calendar | 835.2 | 862.2 | -27.0 [-67.5, +13.7] | -3.1 [-6.5, +2.1] | 11 | 0.168 (0.336) | 0.369 (0.738) | 17/29 |
| tuned | all days (92) | primary | calendar | baseline | 503.9 | 541.3 | -37.3 [-60.6, -13.4] | -6.9 [-10.9, -2.7] | 14 | 0.005 (0.020) | 0.002 (0.008) | 56/92 |
| tuned | all days (92) | secondary | calendar | presence | 503.9 | 536.1 | -32.2 [-60.7, -5.6] | -6.0 [-11.4, -1.1] | 14 | 0.021 (0.062) | 0.009 (0.026) | 58/92 |
| tuned | all days (92) | secondary | calendar | count7d | 503.9 | 549.5 | -45.6 [-83.9, -9.6] | -8.3 [-15.5, -1.7] | 14 | 0.025 (0.062) | 0.036 (0.072) | 54/92 |
| tuned | all days (92) | secondary | calendar+count7d | calendar | 509.9 | 503.9 | +5.9 [-11.5, +25.4] | +1.2 [-2.0, +5.6] | 14 | 0.539 (0.539) | 0.791 (0.791) | 48/92 |
| tuned | non-peak days (hourly) (63) | primary | calendar | baseline | 339.1 | 359.7 | -20.7 [-38.5, -1.8] | -5.7 [-11.3, -0.6] | 13 | 0.180 (0.360) | 0.123 (0.370) | 34/63 |
| tuned | non-peak days (hourly) (63) | secondary | calendar | presence | 339.1 | 359.0 | -20.0 [-47.7, +3.9] | -5.6 [-12.1, +1.2] | 13 | 0.241 (0.360) | 0.200 (0.401) | 36/63 |
| tuned | non-peak days (hourly) (63) | secondary | calendar | count7d | 339.1 | 399.2 | -60.1 [-107.3, -18.5] | -15.1 [-21.9, -6.0] | 13 | 0.020 (0.079) | 0.033 (0.131) | 38/63 |
| tuned | non-peak days (hourly) (63) | secondary | calendar+count7d | calendar | 360.1 | 339.1 | +21.1 [+3.4, +42.3] | +6.2 [+1.2, +10.6] | 13 | 0.050 (0.151) | 0.388 (0.401) | 31/63 |
| fixed | peak days (hourly) (29) | primary | calendar | baseline | 891.1 | 935.6 | -44.5 [-94.0, +6.3] | -4.8 [-8.3, +0.9] | 11 | 0.024 (0.071) | 0.024 (0.097) | 20/29 |
| fixed | peak days (hourly) (29) | secondary | calendar | presence | 891.1 | 905.3 | -14.2 [-46.3, +21.9] | -1.6 [-4.5, +2.7] | 11 | 0.299 (0.599) | 0.149 (0.299) | 20/29 |
| fixed | peak days (hourly) (29) | secondary | calendar | count7d | 891.1 | 894.1 | -3.0 [-39.9, +33.6] | -0.3 [-4.7, +3.9] | 11 | 0.844 (0.844) | 0.481 (0.481) | 17/29 |
| fixed | peak days (hourly) (29) | secondary | calendar+count7d | calendar | 861.9 | 891.1 | -29.2 [-59.6, -4.2] | -3.3 [-6.0, -0.5] | 11 | 0.007 (0.027) | 0.026 (0.097) | 19/29 |
| fixed | all days (92) | primary | calendar | baseline | 517.2 | 541.3 | -24.1 [-44.8, -5.2] | -4.4 [-7.2, -1.1] | 14 | 0.026 (0.104) | 0.007 (0.029) | 58/92 |
| fixed | all days (92) | secondary | calendar | presence | 517.2 | 522.9 | -5.7 [-20.7, +10.7] | -1.1 [-3.6, +2.3] | 14 | 0.451 (0.902) | 0.149 (0.297) | 57/92 |
| fixed | all days (92) | secondary | calendar | count7d | 517.2 | 538.9 | -21.7 [-35.4, -7.6] | -4.0 [-6.7, -1.4] | 14 | 0.047 (0.140) | 0.047 (0.141) | 54/92 |
| fixed | all days (92) | secondary | calendar+count7d | calendar | 514.8 | 517.2 | -2.4 [-12.4, +5.7] | -0.5 [-2.1, +1.2] | 14 | 0.659 (0.902) | 0.441 (0.441) | 50/92 |
| fixed | non-peak days (hourly) (63) | primary | calendar | baseline | 345.1 | 359.7 | -14.7 [-29.9, +0.2] | -4.1 [-8.9, +0.0] | 13 | 0.260 (0.519) | 0.115 (0.346) | 38/63 |
| fixed | non-peak days (hourly) (63) | secondary | calendar | presence | 345.1 | 346.8 | -1.8 [-13.3, +10.7] | -0.5 [-3.7, +3.2] | 13 | 0.847 (0.847) | 0.533 (0.953) | 37/63 |
| fixed | non-peak days (hourly) (63) | secondary | calendar | count7d | 345.1 | 375.3 | -30.3 [-53.5, -8.8] | -8.1 [-12.2, -2.8] | 13 | 0.035 (0.138) | 0.069 (0.274) | 37/63 |
| fixed | non-peak days (hourly) (63) | secondary | calendar+count7d | calendar | 355.0 | 345.1 | +10.0 [+2.1, +19.2] | +2.9 [+0.7, +4.8] | 13 | 0.091 (0.273) | 0.476 (0.953) | 31/63 |

## Descriptive: Kaihin-Makuhari MAE by day category (tuned; no tests)

| category | days (peak) | baseline | presence | calendar | count7d | calendar+count7d |
|---|---|---|---|---|---|---|
| NPB game | 30 (15) | 646.2 | 640.4 | 588.8 | 646.2 | 604.0 |
| big show | 6 (6) | 1481.2 | 1401.3 | 1364.7 | 1359.0 | 1293.7 |
| Messe public (no stadium) | 26 (6) | 453.0 | 447.5 | 429.1 | 503.6 | 446.5 |
| Messe trade only | 11 (1) | 321.0 | 362.9 | 349.0 | 359.1 | 344.8 |
| no event | 19 (1) | 327.2 | 319.8 | 290.3 | 314.4 | 296.0 |

## Descriptive: peak days, daily-peak underestimate and peak-hour error (tuned; no tests)

Underestimate = (max actual − max forecast) / max actual; hour error = |hour of actual max − hour of forecast max|.

| category | peak days | baseline under / hour err | presence under / hour err | calendar under / hour err | count7d under / hour err | calendar+count7d under / hour err |
|---|---|---|---|---|---|---|
| NPB game | 15 | +16.2% / 2.2 h | +13.7% / 2.3 h | +12.6% / 1.9 h | +13.8% / 2.4 h | +12.8% / 2.2 h |
| big show | 6 | +27.6% / 1.0 h | +26.8% / 0.7 h | +23.3% / 1.2 h | +25.2% / 1.0 h | +24.1% / 1.0 h |
| Messe public (no stadium) | 6 | +13.9% / 1.5 h | +17.0% / 1.8 h | +14.4% / 1.8 h | +15.7% / 1.8 h | +15.8% / 1.7 h |
| Messe trade only | 1 | +11.6% / 0.0 h | +16.5% / 1.0 h | +19.9% / 1.0 h | +12.8% / 1.0 h | +10.5% / 1.0 h |
| no event | 1 | -13.4% / 1.0 h | -10.8% / 1.0 h | -14.1% / 2.0 h | -13.8% / 1.0 h | -10.3% / 0.0 h |
| all | 29 | +16.9% / 1.7 h | +16.3% / 1.8 h | +14.5% / 1.7 h | +15.6% / 1.9 h | +14.9% / 1.7 h |

## Error case: 2026-08-13 (peak day with no calendar event)

| mode | MAE | daily-peak under |
|---|---|---|
| baseline | 765.9 | -13.4% |
| presence | 703.9 | -10.8% |
| calendar | 747.5 | -14.1% |
| count7d | 743.1 | -13.8% |
| calendar+count7d | 692.6 | -10.3% |
