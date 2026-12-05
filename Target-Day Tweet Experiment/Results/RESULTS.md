# Target-day tweet experiment — results

Frozen LightGBM residual + tweets of scheme B that name the target day, posted in [O − W, O), O = T − 24 h. Settings and comparisons fixed in README.md before running.

The baseline row reproduces the frozen predictions exactly (checked by the script).

## LightGBM settings chosen (validation MAE, both stations)

| mode | fold | leaves | min data | lambda | trees | validation MAE | val MK |
|---|---|---|---|---|---|---|---|
| baseline | Aug | 7 | 60 | 5.0 | 33 | 430.6 | 373.9 |
| baseline | Sep | 7 | 60 | 0.0 | 532 | 353.8 | 394.4 |
| baseline | Oct | 7 | 60 | 5.0 | 89 | 646.8 | 914.4 |
| count [7d] | Aug | 7 | 60 | 5.0 | 119 | 410.4 | 366.1 |
| count [7d] | Sep | 7 | 20 | 0.0 | 1792 | 319.8 | 342.8 |
| count [7d] | Oct | 7 | 60 | 5.0 | 141 | 644.0 | 899.2 |
| count+polarity [7d] | Aug | 7 | 60 | 5.0 | 129 | 412.3 | 374.0 |
| count+polarity [7d] | Sep | 31 | 60 | 5.0 | 455 | 323.1 | 337.6 |
| count+polarity [7d] | Oct | 15 | 60 | 5.0 | 64 | 647.8 | 915.5 |
| count+emotion8 [7d] | Aug | 7 | 20 | 5.0 | 125 | 411.1 | 360.4 |
| count+emotion8 [7d] | Sep | 31 | 60 | 0.0 | 307 | 340.7 | 371.3 |
| count+emotion8 [7d] | Oct | 7 | 60 | 5.0 | 157 | 646.5 | 899.4 |
| count+both [7d] | Aug | 7 | 20 | 5.0 | 180 | 413.5 | 367.5 |
| count+both [7d] | Sep | 31 | 20 | 5.0 | 268 | 334.5 | 360.9 |
| count+both [7d] | Oct | 7 | 60 | 5.0 | 119 | 652.8 | 918.8 |
| count [1d] | Aug | 7 | 60 | 5.0 | 61 | 421.5 | 364.2 |
| count [1d] | Sep | 7 | 20 | 5.0 | 905 | 329.1 | 349.4 |
| count [1d] | Oct | 7 | 60 | 5.0 | 150 | 636.0 | 887.8 |
| count+polarity [1d] | Aug | 7 | 60 | 5.0 | 48 | 417.4 | 363.4 |
| count+polarity [1d] | Sep | 15 | 20 | 5.0 | 575 | 333.4 | 359.7 |
| count+polarity [1d] | Oct | 15 | 60 | 5.0 | 73 | 636.4 | 890.6 |
| count+emotion8 [1d] | Aug | 7 | 60 | 5.0 | 51 | 420.6 | 369.9 |
| count+emotion8 [1d] | Sep | 15 | 60 | 5.0 | 283 | 341.7 | 371.8 |
| count+emotion8 [1d] | Oct | 15 | 60 | 5.0 | 130 | 629.3 | 871.3 |
| count+both [1d] | Aug | 7 | 60 | 0.0 | 51 | 415.6 | 360.4 |
| count+both [1d] | Sep | 31 | 60 | 5.0 | 190 | 341.7 | 368.6 |
| count+both [1d] | Oct | 31 | 60 | 5.0 | 210 | 622.2 | 860.8 |

## Test: Kaihin-Makuhari, peak days (hourly) (29 days)

| Mode | MAE (Δ vs baseline) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| baseline | 935.6 | 1602.8 | 20.51% | 0.7811 | +16.9% |
| count [7d] | 876.2 (-6.4%) | 1476.3 (-7.9%) | 21.03% | 0.8143 | +15.6% |
| count+polarity [7d] | 866.3 (-7.4%) | 1501.8 (-6.3%) | 20.16% | 0.8078 | +15.5% |
| count+emotion8 [7d] | 863.8 (-7.7%) | 1484.5 (-7.4%) | 19.84% | 0.8123 | +15.0% |
| count+both [7d] | 849.2 (-9.2%) | 1453.0 (-9.3%) | 20.56% | 0.8201 | +14.2% |
| count [1d] | 883.9 (-5.5%) | 1530.4 (-4.5%) | 20.66% | 0.8005 | +15.6% |
| count+polarity [1d] | 873.3 (-6.7%) | 1505.2 (-6.1%) | 20.73% | 0.8070 | +15.1% |
| count+emotion8 [1d] | 874.9 (-6.5%) | 1509.4 (-5.8%) | 21.01% | 0.8059 | +15.5% |
| count+both [1d] | 871.7 (-6.8%) | 1516.2 (-5.4%) | 20.82% | 0.8042 | +14.9% |

## Test: Kaihin-Makuhari, all days (92 days)

| Mode | MAE (Δ vs baseline) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| baseline | 541.3 | 1034.2 | 16.68% | 0.8774 | +2.3% |
| count [7d] | 549.5 (+1.5%) | 1010.7 (-2.3%) | 18.97% | 0.8829 | +1.1% |
| count+polarity [7d] | 523.8 (-3.2%) | 993.7 (-3.9%) | 17.14% | 0.8868 | +1.2% |
| count+emotion8 [7d] | 527.1 (-2.6%) | 992.4 (-4.0%) | 17.13% | 0.8871 | +1.0% |
| count+both [7d] | 523.8 (-3.2%) | 984.8 (-4.8%) | 17.41% | 0.8888 | +0.9% |
| count [1d] | 533.0 (-1.5%) | 1012.0 (-2.2%) | 17.32% | 0.8826 | +2.1% |
| count+polarity [1d] | 527.0 (-2.6%) | 997.1 (-3.6%) | 17.13% | 0.8860 | +2.0% |
| count+emotion8 [1d] | 529.7 (-2.1%) | 1003.9 (-2.9%) | 17.31% | 0.8845 | +1.9% |
| count+both [1d] | 532.3 (-1.7%) | 1010.8 (-2.3%) | 17.43% | 0.8829 | +1.4% |

## Test: Kaihin-Makuhari, non-peak days (hourly) (63 days)

| Mode | MAE (Δ vs baseline) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| baseline | 359.7 | 616.1 | 14.92% | 0.9466 | -4.4% |
| count [7d] | 399.2 (+11.0%) | 699.0 (+13.5%) | 18.03% | 0.9313 | -5.5% |
| count+polarity [7d] | 366.1 (+1.8%) | 635.4 (+3.1%) | 15.74% | 0.9432 | -5.4% |
| count+emotion8 [7d] | 372.1 (+3.4%) | 651.0 (+5.7%) | 15.89% | 0.9404 | -5.4% |
| count+both [7d] | 373.9 (+4.0%) | 666.6 (+8.2%) | 15.96% | 0.9375 | -5.2% |
| count [1d] | 371.4 (+3.3%) | 646.1 (+4.9%) | 15.78% | 0.9413 | -4.1% |
| count+polarity [1d] | 367.6 (+2.2%) | 639.6 (+3.8%) | 15.47% | 0.9425 | -4.1% |
| count+emotion8 [1d] | 370.7 (+3.1%) | 650.5 (+5.6%) | 15.60% | 0.9405 | -4.4% |
| count+both [1d] | 376.1 (+4.5%) | 658.8 (+6.9%) | 15.87% | 0.9390 | -4.8% |

## Test: Shin-Yokohama, all days (92 days)

| Mode | MAE (Δ vs baseline) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| baseline | 533.5 | 937.1 | 7.69% | 0.9408 | +3.1% |
| count [7d] | 521.7 (-2.2%) | 908.0 (-3.1%) | 7.49% | 0.9444 | +4.6% |
| count+polarity [7d] | 516.4 (-3.2%) | 901.4 (-3.8%) | 7.38% | 0.9452 | +4.2% |
| count+emotion8 [7d] | 524.7 (-1.6%) | 911.4 (-2.7%) | 7.46% | 0.9440 | +4.2% |
| count+both [7d] | 520.0 (-2.5%) | 908.9 (-3.0%) | 7.40% | 0.9443 | +4.3% |
| count [1d] | 527.3 (-1.1%) | 925.8 (-1.2%) | 7.55% | 0.9422 | +4.2% |
| count+polarity [1d] | 524.6 (-1.7%) | 924.6 (-1.3%) | 7.57% | 0.9424 | +3.5% |
| count+emotion8 [1d] | 529.4 (-0.8%) | 929.5 (-0.8%) | 7.60% | 0.9418 | +3.9% |
| count+both [1d] | 523.9 (-1.8%) | 924.2 (-1.4%) | 7.53% | 0.9424 | +3.6% |

## Pre-declared comparisons, Kaihin-Makuhari (two-sided, Holm over the 8 within each subset)

Significant = Holm-adjusted p < 0.05 for both the paired t-test and Wilcoxon. Primary: peak days. All and non-peak days are for reference.

| days | A | B | MAE A | MAE B | delta | p t | p t (Holm) | p Wilcoxon | p W (Holm) | days A better | significant |
|---|---|---|---|---|---|---|---|---|---|---|---|
| peak days (hourly) (29) | count+polarity [7d] | count [7d] | 866.3 | 876.2 | -1.1% | 0.689 | 1.000 | 0.284 | 1.000 | 19/29 | no |
| peak days (hourly) (29) | count+emotion8 [7d] | count [7d] | 863.8 | 876.2 | -1.4% | 0.577 | 1.000 | 0.782 | 1.000 | 12/29 | no |
| peak days (hourly) (29) | count+both [7d] | count [7d] | 849.2 | 876.2 | -3.1% | 0.198 | 1.000 | 0.198 | 1.000 | 19/29 | no |
| peak days (hourly) (29) | count+polarity [1d] | count [1d] | 873.3 | 883.9 | -1.2% | 0.368 | 1.000 | 0.815 | 1.000 | 12/29 | no |
| peak days (hourly) (29) | count+emotion8 [1d] | count [1d] | 874.9 | 883.9 | -1.0% | 0.545 | 1.000 | 0.455 | 1.000 | 10/29 | no |
| peak days (hourly) (29) | count+both [1d] | count [1d] | 871.7 | 883.9 | -1.4% | 0.377 | 1.000 | 0.522 | 1.000 | 16/29 | no |
| peak days (hourly) (29) | count [7d] | baseline | 876.2 | 935.6 | -6.4% | 0.083 | 0.584 | 0.002 | 0.019 | 24/29 | no |
| peak days (hourly) (29) | count [1d] | baseline | 883.9 | 935.6 | -5.5% | 0.011 | 0.089 | 0.003 | 0.021 | 24/29 | no |
| all days (92) | count+polarity [7d] | count [7d] | 523.8 | 549.5 | -4.7% | 0.050 | 0.348 | 0.029 | 0.234 | 52/92 | no |
| all days (92) | count+emotion8 [7d] | count [7d] | 527.1 | 549.5 | -4.1% | 0.086 | 0.514 | 0.613 | 1.000 | 44/92 | no |
| all days (92) | count+both [7d] | count [7d] | 523.8 | 549.5 | -4.7% | 0.035 | 0.281 | 0.110 | 0.662 | 55/92 | no |
| all days (92) | count+polarity [1d] | count [1d] | 527.0 | 533.0 | -1.1% | 0.194 | 0.971 | 0.794 | 1.000 | 43/92 | no |
| all days (92) | count+emotion8 [1d] | count [1d] | 529.7 | 533.0 | -0.6% | 0.601 | 1.000 | 0.262 | 1.000 | 35/92 | no |
| all days (92) | count+both [1d] | count [1d] | 532.3 | 533.0 | -0.1% | 0.931 | 1.000 | 0.717 | 1.000 | 42/92 | no |
| all days (92) | count [7d] | baseline | 549.5 | 541.3 | +1.5% | 0.652 | 1.000 | 0.149 | 0.743 | 57/92 | no |
| all days (92) | count [1d] | baseline | 533.0 | 541.3 | -1.5% | 0.474 | 1.000 | 0.057 | 0.402 | 58/92 | no |
| non-peak days (hourly) (63) | count+polarity [7d] | count [7d] | 366.1 | 399.2 | -8.3% | 0.034 | 0.271 | 0.093 | 0.748 | 33/63 | no |
| non-peak days (hourly) (63) | count+emotion8 [7d] | count [7d] | 372.1 | 399.2 | -6.8% | 0.096 | 0.574 | 0.355 | 1.000 | 32/63 | no |
| non-peak days (hourly) (63) | count+both [7d] | count [7d] | 373.9 | 399.2 | -6.3% | 0.097 | 0.574 | 0.363 | 1.000 | 36/63 | no |
| non-peak days (hourly) (63) | count+polarity [1d] | count [1d] | 367.6 | 371.4 | -1.0% | 0.348 | 1.000 | 0.551 | 1.000 | 31/63 | no |
| non-peak days (hourly) (63) | count+emotion8 [1d] | count [1d] | 370.7 | 371.4 | -0.2% | 0.913 | 1.000 | 0.415 | 1.000 | 25/63 | no |
| non-peak days (hourly) (63) | count+both [1d] | count [1d] | 376.1 | 371.4 | +1.2% | 0.634 | 1.000 | 0.385 | 1.000 | 26/63 | no |
| non-peak days (hourly) (63) | count [7d] | baseline | 399.2 | 359.7 | +11.0% | 0.065 | 0.452 | 0.561 | 1.000 | 33/63 | no |
| non-peak days (hourly) (63) | count [1d] | baseline | 371.4 | 359.7 | +3.3% | 0.397 | 1.000 | 0.984 | 1.000 | 34/63 | no |
