# Step 6, batch 1: corrected training boundary

Old: label time < first test hour. New: label time <= first test hour - 24 h.

- LSTM script with the old rule vs v4 (seed 42, 4416 rows): max |diff| 0.000000 people, mean 0.000000
- LightGBM / median with the old rule vs saved results, max |diff|: {'direct': 1.8189894035458565e-12, 'residual': 1.8189894035458565e-12, 'median': 0.0}

## Label guard

| fold | rule | first test origin | last training label | LSTM rows | LightGBM rows | LSTM unchanged | LightGBM unchanged |
|---|---|---|---|---|---|---|---|
| Aug | old | 2026-07-31 00:00:00 | 2026-07-31 23:00:00 | 1394 | 1488 | False | False |
| Aug | new | 2026-07-31 00:00:00 | 2026-07-31 00:00:00 | 1348 | 1442 | True | True |
| Sep | old | 2026-08-31 00:00:00 | 2026-08-31 23:00:00 | 2882 | 2976 | False | False |
| Sep | new | 2026-08-31 00:00:00 | 2026-08-31 00:00:00 | 2836 | 2930 | True | True |
| Oct | old | 2026-09-30 00:00:00 | 2026-09-30 23:00:00 | 4322 | 4416 | False | False |
| Oct | new | 2026-09-30 00:00:00 | 2026-09-30 00:00:00 | 4276 | 4370 | True | True |

## Kaihin-Makuhari, all days

| Mode | MAE (Δ vs old) | RMSE (Δ) | MAPE | R² |
|---|---|---|---|---|
| LSTM L0 old | 577.8 | 982.5 | 21.66% | 0.8893 |
| LSTM L0 new | 593.4 (+2.71%) | 1010.8 (+2.88%) | 22.86% | 0.8828 |
| LightGBM L1 direct old | 578.1 | 1067.3 | 18.14% | 0.8694 |
| LightGBM L1 direct new | 577.6 (-0.10%) | 1069.0 (+0.16%) | 18.09% | 0.8690 |
| LightGBM L1 residual old | 566.6 | 1049.5 | 17.86% | 0.8737 |
| LightGBM L1 residual new | 578.8 (+2.14%) | 1073.9 (+2.33%) | 18.64% | 0.8678 |
| historical median old | 553.7 | 1067.6 | 16.08% | 0.8693 |
| historical median new | 554.2 (+0.09%) | 1067.8 (+0.02%) | 16.17% | 0.8693 |

## Kaihin-Makuhari, peak days (hourly)

| Mode | MAE (Δ vs old) | RMSE (Δ) | MAPE | R² |
|---|---|---|---|---|
| LSTM L0 old | 815.7 | 1365.5 | 22.54% | 0.8410 |
| LSTM L0 new | 844.9 (+3.58%) | 1409.8 (+3.25%) | 23.08% | 0.8306 |
| LightGBM L1 direct old | 909.6 | 1552.3 | 20.58% | 0.7947 |
| LightGBM L1 direct new | 925.4 (+1.74%) | 1586.0 (+2.17%) | 20.63% | 0.7857 |
| LightGBM L1 residual old | 935.6 | 1574.6 | 21.14% | 0.7888 |
| LightGBM L1 residual new | 954.6 (+2.03%) | 1614.6 (+2.54%) | 21.84% | 0.7779 |
| historical median old | 967.0 | 1650.8 | 20.49% | 0.7678 |
| historical median new | 970.7 (+0.38%) | 1651.6 (+0.05%) | 20.65% | 0.7676 |

## Kaihin-Makuhari, non-peak days (hourly)

| Mode | MAE (Δ vs old) | RMSE (Δ) | MAPE | R² |
|---|---|---|---|---|
| LSTM L0 old | 468.3 | 741.6 | 21.26% | 0.9225 |
| LSTM L0 new | 477.7 (+2.01%) | 758.9 (+2.33%) | 22.76% | 0.9188 |
| LightGBM L1 direct old | 425.6 | 744.5 | 17.01% | 0.9220 |
| LightGBM L1 direct new | 417.5 (-1.91%) | 714.8 (-3.99%) | 16.92% | 0.9281 |
| LightGBM L1 residual old | 396.8 | 683.6 | 16.35% | 0.9343 |
| LightGBM L1 residual new | 405.8 (+2.26%) | 695.9 (+1.79%) | 17.17% | 0.9319 |
| historical median old | 363.4 | 640.3 | 14.05% | 0.9423 |
| historical median new | 362.4 (-0.27%) | 639.9 (-0.07%) | 14.10% | 0.9424 |

## Shin-Yokohama, all days

| Mode | MAE (Δ vs old) | RMSE (Δ) | MAPE | R² |
|---|---|---|---|---|
| LSTM L0 old | 717.2 | 1225.4 | 10.93% | 0.8987 |
| LSTM L0 new | 692.4 (-3.45%) | 1215.6 (-0.80%) | 10.55% | 0.9003 |
| LightGBM L1 direct old | 524.2 | 885.7 | 7.50% | 0.9471 |
| LightGBM L1 direct new | 523.1 (-0.21%) | 895.6 (+1.12%) | 7.41% | 0.9459 |
| LightGBM L1 residual old | 504.8 | 892.2 | 7.24% | 0.9463 |
| LightGBM L1 residual new | 503.0 (-0.37%) | 888.1 (-0.46%) | 7.23% | 0.9468 |
| historical median old | 611.9 | 1024.5 | 9.17% | 0.9292 |
| historical median new | 617.8 (+0.97%) | 1031.4 (+0.67%) | 9.23% | 0.9283 |

## Shin-Yokohama, peak days (hourly)

| Mode | MAE (Δ vs old) | RMSE (Δ) | MAPE | R² |
|---|---|---|---|---|
| LSTM L0 old | 886.9 | 1325.6 | 12.22% | 0.8799 |
| LSTM L0 new | 866.6 (-2.29%) | 1315.2 (-0.78%) | 11.89% | 0.8819 |
| LightGBM L1 direct old | 970.6 | 1426.2 | 11.91% | 0.8615 |
| LightGBM L1 direct new | 976.9 (+0.66%) | 1474.8 (+3.41%) | 12.03% | 0.8519 |
| LightGBM L1 residual old | 942.9 | 1399.1 | 11.69% | 0.8667 |
| LightGBM L1 residual new | 949.2 (+0.67%) | 1411.4 (+0.88%) | 11.82% | 0.8643 |
| historical median old | 914.1 | 1341.8 | 11.43% | 0.8774 |
| historical median new | 915.6 (+0.17%) | 1343.1 (+0.10%) | 11.45% | 0.8771 |

## Shin-Yokohama, non-peak days (hourly)

| Mode | MAE (Δ vs old) | RMSE (Δ) | MAPE | R² |
|---|---|---|---|---|
| LSTM L0 old | 705.3 | 1218.0 | 10.84% | 0.8999 |
| LSTM L0 new | 680.3 (-3.55%) | 1208.2 (-0.80%) | 10.46% | 0.9016 |
| LightGBM L1 direct old | 493.0 | 835.0 | 7.19% | 0.9530 |
| LightGBM L1 direct new | 491.4 (-0.33%) | 840.4 (+0.65%) | 7.09% | 0.9524 |
| LightGBM L1 residual old | 474.2 | 845.6 | 6.93% | 0.9518 |
| LightGBM L1 residual new | 471.8 (-0.51%) | 839.5 (-0.72%) | 6.91% | 0.9525 |
| historical median old | 590.8 | 998.6 | 9.01% | 0.9328 |
| historical median new | 597.0 (+1.06%) | 1006.0 (+0.74%) | 9.08% | 0.9318 |

## Day-level paired tests, new vs old (two-sided)

| station | days | model | MAE new | MAE old | delta | p (t) | p (Wilcoxon) | days new better |
|---|---|---|---|---|---|---|---|---|
| Kaihin-Makuhari | all (92) | LSTM L0 | 593.4 | 577.8 | +2.71% | 0.001 | 0.005 | 34/92 |
| Kaihin-Makuhari | all (92) | LightGBM L1 direct | 577.6 | 578.1 | -0.10% | 0.923 | 0.575 | 43/92 |
| Kaihin-Makuhari | all (92) | LightGBM L1 residual | 578.8 | 566.6 | +2.14% | 0.042 | 0.131 | 37/92 |
| Kaihin-Makuhari | all (92) | historical median | 554.2 | 553.7 | +0.09% | 0.634 | 0.604 | 29/92 |
| Kaihin-Makuhari | hourly peak (29) | LSTM L0 | 844.9 | 815.7 | +3.58% | 0.014 | 0.035 | 10/29 |
| Kaihin-Makuhari | hourly peak (29) | LightGBM L1 direct | 925.4 | 909.6 | +1.74% | 0.219 | 0.115 | 11/29 |
| Kaihin-Makuhari | hourly peak (29) | LightGBM L1 residual | 954.6 | 935.6 | +2.03% | 0.150 | 0.294 | 11/29 |
| Kaihin-Makuhari | hourly peak (29) | historical median | 970.7 | 967.0 | +0.38% | 0.089 | 0.078 | 5/29 |
| Shin-Yokohama | all (92) | LSTM L0 | 692.4 | 717.2 | -3.45% | 0.000 | 0.000 | 66/92 |
| Shin-Yokohama | all (92) | LightGBM L1 direct | 523.1 | 524.2 | -0.21% | 0.839 | 0.741 | 44/92 |
| Shin-Yokohama | all (92) | LightGBM L1 residual | 503.0 | 504.8 | -0.37% | 0.684 | 0.257 | 52/92 |
| Shin-Yokohama | all (92) | historical median | 617.8 | 611.9 | +0.97% | 0.000 | 0.000 | 8/92 |
| Shin-Yokohama | hourly peak (6) | LSTM L0 | 866.6 | 886.9 | -2.29% | 0.346 | 0.562 | 4/6 |
| Shin-Yokohama | hourly peak (6) | LightGBM L1 direct | 976.9 | 970.6 | +0.66% | 0.881 | 1.000 | 3/6 |
| Shin-Yokohama | hourly peak (6) | LightGBM L1 residual | 949.2 | 942.9 | +0.67% | 0.523 | 0.438 | 1/6 |
| Shin-Yokohama | hourly peak (6) | historical median | 915.6 | 914.1 | +0.17% | 0.331 | 0.500 | 0/6 |