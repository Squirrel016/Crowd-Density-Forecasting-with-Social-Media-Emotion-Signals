# November final check (run once) — calendar vs baseline

LightGBM residual, per-mode re-tuning; test 2026-11-01 .. 11-29; training labels <= 10-31 00:00; validation 10-17 .. 10-30. Pre-declared in README.md.

Safety checks:
- crowd table up to October identical to common.load_crowd()
- features of Jul-Oct rows unchanged
- October fold reproduced for baseline (max |diff| 1.8e-12)
- October fold reproduced for calendar (max |diff| 1.8e-12)
- October peak-day labels reproduced (7 station-days)

## Settings chosen

| mode | leaves | min data | lambda | trees | validation MAE | val MK |
|---|---|---|---|---|---|---|
| baseline | 7 | 60 | 5.0 | 75 | 335.7 | 337.4 |
| calendar | 31 | 20 | 0.0 | 78 | 315.8 | 312.5 |

## Kaihin-Makuhari, peak days (5 days)

| Mode | MAE (Δ vs baseline) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| baseline | 682.9 | 1174.6 | 16.80% | 0.8559 | +10.6% |
| calendar | 659.5 (-3.4%) | 1142.9 (-2.7%) | 15.98% | 0.8636 | +12.5% |

## Kaihin-Makuhari, all days (29 days)

| Mode | MAE (Δ vs baseline) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| baseline | 363.1 | 632.0 | 11.67% | 0.9462 | -0.4% |
| calendar | 315.5 (-13.1%) | 577.5 (-8.6%) | 10.55% | 0.9551 | +0.5% |

## Kaihin-Makuhari, non-peak days (24 days)

| Mode | MAE (Δ vs baseline) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| baseline | 296.5 | 441.9 | 10.60% | 0.9719 | -2.7% |
| calendar | 243.8 (-17.8%) | 361.7 (-18.1%) | 9.42% | 0.9811 | -2.1% |

## Shin-Yokohama, all days (29 days)

| Mode | MAE (Δ vs baseline) | RMSE (Δ) | MAPE | R² | daily-peak under |
|---|---|---|---|---|---|
| baseline | 397.7 | 799.4 | 5.32% | 0.9577 | +7.8% |
| calendar | 391.1 (-1.7%) | 781.1 (-2.3%) | 5.18% | 0.9596 | +7.2% |

## Calendar vs baseline, Kaihin-Makuhari (A − B; weekly-block bootstrap 95% CI; t / Wilcoxon for reference)

| days | MAE calendar | MAE baseline | diff [95% CI] | rel % [95% CI] | weeks | p t | p W | days calendar better |
|---|---|---|---|---|---|---|---|---|
| peak days (5) | 659.5 | 682.9 | -23.5 [-175.3, +51.0] | -3.4 [-15.0, +9.5] | 4 | 0.720 | 1.000 | 3/5 |
| all days (29) | 315.5 | 363.1 | -47.7 [-98.7, +5.4] | -13.1 [-23.5, +1.8] | 5 | 0.005 | 0.003 | 22/29 |
| non-peak days (24) | 243.8 | 296.5 | -52.7 [-88.8, -9.2] | -17.8 [-30.3, -3.5] | 4 | 0.002 | 0.001 | 19/24 |

## Kaihin-Makuhari peak days, one by one

| date | day | category | MAE baseline | MAE calendar | diff |
|---|---|---|---|---|---|
| 2026-11-01 | Sun | Messe public (no stadium) | 375.3 | 355.4 | -19.9 |
| 2026-11-07 | Sat | Messe public (no stadium) | 510.1 | 560.4 | +50.3 |
| 2026-11-14 | Sat | Messe public (no stadium) | 577.5 | 684.8 | +107.3 |
| 2026-11-15 | Sun | Messe public (no stadium) | 524.6 | 520.2 | -4.5 |
| 2026-11-22 | Sun | other baseball | 1427.0 | 1176.6 | -250.4 |

## Kaihin-Makuhari MAE by day category (no tests)

| category | days (peak) | baseline | calendar |
|---|---|---|---|
| Messe public (no stadium) | 14 (4) | 320.3 | 312.3 |
| Messe trade only | 4 (0) | 225.2 | 166.2 |
| no event | 9 (0) | 351.9 | 266.1 |
| other baseball | 2 (1) | 989.3 | 858.8 |
