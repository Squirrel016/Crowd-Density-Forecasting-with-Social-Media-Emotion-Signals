# v5 same-day tweet features vs v4 rolling-24h — Kaihin-Makuhari, scheme A_all

Same model, seeds (10), epochs (50), walk-forward folds (test Aug/Sep/Oct) as v4; only the prediction horizon differs. 24 h = Event Model v4/A_all. Δ vs `off`; one-sided paired t-test over seeds; **bold** = p < 0.05. Event day = daily peak ≥ p80 (as in v4).

## all days

| features | off MAE | volume | polarity | emotion8 | both |
|---|---|---|---|---|---|
| 1 h same-day | 304 | +7.9% (p=0.997) | +9.6% (p=0.998) | +16.0% (p=1.000) | +13.9% (p=1.000) |
| 1 h rolling-24h (v4) | 304 | n/a | +1.3% (p=0.732) | +4.3% (p=0.951) | +4.9% (p=0.995) |
| 3 h same-day | 501 | +4.2% (p=0.995) | +7.2% (p=1.000) | +6.8% (p=0.999) | +9.3% (p=1.000) |
| 3 h rolling-24h (v4) | 501 | n/a | +1.7% (p=0.826) | +2.0% (p=0.839) | +1.2% (p=0.844) |

## event days

| features | off MAE | volume | polarity | emotion8 | both |
|---|---|---|---|---|---|
| 1 h same-day | 493 | +8.2% (p=0.991) | +10.3% (p=0.989) | +15.4% (p=1.000) | +15.4% (p=1.000) |
| 1 h rolling-24h (v4) | 493 | n/a | +2.6% (p=0.848) | +1.5% (p=0.724) | +5.0% (p=0.968) |
| 3 h same-day | 846 | +6.8% (p=0.987) | +10.0% (p=0.998) | +11.1% (p=0.998) | +14.7% (p=1.000) |
| 3 h rolling-24h (v4) | 846 | n/a | +3.9% (p=0.875) | +3.0% (p=0.764) | +3.1% (p=0.767) |

## normal days

| features | off MAE | volume | polarity | emotion8 | both |
|---|---|---|---|---|---|
| 1 h same-day | 255 | +8.0% (p=0.980) | +9.6% (p=0.994) | +16.6% (p=1.000) | +13.4% (p=1.000) |
| 1 h rolling-24h (v4) | 255 | n/a | +0.8% (p=0.622) | +6.1% (p=0.922) | +5.2% (p=0.931) |
| 3 h same-day | 411 | +2.9% (p=0.960) | +6.0% (p=0.997) | +4.7% (p=0.982) | +6.6% (p=0.998) |
| 3 h rolling-24h (v4) | 411 | n/a | +0.8% (p=0.642) | +1.6% (p=0.776) | +0.5% (p=0.643) |

## evening 17-23h, event days

| features | off MAE | volume | polarity | emotion8 | both |
|---|---|---|---|---|---|
| 1 h same-day | 853 | +6.0% (p=0.998) | +6.4% (p=0.992) | +11.2% (p=0.999) | +15.6% (p=1.000) |
| 1 h rolling-24h (v4) | 853 | n/a | +1.3% (p=0.691) | +6.2% (p=0.977) | +4.4% (p=0.963) |
| 3 h same-day | 1307 | +10.1% (p=0.999) | +14.0% (p=1.000) | +12.6% (p=1.000) | +20.1% (p=1.000) |
| 3 h rolling-24h (v4) | 1307 | n/a | +6.5% (p=0.964) | +5.3% (p=0.964) | +8.3% (p=0.987) |

## evening 17-23h, all days

| features | off MAE | volume | polarity | emotion8 | both |
|---|---|---|---|---|---|
| 1 h same-day | 436 | +6.0% (p=0.997) | +4.9% (p=0.991) | +11.2% (p=0.999) | +10.6% (p=1.000) |
| 1 h rolling-24h (v4) | 436 | n/a | -1.8% (p=0.110) | +5.5% (p=0.935) | +2.0% (p=0.769) |
| 3 h same-day | 660 | +5.8% (p=0.998) | +7.9% (p=0.996) | +8.5% (p=1.000) | +11.9% (p=1.000) |
| 3 h rolling-24h (v4) | 660 | n/a | +2.7% (p=0.941) | +4.8% (p=0.973) | +3.1% (p=0.941) |
