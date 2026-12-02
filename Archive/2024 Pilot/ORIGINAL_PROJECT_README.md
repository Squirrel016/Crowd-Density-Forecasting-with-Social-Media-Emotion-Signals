# Crowd-Density Forecasting with Social-Media Emotion Signals

An end-to-end research pipeline that tests whether **Japanese social-media emotion**
improves short-term **crowd-density prediction** at Tokyo train stations. It couples an
LSTM forecaster with sentiment/emotion features extracted from ~34,000 tweets, and
evaluates the contribution through a controlled ablation study.

> **Status:** master's research, pilot phase complete. The pilot delivers a rigorous
> (and honest) negative result that motivates the next research direction — see
> [Results](#results).

---

## What this project demonstrates

- **End-to-end ML/NLP pipeline** — data collection → NLP inference → feature
  engineering → model fusion → multi-seed evaluation, each stage a standalone,
  cached, reproducible step.
- **Real-world data-engineering problem solving** — diagnosed and fixed three
  non-obvious data-collection failures (see [Data collection](#data-collection-highlights)).
- **Applied Japanese NLP** — deployed two pretrained BERT/WRIME models for
  Plutchik 8-emotion and sentiment-polarity scoring, with light domain-appropriate
  text cleaning.
- **Leakage-safe feature design & rigorous ablation** — emotion enters only the
  historical window (never the target hour); the "emotion-off" configuration is
  **byte-identical** to the baseline, so any metric change is attributable to
  emotion alone.
- **Honest scientific interpretation** — a null result is analyzed, explained, and
  turned into a testable next hypothesis rather than hidden.

---

## Problem

Crowd density at 4 Tokyo stations (Ikebukuro, Nihonbashi, Shibuya, Shinjuku) is
recorded hourly (Nov 14 – Dec 16, 2024). A 2-layer LSTM with a station embedding
predicts next-hour population from a 24-hour window. **Research question:** does
public social-media emotion carry predictive signal beyond the autoregressive +
temporal baseline?

## Pipeline

```
 Tweets (Apify)                 Crowd data (hourly, per station)
      │                                 │
      ▼                                 │
 [1] Emotion scoring                    │
     WRIME polarity + 8-emotion BERT    │
     → per-tweet scores (cached)        │
      │                                 │
      ▼                                 │
 [2] Feature aggregation                │
     (station, hour), causal 6h window  │
     → hourly emotion features          │
      │                                 │
      └───────────────┬─────────────────┘
                      ▼
 [3] Fusion model (CrowdLSTM + emotion)
     input-level concatenation, leakage-safe
                      ▼
 [4] Ablation: off / polarity / emotion8 / both
     10 seeds → mean ± std
```

## Data-collection highlights

Collecting hourly-resolved, location-relevant tweets from a general-purpose scraper
required solving three problems:

| Problem | Root cause | Fix |
|---|---|---|
| Tweets clustered in a 2-hour morning band, most hours empty | Scraper paginates newest-first from a UTC day boundary and stops at a ~500 depth; a high-volume keyword never reaches the rest of the day | Narrowed the keyword (`渋谷` → `渋谷駅`) so daily volume fits within the pagination depth → even 24-hour coverage |
| "Nihonbashi" data 22% contaminated | Tokyo 日本橋 and Osaka 日本橋 (Den Den Town) share identical kanji | Added exclusion terms to the query → contamination dropped to 0.1% |
| No hourly filtering available | Actor supports date-level filtering only | Collect full days, bucket to the exact hour client-side via each tweet's `createdAt` |

## Fusion architecture

Emotion is fused at the **input level**: each hour's emotion vector is concatenated to
that hour's population + time features and fed to the same LSTM.

```
per-hour input = [ population | time (sin/cos) | emotion features | station embedding ]
                                  → 2-layer LSTM (hidden 64)
                                  → last hidden state + target-hour time encoding
                                  → linear → next-hour prediction
```

**Ablation modes** (identical model, emotion toggled as input channels):

| Mode | Emotion features added | Input dim |
|---|---|---|
| `off` | none (= baseline) | 5 |
| `polarity` | P(positive) + volume + has-tweet | 8 |
| `emotion8` | 8 Plutchik emotions + volume + has-tweet | 15 |
| `both` | polarity + 8 emotions + volume + has-tweet | 16 |

## Results

Test-set MAE, mean over 10 seeds:

| Mode | MAE | RMSE | R² | vs. baseline |
|---|---|---|---|---|
| **off (baseline)** | **1089.7** | **1637.6** | **0.9919** | — |
| polarity | 1262.6 | 1988.5 | 0.9879 | +15.9% (worse) |
| emotion8 | 1178.0 | 1783.6 | 0.9903 | +8.1% (within noise) |
| both | 1369.1 | 2091.4 | 0.9866 | +25.6% (worse) |

**Finding:** at these commuter hubs, social-media emotion does **not** improve
next-hour prediction. Degradation scales with the number of emotion features — the
signature of features acting as noise, not of poor extraction.

**Interpretation:** (1) the baseline is near-ceiling (R² = 0.992) — crowd is dominated
by autoregression and time-of-day, leaving little residual; (2) limited training data
(~1.5k samples) + extra dimensions promote overfitting; (3) commuter-hub crowds are
routine-driven, not event/emotion-driven.

**Why this is useful:** the null result localizes *where* emotion should matter — at
event-driven venues (stadiums, concert halls) where crowds are less predictable — and
motivates the next phase: longer prediction horizons and evaluation stratified on
peak-load (extreme) hours, against a schedule/ticket-based baseline.

## Repository structure

```
Baseline Model/          Original LSTM baseline (control; frozen)
Emotion Analyze Model/   [1] tweet scoring + [2] feature aggregation
  score_tweets.py              WRIME polarity + 8-emotion inference
  build_emotion_features_event.py  causal 24h-rolling (station, hour) aggregation
  emotion_models_reference.md  thesis-oriented model documentation
Social Media Data/       Apify query configs (input_*.json) + collection script
preprocess_new_data.py   new_data/ -> new_data_processed.csv (+ station_mapping.csv)
make_event_subset.py     -> 2-station processed_data.csv per Event Model folder
Event Model 24h/         Mainline: 24h-ahead event-day eval (emotion vs off)
Event Model 24h filtered/  same, Shin-Yokohama tweets noise-filtered (best result)
Event Model 24h venue/     same, Shin-Yokohama re-collected on venue keyword
Event Model/             1h-ahead variant (exploratory; not the mainline)
Fusion Model/            Earlier emotion-fused LSTM + ablation runner
  dataset.py / model.py      leakage-safe fusion, configurable input dim
  train.py / eval_train.py   --emotion-mode {off,polarity,emotion8,both}
```

## Reproducing

Raw datasets are **not** included — they are large, replaceable, and (for tweets)
subject to platform ToS/privacy. The repo ships the code, the collection recipe,
and the small aggregated emotion-feature tables (`emotion_features.csv`, hourly
means, no tweet text), so the Event Models run once the crowd data is restored.

```bash
pip install -r "Baseline Model/requirements.txt"
```

**Crowd data (required to run anything).** Place the per-station-day CSVs under
`new_data/`, then regenerate the processed tables (both are git-ignored and
rebuilt by these two scripts):

```bash
python preprocess_new_data.py   # new_data/ -> new_data_processed.csv (+ station_mapping.csv)
python make_event_subset.py     # -> processed_data.csv in each Event Model folder
```

**Run the mainline experiment (24h-ahead, event-day, emotion vs no-emotion).**
`emotion_features.csv` is already in each folder, so this needs only the crowd
data above:

```bash
cd "Event Model 24h filtered" && python event_day_eval_sig.py
```

**Rebuild emotion features from scratch (optional).** Only needed to regenerate
`emotion_features.csv`; requires the raw tweet dumps (`Social Media Data/tweets_*.json`,
reproduced by running `input_*.json` on Apify's tweet-scraper):

```bash
python "Emotion Analyze Model/score_tweets.py"
python "Emotion Analyze Model/build_emotion_features_event.py"
```

## Tech stack

Python · PyTorch (LSTM) · Hugging Face Transformers (Japanese BERT / WRIME) ·
scikit-learn · pandas / NumPy · matplotlib · Apify (data collection)

---

*Pretrained emotion models: `llm-book/bert-base-japanese-v3-wrime-sentiment`
(polarity) and `patrickramos/bert-base-japanese-v2-wrime-fine-tune` (8-emotion),
both fine-tuned on the WRIME Japanese social-media emotion corpus.*
