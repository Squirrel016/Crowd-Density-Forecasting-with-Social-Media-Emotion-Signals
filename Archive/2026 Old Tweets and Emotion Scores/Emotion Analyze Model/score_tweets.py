"""
Step 1 of the emotion pipeline: score every collected tweet with two
Japanese emotion models (run once, cache the result).

Models
------
M1  llm-book/bert-base-japanese-v3-wrime-sentiment
      -> sentiment polarity, we keep P(positive) as `positive_prob`
M2  patrickramos/bert-base-japanese-v2-wrime-fine-tune
      -> Plutchik 8-emotion intensity regression, 16 outputs
         (writer_* 8 + reader_* 8); we keep all 16 columns

Input
-----
Station tweet dumps collected via Apify (Social Media Data folder).

Output
------
Data/scores_<batch>.csv        per-batch checkpoint (resumable)
Data/<COMBINED_NAME>.csv       combined per-tweet emotion table

Usage
-----
python score_tweets.py             # full run
python score_tweets.py --limit 50  # smoke test on 50 tweets per station
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "Data"
TWEETS_DIR = PROJECT_DIR.parent / "Social Media Data"

# batch -> (cleaned tweet file, station_id matching new_data_processed.csv / station_mapping.csv)
# v3 collection (2026-06-30..10-31, collected 2026-12-01, cleaned by
# Social Media Data/clean_v3.py). Scheme letters: A station keyword,
# B venue names, C area name + event words. 8 = Shin-Yokohama, 11 = Kaihin-Makuhari.
STATION_FILES = {
    "shinyokohama_A": ("data_v3_clean/tweets_shinyokohama_A_station.json", 8),
    "shinyokohama_B": ("data_v3_clean/tweets_shinyokohama_B_venue.json", 8),
    "shinyokohama_C": ("data_v3_clean/tweets_shinyokohama_C_event.json", 8),
    "kaihinmakuhari_A": ("data_v3_clean/tweets_kaihinmakuhari_A_station.json", 11),
    "kaihinmakuhari_B": ("data_v3_clean/tweets_kaihinmakuhari_B_venue.json", 11),
    "kaihinmakuhari_C": ("data_v3_clean/tweets_kaihinmakuhari_C_event.json", 11),
}
# Combined output name; distinct per collection so earlier results are never overwritten.
COMBINED_NAME = "tweet_emotion_scores_v3"

# Previous runs, kept for reference:
#   2026-10 event stations (old dumps, up to 10-20) -> tweet_emotion_scores_event.csv
#     "shinyokohama": ("tweets_shinyokohama_station.json", 8),
#     "kaihinmakuhari": ("tweets_kaihinmakuhari_station.json", 11),

# Previous pilot stations (old Nov-Dec 2024 data) — kept for reference:
#   ikebukuro=0, nihonbashi=1, shibuya=2, shinjuku=3

SENTIMENT_MODEL = "llm-book/bert-base-japanese-v3-wrime-sentiment"
EMOTION_MODEL = "patrickramos/bert-base-japanese-v2-wrime-fine-tune"

TWITTER_TS_FORMAT = "%a %b %d %H:%M:%S %z %Y"
MAX_LENGTH = 128
BATCH_SIZE = 64

URL_RE = re.compile(r"https?://\S+")
MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
RT_PREFIX_RE = re.compile(r"^RT\s*:?\s*")
WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Light cleaning: drop URLs/mentions, keep emoji and hashtag words."""
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = RT_PREFIX_RE.sub(" ", text)
    text = text.replace("#", " ")
    return WHITESPACE_RE.sub(" ", text).strip()


def load_station_tweets(station: str, filename: str, station_id: int) -> pd.DataFrame:
    path = TWEETS_DIR / filename
    items = json.loads(path.read_text(encoding="utf-8"))
    df = pd.DataFrame(items).drop_duplicates(subset="id")

    text = df["fullText"] if "fullText" in df.columns else df["text"]
    text = text.fillna(df["text"] if "text" in df.columns else "").fillna("")

    created = pd.to_datetime(df["createdAt"], format=TWITTER_TS_FORMAT, utc=True)
    created_jst = created.dt.tz_convert("Asia/Tokyo")

    out = pd.DataFrame(
        {
            "station_name": station,
            "station_id": station_id,
            "tweet_id": df["id"].astype(str),
            "created_at_jst": created_jst,
            "date_jst": created_jst.dt.date,
            "hour_jst": created_jst.dt.hour,
            "text": text.astype(str),
            "like_count": df.get("likeCount"),
            "retweet_count": df.get("retweetCount"),
            "reply_count": df.get("replyCount"),
            "quote_count": df.get("quoteCount"),
            "view_count": df.get("viewCount"),
            # exact keyword hit flag added by Social Media Data/clean_v3.py (None for older dumps)
            "exact_match": df.get("exactMatch"),
        }
    )
    out["clean_text"] = out["text"].map(clean_text)
    return out.reset_index(drop=True)


class Scorer:
    """Wraps one HF sequence-classification model for batched inference."""

    def __init__(self, model_name: str, device: torch.device) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(device)
        self.model.eval()
        self.device = device
        self.id2label = self.model.config.id2label

    @torch.no_grad()
    def score(self, texts: list[str], desc: str) -> np.ndarray:
        """Return raw logits, shape (n_texts, num_labels)."""
        chunks: list[np.ndarray] = []
        n_batches = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE
        start = time.time()
        for b in range(n_batches):
            batch = texts[b * BATCH_SIZE : (b + 1) * BATCH_SIZE]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**enc).logits
            chunks.append(logits.cpu().numpy())
            if (b + 1) % 20 == 0 or b + 1 == n_batches:
                rate = ((b + 1) * BATCH_SIZE) / max(time.time() - start, 1e-6)
                print(
                    f"    {desc}: batch {b + 1}/{n_batches} ({rate:.0f} tweets/s)",
                    flush=True,
                )
        return np.concatenate(chunks, axis=0)


def score_station(
    df: pd.DataFrame,
    sentiment: Scorer,
    emotion: Scorer,
) -> pd.DataFrame:
    texts = df["clean_text"].tolist()
    valid = np.array([bool(t) for t in texts])
    valid_texts = [t for t in texts if t]
    print(f"  scoring {valid.sum()} tweets ({(~valid).sum()} empty after cleaning)")

    # M1: polarity -> P(positive)
    positive_idx = next(
        i for i, label in sentiment.id2label.items() if label.lower() == "positive"
    )
    logits = sentiment.score(valid_texts, "polarity")
    probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    positive_prob = np.full(len(df), np.nan)
    positive_prob[valid] = probs[:, positive_idx]
    df["positive_prob"] = positive_prob

    # M2: 8-emotion intensity (writer + reader, 16 outputs)
    logits = emotion.score(valid_texts, "8-emotion")
    for i in range(logits.shape[1]):
        col = emotion.id2label[i]
        values = np.full(len(df), np.nan)
        values[valid] = logits[:, i]
        df[col] = values

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Score tweets with WRIME models.")
    parser.add_argument(
        "--limit", type=int, default=None, help="Only score N tweets per station (smoke test)."
    )
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading models...")
    sentiment = Scorer(SENTIMENT_MODEL, device)
    emotion = Scorer(EMOTION_MODEL, device)

    frames: list[pd.DataFrame] = []
    for station, (filename, station_id) in STATION_FILES.items():
        suffix = f"_limit{args.limit}" if args.limit else ""
        checkpoint = DATA_DIR / f"scores_{station}{suffix}.csv"
        if checkpoint.exists():
            print(f"[{station}] checkpoint exists, loading {checkpoint.name}")
            frames.append(pd.read_csv(checkpoint))
            continue

        print(f"[{station}] loading {filename}")
        df = load_station_tweets(station, filename, station_id)
        if args.limit:
            df = df.head(args.limit).copy()
        print(f"[{station}] {len(df)} tweets")

        df = score_station(df, sentiment, emotion)
        df.to_csv(checkpoint, index=False, encoding="utf-8-sig")
        print(f"[{station}] saved {checkpoint.name}")
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    out_name = f"{COMBINED_NAME}{'_limit' + str(args.limit) if args.limit else ''}.csv"
    out_path = DATA_DIR / out_name
    combined.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"\nCombined {len(combined)} scored tweets -> {out_path}")
    print("\nPer-station counts:")
    print(combined["station_name"].value_counts().to_string())
    writer_cols = [c for c in combined.columns if c.startswith("writer_")]
    print("\npositive_prob mean by station:")
    print(combined.groupby("station_name")["positive_prob"].mean().round(3).to_string())
    print("\nwriter emotion means (all stations):")
    print(combined[writer_cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()
