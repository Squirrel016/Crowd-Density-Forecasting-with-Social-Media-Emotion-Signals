from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset

from scaling import transform_population
from time_encoding import TIME_FEATURE_DIM, encode_time_features

WINDOW_SIZE = 24
# Predict PREDICTION_HORIZON hours AFTER the last window hour (1 = next hour).
# This folder uses 24: the whole input window is >=24h before the target, so the
# autoregressive baseline cannot "see" the upcoming event in the recent crowd,
# and pre-event social buzz becomes a genuine leading indicator.
PREDICTION_HORIZON = 3
RAW_FEATURE_COLS = ["population", "hour_of_day", "day_of_week"]
SEQ_BASE_FEATURE_DIM = 1 + TIME_FEATURE_DIM  # population + cyclic time features
TARGET_COL = "population"
DEFAULT_DATA_PATH = Path(__file__).parent / "processed_data.csv"
# Event-station emotion features (24h causal rolling), re-encoded to ids 0/1.
DEFAULT_EMOTION_FEATURES_PATH = Path(__file__).parent / "emotion_features.csv"

# Temporal split ratios (must sum to 1.0). Applied per station, earliest -> latest.
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Emotion feature groups (columns of emotion_features.csv). All already in [0,1].
POLARITY_COLS = ["emo_pos"]
EMOTION8_COLS = [
    "emo_joy",
    "emo_sadness",
    "emo_anticipation",
    "emo_surprise",
    "emo_anger",
    "emo_fear",
    "emo_disgust",
    "emo_trust",
]
# v5 same-day features (build_emotion_features_sameday.py): volumes are log-scaled by
# the July max and NOT clipped (may exceed 1); emotions are means over today's tweets.
COMMON_EMOTION_COLS = ["emo_vol_day", "emo_vol_3h", "emo_vol_1h", "emo_has"]
NEUTRAL_FILL = {"emo_pos": 0.5, "emo_vol_day": 0.0, "emo_vol_3h": 0.0, "emo_vol_1h": 0.0, "emo_has": 0.0}
EMOTION_MODES = ("off", "volume", "polarity", "emotion8", "both")


def emotion_cols_for_mode(mode: str) -> list[str]:
    if mode == "off":
        return []
    if mode == "volume":  # tweet counts only, no emotion content
        return COMMON_EMOTION_COLS
    if mode == "polarity":
        return POLARITY_COLS + COMMON_EMOTION_COLS
    if mode == "emotion8":
        return EMOTION8_COLS + COMMON_EMOTION_COLS
    if mode == "both":
        return POLARITY_COLS + EMOTION8_COLS + COMMON_EMOTION_COLS
    raise ValueError(f"Unknown emotion mode: {mode!r}; expected one of {EMOTION_MODES}")


def build_model_features(raw_features: np.ndarray) -> np.ndarray:
    """Convert raw CSV columns to model input: population + sin/cos time encodings."""
    population = raw_features[:, 0:1]
    time_enc = encode_time_features(raw_features[:, 1], raw_features[:, 2])
    return np.concatenate([population, time_enc], axis=1).astype(np.float32)


class CrowdDataset(Dataset):
    """
    Sliding-window dataset: past 24 hours -> next-hour population.

    Drops any window that contains is_fake rows (long-gap interpolation).

    With emotion_mode != "off", per-hour social-media emotion features are
    appended to each timestep of the input window. The target hour never
    receives emotion features (they are not known at prediction time), so
    current_time_enc stays time-only.
    """

    def __init__(
        self,
        csv_path: str | Path = DEFAULT_DATA_PATH,
        emotion_mode: str = "off",
        emotion_csv_path: str | Path = DEFAULT_EMOTION_FEATURES_PATH,
    ) -> None:
        self.emotion_mode = emotion_mode
        self.emotion_cols = emotion_cols_for_mode(emotion_mode)

        df = pd.read_csv(csv_path)
        df["datetime"] = pd.to_datetime(df["datetime"])

        emotion_df: pd.DataFrame | None = None
        if self.emotion_cols:
            emotion_df = pd.read_csv(emotion_csv_path)
            emotion_df["datetime"] = pd.to_datetime(emotion_df["datetime"])
            missing = [c for c in self.emotion_cols if c not in emotion_df.columns]
            if missing:
                raise ValueError(f"Emotion CSV lacks columns: {missing}")

        seq_list: list[np.ndarray] = []
        station_ids: list[int] = []
        current_time_enc: list[np.ndarray] = []
        target_hours: list[int] = []
        targets_list: list[float] = []
        datetimes_list: list[np.ndarray] = []
        was_missing_list: list[np.ndarray] = []
        n_unmatched_emotion = 0

        for _, station_df in df.groupby("station_name", sort=False):
            station_df = station_df.sort_values("datetime").reset_index(drop=True)
            raw_features = station_df[RAW_FEATURE_COLS].to_numpy(dtype=np.float32)
            seq_features = build_model_features(raw_features)
            station_id = int(station_df["station_name"].iloc[0])

            if emotion_df is not None:
                emo_st = (
                    emotion_df[emotion_df["station_id"] == station_id]
                    .set_index("datetime")[self.emotion_cols]
                )
                emo_aligned = emo_st.reindex(station_df["datetime"])
                n_unmatched_emotion += int(emo_aligned.isna().any(axis=1).sum())
                for col in self.emotion_cols:
                    emo_aligned[col] = emo_aligned[col].fillna(NEUTRAL_FILL.get(col, 0.0))
                seq_features = np.concatenate(
                    [seq_features, emo_aligned.to_numpy(dtype=np.float32)], axis=1
                )

            is_fake = station_df["is_fake"].to_numpy()
            was_missing = station_df["was_missing"].to_numpy()
            targets = station_df[TARGET_COL].to_numpy(dtype=np.float32)
            datetimes = station_df["datetime"].to_numpy()

            n_samples = len(station_df) - WINDOW_SIZE - (PREDICTION_HORIZON - 1)
            if n_samples <= 0:
                continue

            for start in range(n_samples):
                end = start + WINDOW_SIZE               # window is [start, end)
                target_idx = end + PREDICTION_HORIZON - 1  # H hours after last window hour
                span_slice = slice(start, target_idx + 1)  # window + lead-up + target

                if is_fake[span_slice].any():
                    continue

                seq_list.append(seq_features[start:end])
                station_ids.append(station_id)
                # Target-hour context is TIME ONLY (emotion at target hour is
                # unknown at prediction time -> excluding it prevents leakage).
                current_time_enc.append(seq_features[target_idx, 1 : 1 + TIME_FEATURE_DIM])
                target_hours.append(int(raw_features[target_idx, 1]))
                targets_list.append(targets[target_idx])
                datetimes_list.append(datetimes[span_slice])  # d[-1] = target datetime
                was_missing_list.append(was_missing[span_slice])

        if not seq_list:
            raise ValueError("No valid samples after filtering is_fake windows.")

        if emotion_df is not None and n_unmatched_emotion:
            print(
                f"Warning: {n_unmatched_emotion} crowd rows had no emotion slot; "
                f"filled with neutral values."
            )

        self._seq = np.stack(seq_list)
        self._station_ids = np.array(station_ids, dtype=np.int64)
        self._current_time_enc = np.stack(current_time_enc)
        self._target_hours = np.array(target_hours, dtype=np.int64)
        self._targets = np.array(targets_list, dtype=np.float32)
        self._datetimes = datetimes_list
        self._was_missing = was_missing_list
        self._target_datetimes = np.array([d[-1] for d in datetimes_list])
        self._population_scaler: MinMaxScaler | None = None
        self.seq_feature_dim = int(self._seq.shape[2])

    def set_population_scaler(self, scaler: MinMaxScaler) -> None:
        self._population_scaler = scaler

    def _scale_population(self, seq: np.ndarray, target: float) -> tuple[np.ndarray, float]:
        if self._population_scaler is None:
            raise RuntimeError(
                "Population scaler not set. Fit on train indices and call set_population_scaler()."
            )
        scaled_seq = seq.copy()
        scaled_seq[:, 0] = transform_population(seq[:, 0], self._population_scaler)
        scaled_target = float(transform_population(np.array([target]), self._population_scaler)[0])
        return scaled_seq, scaled_target

    def __len__(self) -> int:
        return len(self._targets)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        seq = self._seq[idx]
        target = float(self._targets[idx])
        seq, target = self._scale_population(seq, target)
        return (
            torch.from_numpy(seq),
            torch.tensor(self._station_ids[idx], dtype=torch.long),
            torch.from_numpy(self._current_time_enc[idx]),
            torch.tensor(target, dtype=torch.float32),
            torch.tensor(self._target_hours[idx], dtype=torch.long),
        )

    def get_datetimes(self, idx: int) -> np.ndarray:
        return self._datetimes[idx]

    def get_was_missing(self, idx: int) -> np.ndarray:
        return self._was_missing[idx]

    def get_station_id(self, idx: int) -> int:
        return int(self._station_ids[idx])

    def get_target_hour(self, idx: int) -> int:
        return int(self._target_hours[idx])

    def get_target_datetime(self, idx: int) -> np.datetime64:
        return self._target_datetimes[idx]


def temporal_split_indices(
    dataset: CrowdDataset,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
) -> tuple[list[int], list[int], list[int]]:
    """
    Split samples by time within each station: train -> val -> test (chronological).

    Default 70/15/15: train for fitting, val for model selection, test for final eval.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError(
            f"Split ratios must sum to 1.0, got "
            f"{train_ratio + val_ratio + test_ratio:.4f}"
        )

    train_indices: list[int] = []
    val_indices: list[int] = []
    test_indices: list[int] = []

    for sid in np.unique(dataset._station_ids):
        station_idx = np.where(dataset._station_ids == sid)[0]
        order = station_idx[np.argsort(dataset._target_datetimes[station_idx])]
        n = len(order)

        if n < 3:
            raise ValueError(
                f"Station {sid} has only {n} samples; need at least 3 for train/val/test."
            )

        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        train_end = max(1, min(train_end, n - 2))
        val_end = max(train_end + 1, min(val_end, n - 1))

        train_indices.extend(order[:train_end].tolist())
        val_indices.extend(order[train_end:val_end].tolist())
        test_indices.extend(order[val_end:].tolist())

    return train_indices, val_indices, test_indices


def create_dataloader(
    csv_path: str | Path = DEFAULT_DATA_PATH,
    batch_size: int = 32,
    shuffle: bool = True,
    emotion_mode: str = "off",
) -> DataLoader:
    dataset = CrowdDataset(csv_path, emotion_mode=emotion_mode)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
