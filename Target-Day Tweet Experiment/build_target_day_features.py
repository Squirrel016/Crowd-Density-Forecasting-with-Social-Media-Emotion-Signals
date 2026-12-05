"""
Target-day tweet features for Kaihin-Makuhari (scheme B, venue names), see README.md.

For a target hour T on day D (origin O = T - 24 h) and a window W (7 days or 1 day), the
features summarise the tweets that NAME day D and were posted in [O - W, O):
  tw<W>_n        number of such tweets (0 if none)
  tw<W>_pos      mean positive_prob                      (NaN if none)
  tw<W>_<emo>    mean of writer_<emo> clipped to [0, 3] / 3 (NaN if none), 8 emotions
Shin-Yokohama rows are NaN (no tweet data in this experiment).

Reads (read-only): the scheme-B score file in Archive and the crowd row grid via
Baseline Model/common.py. Writes: Data/target_day_features.csv (numbers only, no text).

  python build_target_day_features.py
"""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.dont_write_bytecode = True                      # do not write __pycache__ into Baseline Model/
sys.path.insert(0, str(ROOT / "Baseline Model"))
from common import load_crowd  # noqa: E402
from features import HORIZON  # noqa: E402

SCORES = (ROOT / "Archive" / "2026 Old Tweets and Emotion Scores" / "Emotion Analyze Model" / "Data"
          / "scores_kaihinmakuhari_B.csv")
OUT = HERE / "Data" / "target_day_features.csv"
MK = 1                                              # Kaihin-Makuhari in Baseline Model/common.py
WINDOWS = {"7d": pd.Timedelta(days=7), "1d": pd.Timedelta(days=1)}
YEAR, MONTHS, MAX_AHEAD = 2026, range(6, 13), 60

WORD = re.compile(r"(明日(?!香|葉)|あした|明天|明朝|明晩|(?<![ぁ-ん])あす(?=[はのにもでからまで、。!！？?\s]))")
MD1 = re.compile(r"(?<!\d)(\d{1,2})月(\d{1,2})日")
MD2 = re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})(?![\d/])")
URL = re.compile(r"https?://\S+")
EMO = ["joy", "sadness", "anticipation", "surprise", "anger", "fear", "disgust", "trust"]
VALUES = ["pos", *EMO]


def named_days(text: str, posted_day: pd.Timestamp) -> dict:
    """Days a tweet points to (after its posting day): {day: 'word' | 'date'}."""
    out = {}
    if WORD.search(text):
        out[posted_day + pd.Timedelta(days=1)] = "word"
    for m in list(MD1.finditer(text)) + list(MD2.finditer(text)):
        mo, d = int(m.group(1)), int(m.group(2))
        if mo not in MONTHS:
            continue
        try:
            day = pd.Timestamp(YEAR, mo, d)
        except ValueError:
            continue
        if 1 <= (day - posted_day).days <= MAX_AHEAD:
            out.setdefault(day, "date")
    return out


def tweet_day_pairs() -> pd.DataFrame:
    """One row per (tweet, named day) after cleaning, with the tweet's scores."""
    s = pd.read_csv(SCORES)
    n_all = len(s)
    s = s[s["exact_match"].astype(bool)].copy()
    s["posted"] = pd.to_datetime(s["created_at_jst"], utc=True).dt.tz_convert("Asia/Tokyo").dt.tz_localize(None)
    s["text_n"] = s["text"].fillna("").map(lambda x: unicodedata.normalize("NFKC", x))
    s["pos"] = s["positive_prob"]
    for e in EMO:
        s[e] = s[f"writer_{e}"].clip(0.0, 3.0) / 3.0
    rows = []
    for r in s.itertuples():
        for day, how in named_days(r.text_n, r.posted.normalize()).items():
            rows.append({"tweet_id": r.tweet_id, "posted": r.posted, "day": day, "how": how,
                         "key": URL.sub("", r.text_n).strip()[:80], **{v: getattr(r, v) for v in VALUES}})
    p = pd.DataFrame(rows).sort_values(["posted", "tweet_id"])
    n_pairs = len(p)
    p = p.drop_duplicates(["key", "day"], keep="first").reset_index(drop=True)
    print(f"scheme B tweets: {n_all} | exact match: {len(s)} | (tweet, named day) pairs: {n_pairs} "
          f"| after duplicate-text removal: {len(p)} ({p['tweet_id'].nunique()} tweets)")
    print(f"  named by word (tomorrow): {(p['how'] == 'word').sum()} | by date: {(p['how'] == 'date').sum()}")
    return p


def hourly_features(pairs: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    out = grid[["station_id", "datetime"]].copy().reset_index(drop=True)
    cols = [f"tw{w}_{c}" for w in WINDOWS for c in ["n", *VALUES]]
    for c in cols:
        out[c] = np.nan
    by_day = {d: g.sort_values("posted") for d, g in pairs.groupby("day")}
    mk = out.index[out["station_id"] == MK]
    for w, width in WINDOWS.items():
        n = np.zeros(len(mk))
        vals = np.full((len(mk), len(VALUES)), np.nan)
        for i, ix in enumerate(mk):
            t = out.at[ix, "datetime"]
            origin = t - pd.Timedelta(hours=HORIZON)
            g = by_day.get(t.normalize())
            if g is None:
                continue
            sel = g[(g["posted"] >= origin - width) & (g["posted"] < origin)]
            if len(sel):
                assert sel["posted"].max() < origin       # strict 24 h rule
                n[i] = len(sel)
                vals[i] = sel[VALUES].mean().to_numpy()
        out.loc[mk, f"tw{w}_n"] = n
        out.loc[mk, [f"tw{w}_{v}" for v in VALUES]] = vals
    return out


def main():
    crowd = load_crowd()
    pairs = tweet_day_pairs()
    feats = hourly_features(pairs, crowd)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    feats.to_csv(OUT, index=False, encoding="utf-8-sig")

    mk = feats[feats["station_id"] == MK]
    print(f"\nwrote {OUT.relative_to(ROOT)}: {len(feats)} rows ({len(mk)} Kaihin-Makuhari hours)")
    for w in WINDOWS:
        n = mk[f"tw{w}_n"]
        daily = mk.assign(d=mk["datetime"].dt.date, h=mk["datetime"].dt.hour)
        at18 = daily[daily["h"] == 18][f"tw{w}_n"]
        print(f"  window {w}: hours with 0 tweets {(n == 0).mean():.1%} | median per hour {n.median():.0f} "
              f"| max {n.max():.0f} | at 18:00: median {at18.median():.0f}, days with 0: {(at18 == 0).sum()}")
    sy = feats[feats["station_id"] != MK].drop(columns=["station_id", "datetime"])
    assert sy.isna().all().all(), "Shin-Yokohama rows must stay empty"
    first = pairs["posted"].min()
    edge = first + WINDOWS["7d"] + pd.Timedelta(hours=HORIZON)
    print(f"  first tweet used: {first} -> 7-day windows of targets before {edge:%m-%d %H:%M} are incomplete")


if __name__ == "__main__":
    main()
