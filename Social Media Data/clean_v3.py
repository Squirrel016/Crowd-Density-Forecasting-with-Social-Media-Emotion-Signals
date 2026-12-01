"""
Clean the v3 tweet collection (Apify exports in data_v3/, collected 2026-12-01,
queries from make_apify_inputs.py, 2026-06-30 .. 2026-10-31 daily slices).

Steps per file (raw files are never modified):
  1. drop non-tweet items (e.g. {"noResults": true} placeholders)
  2. drop duplicate tweet ids (Makuhari A held ~5.3k duplicates)
  3. keep only tweets created in [2026-06-30 00:00, 2026-11-01 00:00) JST
     (~1% of results were recent Nov/Dec tweets outside every query window)
  4. add a boolean field "exactMatch": X's Japanese search matches the query
     word by word (新横浜駅 -> 新 / 横浜 / 駅 anywhere in the text), so only part of
     the results actually contain the keyword. exactMatch = NFKC-normalised text
     contains the exact keyword (for C batches: area name AND an event word).
     Rows are flagged, not dropped, so the unfiltered set stays available.

Output (same JSON structure, readable by Emotion Analyze Model/score_tweets.py):
  data_v3_clean/tweets_<station>_<scheme>.json
  data_v3_clean/cleaning_report.csv
"""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
RAW_DIR = HERE / "data_v3"
OUT_DIR = HERE / "data_v3_clean"
TS_FORMAT = "%a %b %d %H:%M:%S %z %Y"
START = pd.Timestamp("2026-06-30 00:00", tz="Asia/Tokyo")
END = pd.Timestamp("2026-11-01 00:00", tz="Asia/Tokyo")  # exclusive

EVENT = r"ライブ|公演|参戦|現地|開演|終演|物販|グッズ|遠征|試合|アリーナ|スタジアム|コンサート|ツアー"

# raw export name -> (output stem, expected query core, exact-match rule)
FILES: dict[str, tuple[str, str, list[str]]] = {
    "新横浜A.json": ("shinyokohama_A_station", "新横浜駅", [r"新横浜駅"]),
    "新横浜B.json": ("shinyokohama_B_venue", "(横浜アリーナ OR 横アリ OR 日産スタジアム OR 日産スタ)",
                     [r"横浜アリーナ|横アリ|日産スタジアム|日産スタ"]),
    "新横浜C.json": ("shinyokohama_C_event", "新横浜 (ライブ", [r"新横浜", EVENT]),
    "海浜幕張A.json": ("kaihinmakuhari_A_station", "海浜幕張駅", [r"海浜幕張駅"]),
    "海浜幕張B.json": ("kaihinmakuhari_B_venue", "(幕張メッセ OR ZOZOマリンスタジアム OR ZOZOマリン)",
                       [r"幕張メッセ|ZOZOマリン"]),
    "海浜幕張C.json": ("kaihinmakuhari_C_event", "海浜幕張 (ライブ", [r"海浜幕張", EVENT]),
}


def norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s or "").upper()


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    report = []
    for raw_name, (stem, query_core, rules) in FILES.items():
        items = json.loads((RAW_DIR / raw_name).read_text(encoding="utf-8"))
        n_raw = len(items)

        tweets = [x for x in items if x.get("type") == "tweet" and x.get("id") and x.get("createdAt")]
        n_nontweet = n_raw - len(tweets)

        # sanity: every tweet must come from the expected query (catches mixed-up exports)
        bad_terms = {x.get("searchTerm", "")[:40] for x in tweets
                     if not (x.get("searchTerm") or "").startswith(query_core)}
        if bad_terms:
            raise SystemExit(f"{raw_name}: unexpected searchTerm(s) {bad_terms} — file/name mismatch?")

        seen, uniq = set(), []
        for x in tweets:
            if x["id"] not in seen:
                seen.add(x["id"])
                uniq.append(x)
        n_dup = len(tweets) - len(uniq)

        kept = []
        patterns = [re.compile(norm(r)) for r in rules]
        for x in uniq:
            ts = pd.Timestamp(datetime.strptime(x["createdAt"], TS_FORMAT)).tz_convert("Asia/Tokyo")
            if not (START <= ts < END):
                continue
            text = norm(x.get("fullText") or x.get("text") or "")
            x["exactMatch"] = all(p.search(text) for p in patterns)
            kept.append(x)
        n_out = len(uniq) - len(kept)
        n_exact = sum(x["exactMatch"] for x in kept)

        out_path = OUT_DIR / f"tweets_{stem}.json"
        out_path.write_text(json.dumps(kept, ensure_ascii=False), encoding="utf-8")
        report.append({"raw_file": raw_name, "output": out_path.name, "raw_items": n_raw,
                       "non_tweet": n_nontweet, "duplicates": n_dup, "out_of_range": n_out,
                       "kept": len(kept), "exact_match": n_exact,
                       "exact_pct": round(100 * n_exact / max(len(kept), 1), 1)})
        print(f"{raw_name:16s} -> {out_path.name:38s} raw={n_raw:6d} nontweet={n_nontweet:2d} "
              f"dup={n_dup:5d} out_of_range={n_out:4d} kept={len(kept):6d} exact={n_exact:6d} "
              f"({report[-1]['exact_pct']}%)")

    pd.DataFrame(report).to_csv(OUT_DIR / "cleaning_report.csv", index=False, encoding="utf-8-sig")
    print(f"report -> {OUT_DIR / 'cleaning_report.csv'}")


if __name__ == "__main__":
    main()
