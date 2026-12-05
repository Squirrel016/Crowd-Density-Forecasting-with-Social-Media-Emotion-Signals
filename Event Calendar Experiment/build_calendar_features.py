"""
Calendar features for Kaihin-Makuhari (definitions in README.md).

Every feature describes the ORIGINAL schedule of day D of the target hour T (assumed published
before the forecast origin O = T - 24 h); stadium_rel_hour also uses the hour of T.
Shin-Yokohama rows are NaN (no calendar collected).

Reads (read-only): Event Calendar/zozo_marine_games_2026.csv, makuhari_messe_events_2026.csv,
messe_halls_supplement_2026.csv,
supplementary_events_2026.csv. Writes:
  Data/calendar_features.csv  hourly, both stations, 2026-07-01 00:00 .. 11-30 23:00
  Data/calendar_days.csv      one row per day (Kaihin-Makuhari), for auditing
  Data/coverage.md            coverage per fold period

  python build_calendar_features.py
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CAL = HERE.parent / "Event Calendar"
OUT = HERE / "Data"
DAY0, DAY1 = pd.Timestamp("2026-07-01"), pd.Timestamp("2026-11-30")
SY, MK = 0, 1
LONG_RUN_DAYS = 60                                   # listings spanning >= 60 days = permanent attraction
SUPP_TYPE = {"high_school_baseball": 2, "ob_baseball": 2, "fan_event": 2,
             "fireworks": 3, "music_festival": 3, "concert": 3}
RANK = {3: 0, 1: 1, 2: 2}                            # same day: big show > NPB game > other baseball
FEATURES = ["stadium_type", "stadium_rel_hour", "messe_public", "messe_trade",
            "messe_halls_public", "messe_halls_trade", "messe_music"]
PRESENCE = ["stadium_any", "messe_any"]
PERIODS = {"Jul (Aug-fold training)": ("2026-07-01", "2026-07-31"), "Aug (test)": ("2026-08-01", "2026-08-31"),
           "Sep (test)": ("2026-09-01", "2026-09-30"), "Oct (test)": ("2026-10-01", "2026-10-31"),
           "Nov 1-29 (final check)": ("2026-11-01", "2026-11-29")}


def clock(s) -> float:
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", str(s)) if isinstance(s, str) else None
    return int(m.group(1)) + int(m.group(2)) / 60 if m else np.nan


def halls(facility) -> set | None:
    """Exhibition halls 1-11 named in the facility field; None if the exhibition centre is named
    but no hall number can be read (unknown); empty set if no exhibition hall is used."""
    s = facility if isinstance(facility, str) else ""
    out = set()
    for a, b in re.findall(r"展示ホール\s*(\d+)\s*(?:[〜～~\-－]\s*(\d+))?", s):
        out |= set(range(int(a), int(b or a) + 1))
    for grp in re.findall(r"展示ホール\s*([\d,，・]+)", s):
        out |= {int(x) for x in re.split(r"[,，・]", grp) if x}
    out = {h for h in out if 1 <= h <= 11}
    if not out and "国際展示場" in s:
        return None
    return out


def hall_count(sub: pd.DataFrame) -> float:
    if any(h is None for h in sub["halls"]):
        return np.nan
    return float(len(set().union(*sub["halls"]))) if len(sub) else 0.0


def load():
    z = pd.read_csv(CAL / "zozo_marine_games_2026.csv", encoding="utf-8-sig", parse_dates=["date"])
    s = pd.read_csv(CAL / "supplementary_events_2026.csv", encoding="utf-8-sig", parse_dates=["start_date", "end_date"])
    m = pd.read_csv(CAL / "makuhari_messe_events_2026.csv", encoding="utf-8-sig", parse_dates=["start_date", "end_date"])
    unknown = set(s["category"]) - set(SUPP_TYPE)
    if unknown:
        raise SystemExit(f"supplementary categories without a type: {unknown}")
    dropped = m[(m["end_date"] - m["start_date"]).dt.days >= LONG_RUN_DAYS]
    m = m[(m["end_date"] - m["start_date"]).dt.days < LONG_RUN_DAYS].copy()
    m["public"] = m["audience"].fillna("").str.contains("一般")
    m["halls"] = m["facility"].map(halls)
    # rule B (2026-12-04): if the Messe page gives no hall numbers, use the organizer's official page
    # linked from it (messe_halls_supplement_2026.csv); still unknown -> None
    sup = pd.read_csv(CAL / "messe_halls_supplement_2026.csv", encoding="utf-8-sig", dtype={"id": str, "halls": str})
    for r in sup.itertuples():
        ix = m.index[(m["id"].astype(str) == r.id) & m["halls"].isna()]
        if isinstance(r.halls, str) and r.halls.strip():
            a, _, b = r.halls.partition("-")
            for i in ix:
                m.at[i, "halls"] = set(range(int(a), int(b or a) + 1))
            print(f"  halls from organizer page: id {r.id} {r.title[:20]} -> {r.halls}")
    still = m[m["halls"].isna()]
    print("Messe listings with hall numbers still unknown:", list(zip(still["id"], still["title"].str[:25])))
    print("Messe listings dropped as permanent attractions:", dropped["title"].tolist())
    return z, s, m


def day_table(z, s, m) -> pd.DataFrame:
    rows = []
    for d in pd.date_range(DAY0, DAY1):
        ev = [(1, clock(r.start_time), f"NPB {r.home}-{r.away}") for r in z[z["date"] == d].itertuples()]
        ev += [(SUPP_TYPE[r.category], clock(r.start_time), r.event_id)
               for r in s[(s["start_date"] <= d) & (s["end_date"] >= d)].itertuples()]
        stype = min((e[0] for e in ev), key=RANK.get) if ev else 0
        starts = [e[1] for e in ev if not np.isnan(e[1])]
        on = m[(m["start_date"] <= d) & (m["end_date"] >= d)]
        rows.append({"date": d, "stadium_type": stype, "stadium_start": min(starts) if starts else np.nan,
                     "stadium_events": "; ".join(e[2] for e in ev),
                     "messe_public": int(on["public"].any()), "messe_trade": int((~on["public"]).any()),
                     "messe_halls_public": hall_count(on[on["public"]]),
                     "messe_halls_trade": hall_count(on[~on["public"]]),
                     "messe_music": int((on["category"] == "音楽イベント").any()),
                     "stadium_any": int(stype > 0), "messe_any": int(len(on) > 0),
                     "messe_listings": len(on), "messe_ids": " ".join(on["id"].astype(str))})
        if len(ev) > 1:
            print(f"  {d:%m-%d}: {len(ev)} stadium/park events -> type {stype}: {[e[2] for e in ev]}")
    return pd.DataFrame(rows)


def hourly(days: pd.DataFrame) -> pd.DataFrame:
    hours = pd.date_range(DAY0, DAY1 + pd.Timedelta(hours=23), freq="h")
    g = pd.DataFrame([(sid, t) for sid in (SY, MK) for t in hours], columns=["station_id", "datetime"])
    g["date"] = g["datetime"].dt.normalize()
    g = g.merge(days, on="date", how="left")
    g["stadium_rel_hour"] = g["datetime"].dt.hour - g["stadium_start"]
    out = g[["station_id", "datetime", *FEATURES, *PRESENCE]].copy()
    cols = FEATURES + PRESENCE
    out[cols] = out[cols].astype(float)
    out.loc[out["station_id"] == SY, cols] = np.nan
    return out


def coverage(days: pd.DataFrame, s: pd.DataFrame, z: pd.DataFrame) -> str:
    stat = {}
    for name, (a, b) in PERIODS.items():
        d = days[(days["date"] >= a) & (days["date"] <= b)]
        sp = s[(s["start_date"] >= a) & (s["start_date"] <= b)]
        ev_days = d["stadium_type"] > 0
        stat[name] = {
            "days": len(d),
            "days with any event": f"{int((d.stadium_any | d.messe_any).sum())} ({(d.stadium_any | d.messe_any).mean():.0%})",
            "stadium_any = 1 (days)": int(d["stadium_any"].sum()),
            "messe_any = 1 (days)": int(d["messe_any"].sum()),
            "NPB game days (type 1)": int((d["stadium_type"] == 1).sum()),
            "  NPB games starting (independent)": int(((z["date"] >= a) & (z["date"] <= b)).sum()),
            "other-baseball days (type 2)": int((d["stadium_type"] == 2).sum()),
            "  other-baseball events starting": int(sp["category"].map(SUPP_TYPE).eq(2).sum()),
            "big-show days (type 3)": int((d["stadium_type"] == 3).sum()),
            "  big shows starting (independent)": int(sp["category"].map(SUPP_TYPE).eq(3).sum()),
            "stadium event days without start time": int((ev_days & d["stadium_start"].isna()).sum()),
            "messe_public = 1 (days)": int(d["messe_public"].sum()),
            "messe_trade = 1 (days)": int(d["messe_trade"].sum()),
            "messe_music = 1 (days)": int(d["messe_music"].sum()),
            "public halls unknown (days)": int(d["messe_halls_public"].isna().sum()),
            "trade halls unknown (days)": int(d["messe_halls_trade"].isna().sum()),
            "mean public halls on days > 0": round(float(d.loc[d.messe_halls_public > 0, "messe_halls_public"].mean()), 1),
            "mean trade halls on days > 0": round(float(d.loc[d.messe_halls_trade > 0, "messe_halls_trade"].mean()), 1),
        }
    t = pd.DataFrame(stat)
    lines = ["# Calendar feature coverage (Kaihin-Makuhari, by day)", "",
             "| item | " + " | ".join(t.columns) + " |", "|---" * (len(t.columns) + 1) + "|"]
    lines += [f"| {i} | " + " | ".join(str(v) for v in r) + " |" for i, r in t.iterrows()]
    return "\n".join(lines)


def main():
    z, s, m = load()
    days = day_table(z, s, m)
    feats = hourly(days)
    OUT.mkdir(parents=True, exist_ok=True)
    feats.to_csv(OUT / "calendar_features.csv", index=False, encoding="utf-8-sig")
    days.to_csv(OUT / "calendar_days.csv", index=False, encoding="utf-8-sig")
    cov = coverage(days, s, z)
    unknown = days[days["messe_halls_public"].isna() | days["messe_halls_trade"].isna()]
    nostart = days[(days["stadium_type"] > 0) & days["stadium_start"].isna()]
    cov += ("\n\nDays with unknown hall numbers: "
            + ", ".join(f"{d:%m-%d}" for d in unknown["date"])
            + "\n\nStadium/park event days without a start time: "
            + ", ".join(f"{r.date:%m-%d} ({r.stadium_events})" for r in nostart.itertuples()) + "\n")
    (OUT / "coverage.md").write_text(cov, encoding="utf-8")
    print(f"wrote {len(feats)} hourly rows and {len(days)} days to {OUT.name}/\n")
    print(cov)


if __name__ == "__main__":
    main()
