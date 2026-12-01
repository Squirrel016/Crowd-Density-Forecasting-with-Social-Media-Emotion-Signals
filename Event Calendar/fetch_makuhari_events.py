"""
Fetch the official event calendars of the venues next to Kaihin-Makuhari station.

Sources (official, public pages):
  - NPB schedule pages  https://npb.jp/games/2026/schedule_MM_detail.html
    -> every game at ZOZOマリン (Chiba Lotte Marines home games), incl. rain-outs (中止)
  - Makuhari Messe event calendar  https://www.m-messe.co.jp/event/?month=YYYYMM&page=N
    + each event's detail page (dates, opening hours, audience, facility)

Outputs (in this folder):
  zozo_marine_games_2026.csv   date, start_time, home, away, status (played / cancelled), raw
  makuhari_messe_events_2026.csv  id, category, title, start_date, end_date, hours, audience,
                                  facility, url

Usage: python fetch_makuhari_events.py            (Jun-Nov 2026, polite 0.3 s between requests)
Standard library only.
"""

from __future__ import annotations

import csv
import html
import re
import time
import urllib.request
from datetime import date
from pathlib import Path

HERE = Path(__file__).parent
YEAR = 2026
MONTHS = [6, 7, 8, 9, 10, 11]
UA = {"User-Agent": "Mozilla/5.0 (research script; event calendar)"}
DELAY = 0.3


def get(url: str) -> str:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        body = r.read().decode("utf-8", errors="replace")
    time.sleep(DELAY)
    return body


def text(fragment: str) -> str:
    fragment = re.sub(r"<(script|style)\b.*?</\1>", " ", fragment, flags=re.S | re.I)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", fragment))).strip()


# ---------------------------------------------------------------- NPB / ZOZO Marine
def fetch_zozo() -> list[dict]:
    rows = []
    for m in MONTHS:
        page = get(f"https://npb.jp/games/{YEAR}/schedule_{m:02d}_detail.html")
        current = None
        for tr in re.findall(r"<tr\b.*?</tr>", page, flags=re.S | re.I):
            t = text(tr)
            d = re.match(r"^(\d{1,2})/(\d{1,2})（.）\s*", t)
            if d:
                current = date(YEAR, int(d.group(1)), int(d.group(2)))
                t = t[d.end():]
            if "ZOZO" not in t or current is None:
                continue
            teams = re.match(r"^(\S+)\s+(?:\d+\s*-\s*\d+|中止|ノーゲーム|\S*)\s*(\S+)\s+ZOZO", t)
            start = re.search(r"ZOZOマリン\s+(\d{1,2}:\d{2})", t)
            rows.append({"date": current.isoformat(), "start_time": start.group(1) if start else "",
                         "home": teams.group(1) if teams else "", "away": teams.group(2) if teams else "",
                         "status": "cancelled" if "中止" in t or "ノーゲーム" in t else "played", "raw": t})
    return rows


# ---------------------------------------------------------------- Makuhari Messe
DATE_RE = re.compile(r"(\d{4})年(\d{1,2})月(\d{1,2})日")


def field(t: str, label: str, nexts: list[str]) -> str:
    i = t.find(label)
    if i < 0:
        return ""
    s = t[i + len(label):]
    ends = [s.find(n) for n in nexts if s.find(n) >= 0]
    return s[: min(ends) if ends else 200].strip()


def fetch_messe() -> list[dict]:
    ids: dict[str, str] = {}
    for m in MONTHS:
        for p in range(1, 15):
            page = get(f"https://www.m-messe.co.jp/event/?month={YEAR}{m:02d}&page={p}")
            found = re.findall(r'<a[^>]*href="/event/detail/(\d+)"[^>]*>(.*?)</a>', page, flags=re.S)
            new = [(i, a) for i, a in found if i not in ids]
            if not new:
                break
            for i, a in new:  # the list card text starts with the category label
                c = re.match(r"(展示会・見本市|音楽イベント|即売会|学会・会議|イベント|その他)", text(a))
                ids[i] = c.group(1) if c else ""
    rows = []
    for i, category in ids.items():
        page = get(f"https://www.m-messe.co.jp/event/detail/{i}")
        title = text(re.search(r"<title>(.*?)</title>", page, flags=re.S).group(1)).replace(" | 幕張メッセ", "")
        main = re.search(r"<main\b.*?</main>", page, flags=re.S | re.I)
        t = text(main.group(0) if main else page)
        period = field(t, "開催期間", ["開催時間"])
        # the first "date ～ date" (or single date) in the period field is the event span
        span = re.match(r"\s*(\d{4}年\d{1,2}月\d{1,2}日)(?:\s*\([^)]*\))?\s*(?:[～〜~]\s*(\d{4}年\d{1,2}月\d{1,2}日))?",
                        period)
        d0 = DATE_RE.search(span.group(1)) if span else None
        d1 = DATE_RE.search(span.group(2)) if span and span.group(2) else d0
        iso = lambda d: date(*map(int, d.groups())).isoformat() if d else ""
        rows.append({"id": i, "category": category, "title": title,
                     "start_date": iso(d0), "end_date": iso(d1),
                     "hours": field(t, "開催時間", ["対象者"]),
                     "audience": field(t, "対象者/入場料", ["利用施設"]),
                     "facility": field(t, "利用施設", ["主催者"]),
                     "period_raw": period, "url": f"https://www.m-messe.co.jp/event/detail/{i}"})
    return sorted(rows, key=lambda r: (r["start_date"], r["id"]))


def save(rows: list[dict], name: str) -> None:
    with open(HERE / name, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


def main() -> None:
    save(fetch_zozo(), "zozo_marine_games_2026.csv")
    save(fetch_messe(), "makuhari_messe_events_2026.csv")


if __name__ == "__main__":
    main()
