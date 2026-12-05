"""
Save a raw copy of every web page the event calendar relies on, with the access time, and check
that the CSVs collected on 2026-12-02 still match the live pages.

  - NPB and Makuhari Messe pages are fetched through fetch_makuhari_events.py's own parsers
    (same URLs, same parsing), so the re-parsed rows can be compared with the existing CSVs;
  - every source_url / source_url_2 of supplementary_events_2026.csv and
    zozo_marine_other_events_2026.csv, plus the venue calendars and site-policy pages.

Writes (git-ignored, local record only; the pages are the source sites' copyright):
  snapshots/<YYYY-MM-DD>/pages/NNNN_<slug>.<ext>   raw response bodies
  snapshots/<YYYY-MM-DD>/manifest.csv              url, file, fetched_at_jst, http_status, bytes, sha256, purpose
  snapshots/<YYYY-MM-DD>/compare.txt               re-parsed rows vs the 2026-12-02 CSVs
Does not modify any existing file. Polite: 1 s between requests.

  python snapshot_sources.py                full snapshot (NPB + Messe re-parse + all cited sources)
  python snapshot_sources.py --extra-only   only add cited source pages missing from today's snapshot
"""

from __future__ import annotations

import csv
import hashlib
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.dont_write_bytecode = True
import fetch_makuhari_events as fem  # noqa: E402

HERE = Path(__file__).resolve().parent
JST = timezone(timedelta(hours=9))
DELAY = 1.0
TODAY = datetime.now(JST).strftime("%Y-%m-%d")
OUT = HERE / "snapshots" / TODAY
PAGES = OUT / "pages"
FIXED = [
    ("https://npb.jp/", "NPB top page (copyright notice in footer)"),
    ("https://www.m-messe.co.jp/agreement/", "Makuhari Messe site policy"),
    ("https://www.marines.co.jp/stadium/schedule/", "ZOZO Marine stadium calendar"),
    *[(f"https://www.marines.co.jp/event/schedule/2026{m:02d}.html", "ZOZO Marine event calendar")
      for m in range(6, 12)],
    ("https://www.pref.chiba.lg.jp/cs-chiba/kouen/makuhari/", "Makuhari Seaside Park (prefecture) index"),
]
manifest: list[dict] = []


def save(url: str, purpose: str) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers=fem.UA)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            status, body, ctype = r.status, r.read(), r.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        status, body, ctype = e.code, e.read() or b"", e.headers.get("Content-Type", "") if e.headers else ""
    except urllib.error.URLError as e:
        status, body, ctype = -1, str(e.reason).encode(), "text/plain"
    fetched = datetime.now(JST).isoformat(timespec="seconds")
    ext = "pdf" if "pdf" in ctype else "html"
    slug = re.sub(r"[^A-Za-z0-9]+", "_", re.sub(r"^https?://", "", url)).strip("_")[:90]
    name = f"{len(manifest) + 1:04d}_{slug}.{ext}"
    (PAGES / name).write_bytes(body)
    manifest.append({"url": url, "file": f"pages/{name}", "fetched_at_jst": fetched, "http_status": status,
                     "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(), "purpose": purpose})
    time.sleep(DELAY)
    return status, body


def saving_get(url: str) -> str:
    """Drop-in for fem.get: same request, but the raw body is saved and logged."""
    purpose = "NPB schedule" if "npb.jp" in url else (
        "Makuhari Messe event detail" if "/event/detail/" in url else "Makuhari Messe event list")
    status, body = save(url, purpose)
    if status != 200:
        raise RuntimeError(f"{url}: HTTP {status}")
    return body.decode("utf-8", errors="replace")


def read_csv(name: str) -> list[dict]:
    return read_csv_path(HERE / name)


def read_csv_path(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compare(old: list[dict], new: list[dict], key: str | tuple, label: str) -> list[str]:
    k = (lambda r: tuple(r[c] for c in key)) if isinstance(key, tuple) else (lambda r: r[key])
    o = {k(r): {c: str(v) for c, v in r.items()} for r in old}
    n = {k(r): {c: str(v) for c, v in r.items()} for r in new}
    lines = [f"== {label}: 2026-12-02 CSV {len(o)} rows | live re-parse {len(n)} rows"]
    for x in sorted(set(o) - set(n)):
        lines.append(f"  only in CSV : {x} {o[x].get('title', o[x].get('raw', ''))[:60]}")
    for x in sorted(set(n) - set(o)):
        lines.append(f"  only live   : {x} {n[x].get('title', n[x].get('raw', ''))[:60]}")
    for x in sorted(set(o) & set(n)):
        diff = [c for c in o[x] if o[x][c] != n[x].get(c)]
        if diff:
            lines.append(f"  changed     : {x} fields {diff}")
            for c in diff:
                lines.append(f"      {c}: {o[x][c][:80]!r} -> {n[x].get(c, '')[:80]!r}")
    if len(lines) == 1:
        lines.append("  identical")
    return lines


def main():
    PAGES.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    extra_only = "--extra-only" in sys.argv     # add newly cited source pages to today's snapshot
    if extra_only:
        if (OUT / "manifest.csv").exists():
            manifest.extend(read_csv_path(OUT / "manifest.csv"))
    else:
        fem.get = saving_get
        zozo = fem.fetch_zozo()
        print(f"NPB: {len(zozo)} ZOZO rows ({time.time() - t0:.0f}s)", flush=True)
        messe = fem.fetch_messe()
        print(f"Messe: {len(messe)} events ({time.time() - t0:.0f}s)", flush=True)

    extra = list(FIXED)
    for name in ("supplementary_events_2026.csv", "zozo_marine_other_events_2026.csv",
                 "messe_halls_supplement_2026.csv"):
        for r in read_csv(name):
            for col in ("source_url", "source_url_2", "source"):
                for u in re.split(r"\s*;\s*", r.get(col) or ""):
                    if u.startswith("http"):
                        extra.append((u.replace(",html", ".html"), f"source of {name}"))
    seen = {m["url"] for m in manifest}
    for u, purpose in extra:
        if u not in seen:
            seen.add(u)
            status, _ = save(u, purpose)
            print(f"  {status} {u}", flush=True)

    with open(OUT / "manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    if extra_only:
        print(f"manifest now has {len(manifest)} pages ({time.time() - t0:.0f}s)")
        return
    report = [f"Snapshot {TODAY}: {len(manifest)} pages, "
              f"{sum(m['http_status'] != 200 for m in manifest)} not HTTP 200", ""]
    report += compare(read_csv("zozo_marine_games_2026.csv"), zozo, ("date", "start_time", "away"), "ZOZO games")
    report += [""] + compare(read_csv("makuhari_messe_events_2026.csv"), messe, "id", "Makuhari Messe events")
    (OUT / "compare.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"done in {time.time() - t0:.0f}s -> {OUT.relative_to(HERE)}")


if __name__ == "__main__":
    main()
