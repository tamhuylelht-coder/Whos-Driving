"""Index and download official FIA Formula 1 event documents (fia.com/documents).

Usage:  python -m src.data.fia_docs --years 2020-2026            index + download target PDFs
        python -m src.data.fia_docs --years 2020-2026 --index-only

Output:
  data/raw/fia/documents_index.parquet   EVERY document of every event: season, event, doc_no, title,
                                         category, url, published_local (CET/CEST), published_utc
  data/raw/fia/pdf/<season>/<event>/...  PDFs of the target categories:
      car_presentation  team upgrade declarations (component, reason, description) - per race
      power_unit        PU elements / gearbox / RNCs used per driver (fresh engine, penalties)
      tyres             Pirelli preview / tyre allocation notes
      stewards          decisions, infringements, offences, summons, penalties, reprimands
      scrutineering     scrutineering / technical delegate reports
      grid              starting grid documents (incl. penalties applied)
'published_utc' lets features use only documents published before a session starts.
"""
from __future__ import annotations

import argparse
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import unquote, urljoin

import pandas as pd
import requests

from .common import RAW, parse_years, setup_logging, write_parquet

BASE = "https://www.fia.com"
SEASONS_PAGE = f"{BASE}/documents/championships/fia-formula-one-world-championship-14"
OUT = RAW / "fia"
log = setup_logging("fia_docs")
http = requests.Session()
http.headers["User-Agent"] = "Mozilla/5.0 (DATA2010 student project; F1 research)"

CATEGORIES = [  # first match wins
    ("car_presentation", r"car presentation|car display"),
    ("power_unit", r"power unit|\bpu\b|gearbox|energy store|control electronics|ice\b|turbo|mgu|\brncs?\b"),
    ("tyres", r"pirelli|tyre|tire"),
    ("grid", r"starting grid|grid penalt"),
    ("stewards", r"decision|infringement|offence|summons|reprimand|penalt|stewards|protest|right of review|appeal"),
    ("scrutineering", r"scrutineering|technical delegate|parc ferm|homologation|post-race checks|checks on car"),
    ("classification", r"classification|lap analysis|lap chart|history chart|championship points|fastest laps|speed trap"),
    ("timing_procedure", r"timetable|schedule|procedure|event notes|track limits|race director|notes"),
]
TARGET = {"car_presentation", "power_unit", "grid", "tyres", "stewards", "scrutineering"}


def get(url: str) -> requests.Response:
    for attempt in range(6):
        try:
            r = http.get(url, timeout=120)
            if r.status_code == 200:
                time.sleep(1.0)  # be polite to fia.com
                return r
            log.warning("HTTP %s for %s", r.status_code, url)
            if r.status_code == 404:
                return r
        except requests.RequestException as e:
            log.warning("network error %s for %s", type(e).__name__, url)
        time.sleep(min(300, 10 * 2 ** attempt))
    raise RuntimeError(f"giving up: {url}")


def season_urls() -> dict[int, str]:
    html = get(SEASONS_PAGE).text
    out = {}
    for path, label in re.findall(r'<option value="(/documents/championships/fia-formula-one-world-championship-14[^"]*)">SEASON (\d{4})', html):
        out[int(label)] = urljoin(BASE, path)
    return out


def event_urls(season_url: str) -> list[str]:
    html = get(season_url).text
    return sorted(set(urljoin(BASE, p) for p in re.findall(r'<option value="([^"]+/event/[^"]+)"', html)))


DOC = re.compile(r'<a href="([^"]+\.pdf)"[^>]*>.*?field-name-title-field.*?<div class="field-item even">(.*?)</div>'
                 r'.*?date-display-single">([^<]+)</span>', re.S)


def category(title: str) -> str:
    t = title.lower()
    for name, pattern in CATEGORIES:
        if re.search(pattern, t):
            return name
    return "other"


def parse_event(season: int, url: str) -> list[dict]:
    html = get(url).text
    event = unquote(url.rsplit("/event/", 1)[-1])
    rows = []
    for href, title, published in DOC.findall(html):
        title = re.sub(r"\s+", " ", title).strip()
        m = re.match(r"Doc (\d+)\s*-\s*(.*)", title)
        rows.append({"season": season, "event": event, "doc_no": int(m.group(1)) if m else None,
                     "title": m.group(2) if m else title, "category": category(title),
                     "url": urljoin(BASE, href), "published_local": published.strip()})
    return rows


def build_index(years: list[int]) -> pd.DataFrame:
    seasons = season_urls()
    rows = []
    for y in years:
        if y not in seasons:
            log.warning("season %s not listed on fia.com", y)
            continue
        events = event_urls(seasons[y])
        log.info("%s: %d events", y, len(events))
        for ev in events:
            got = parse_event(y, ev)
            rows += got
            log.info("  %s: %d documents", unquote(ev.rsplit('/', 1)[-1]), len(got))
    df = pd.DataFrame(rows)
    # Times are shown as 'dd.mm.yy HH:MM CET' in Paris local time (CET or CEST).
    local = pd.to_datetime(df["published_local"], format="%d.%m.%y %H:%M", errors="coerce")
    df["published_utc"] = local.dt.tz_localize("Europe/Paris", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    path = OUT / "documents_index.parquet"
    if path.exists():  # keep seasons indexed in earlier runs
        old = pd.read_parquet(path)
        df = pd.concat([old[~old.season.isin(years)], df], ignore_index=True)
    write_parquet(df, path)
    log.info("index: %d documents, by category %s", len(df), df.category.value_counts().to_dict())
    return df


WORKERS = 6  # slow (~21 s) answers overlap; the request *rate* is set by _interval, not by this
PASSES = 3
# Adaptive pacing: fia.com rate-limits around an unknown request rate. Back off on each 429
# (interval x1.5, short pause) and creep faster after a clean streak, so the downloader settles
# just under the limit instead of alternating between bursts and long blocks.
_interval = 2.0      # seconds between request starts, shared by all workers
MIN_INTERVAL, MAX_INTERVAL = 1.0, 15.0
_lock = threading.Lock()
_next_start = 0.0
_strikes = 0         # consecutive 429s: the pause doubles from 60 s
_clean = 0           # requests since the last 429
_pause_until = 0.0   # end of the current rate-limit pause (monotonic clock)


def _throttle(pause: float = 0.0) -> None:
    """Space request starts _interval seconds apart across workers; pause > 0 holds everyone back."""
    global _next_start, _pause_until
    with _lock:
        now = time.monotonic()
        if pause:
            _pause_until = now + pause
            _next_start = max(_next_start, _pause_until)
            return
        wait = _next_start - now
        _next_start = max(now, _next_start) + _interval
    if wait > 0:
        time.sleep(wait)


def fetch_pdf(url: str, path) -> bool:
    """One attempt (plus waiting out rate limits). fia.com often answers a busy request with a
    404 after ~21 s even though the file exists (258 of 260 such files downloaded fine on a later retry),
    so a 404 is only final after PASSES attempts spread over separate passes. A 429 (too many
    requests) pauses every worker and retries the same file; it never counts as a failure."""
    network_errors = 0
    while True:  # a 429 is never a failure: wait it out and retry the same file
        _throttle()
        sent = time.monotonic()
        try:
            r = http.get(url, timeout=120)
        except requests.RequestException:
            network_errors += 1
            if network_errors >= 3:
                return False
            time.sleep(30)
            continue
        global _strikes, _clean, _interval
        if r.status_code == 429:
            with _lock:
                # A pause started after this request was sent covers it (in-flight requests of
                # other workers hit the same block): only the first 429 escalates.
                already_pausing = _pause_until > sent
                if not already_pausing:
                    _strikes += 1
                    _clean = 0
                    _interval = min(MAX_INTERVAL, _interval * 1.5)
                    delay = float(r.headers.get("Retry-After", 0) or 0) or min(1800, 60 * 2 ** (_strikes - 1))
            if not already_pausing:
                log.warning("fia.com rate limit (429): all workers pause %.0f s, then 1 request / %.1f s",
                            delay, _interval)
                _throttle(pause=delay)
            continue
        with _lock:
            _strikes = 0
            _clean += 1
            if _clean % 40 == 0 and _interval > MIN_INTERVAL:
                _interval = max(MIN_INTERVAL, _interval * 0.9)
                log.info("no rate limit for 40 requests: now 1 request / %.1f s", _interval)
        break
    if r.status_code != 200 or not r.content.startswith(b"%PDF"):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pdf.tmp")
    tmp.write_bytes(r.content)
    tmp.replace(path)
    return True


def pdf_paths(df: pd.DataFrame) -> pd.Series:
    """Local path of each document's PDF. Windows file names are case-insensitive, and fia.com
    sometimes publishes two documents whose names differ only in case ('Gearbox issue' and
    'Gearbox Issue'): such names get ' (1)', ' (2)' (ordered by URL) so neither overwrites the
    other. (These documents have no doc number to use instead.)"""
    name = df.url.map(lambda u: re.sub(r'[<>:"/\\|?*]', "_", unquote(u.rsplit("/", 1)[-1])))
    key = df.season.astype(str) + "/" + df.event + "/" + name.str.lower()
    clash = key.duplicated(keep=False)
    rank = df.url.groupby(key).rank(method="first").astype(int).astype(str)
    name = name.where(~clash, name.str[:-4] + " (" + rank + ").pdf")
    return pd.Series([OUT / "pdf" / str(s) / e / n for s, e, n in zip(df.season, df.event, name)], index=df.index)


def download(df: pd.DataFrame) -> None:
    order = ["car_presentation", "power_unit", "grid", "tyres", "stewards", "scrutineering"]
    todo = df[df.category.isin(TARGET)].copy()
    todo["_o"] = todo.category.map(order.index)
    todo = todo.sort_values(["_o", "season", "event", "doc_no"])
    # Paths come from the full index, so name clashes are detected even when df is a subset.
    paths = pdf_paths(pd.read_parquet(OUT / "documents_index.parquet")).set_axis(
        pd.read_parquet(OUT / "documents_index.parquet").url)
    jobs = [(u, paths[u]) for u in todo.url]
    for p in range(1, PASSES + 1):
        jobs = [(u, path) for u, path in jobs if not path.exists()]
        log.info("pass %d/%d: %d PDFs to fetch with %d workers", p, PASSES, len(jobs), WORKERS)
        failed = []
        with ThreadPoolExecutor(WORKERS) as pool:
            for i, ((u, path), ok) in enumerate(zip(jobs, pool.map(lambda j: fetch_pdf(*j), jobs)), 1):
                if not ok:
                    failed.append((u, path))
                if i % 200 == 0:
                    log.info("pass %d: %d/%d done, %d failed so far", p, i, len(jobs), len(failed))
        jobs = failed
        if not jobs:
            break
    # Still missing after every pass: really removed from fia.com (title + date stay in the index).
    pd.DataFrame({"url": [u for u, _ in jobs]}).to_csv(OUT / "missing_pdfs.csv", index=False)
    log.info("done: %d PDFs unavailable after %d passes (listed in data/raw/fia/missing_pdfs.csv)", len(jobs), PASSES)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", default="2020-2026")
    ap.add_argument("--index-only", action="store_true")
    ap.add_argument("--reuse-index", action="store_true", help="skip re-indexing if the index exists")
    args = ap.parse_args()
    path = OUT / "documents_index.parquet"
    idx = pd.read_parquet(path) if args.reuse_index and path.exists() else build_index(parse_years(args.years))
    if not args.index_only:
        download(idx)
