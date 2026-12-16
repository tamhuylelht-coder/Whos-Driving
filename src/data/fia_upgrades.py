"""Turn the FIA 'Car Presentation Submissions' PDFs (2024+) into a part-level upgrade table.

Usage:  python -m src.data.fia_upgrades

Each PDF has one page per team: either 'No updates submitted for this event.' or a table with
  No. | Updated Component | Primary reason for update | Geometric differences | Description
Output:
  data/processed/fia_upgrades.parquet       one row per upgraded component per team per event
      season, event, team, team_raw, item_no, component, component_group, primary_reason,
      reason_type (performance / circuit_specific / reliability), reason_detail (local_load, drag,
      cooling, flow_conditioning, balance, ...), geometric_difference, description, published_utc, source_pdf,
      parse_method (positions / table_cells)
  data/processed/fia_upgrade_events.parquet one row per team per event (incl. 'no updates'):
      n_updates (empty when unknown) + counts per component_group, table_as_image (the table was
      pasted as a picture, so its updates are unknown), published_utc
"""
from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote

import pandas as pd
import pdfplumber

from .common import RAW, ROOT, setup_logging, write_parquet

PDFS = RAW / "fia" / "pdf"
OUT = ROOT / "data" / "processed"
log = setup_logging("fia_upgrades")

# Component -> group (first match wins). Groups are what the car part does, not how much it is worth:
# the effect on pace is estimated from the data later, not assumed here.
COMPONENT_GROUPS = [
    ("floor", r"floor|diffuser|plank|skid|edge wing|venturi|tunnel|fence"),
    ("front_wing", r"front wing|nose|fw\b|front flap"),
    ("rear_wing", r"rear wing|beam wing|drs|rw\b|endplate|end plate|brace wing"),
    ("front_corner", r"front corner|front brake|front suspension"),  # brake ducts + suspension fairings at the front wheel
    ("rear_corner", r"rear corner|rear brake|rear wheel"),
    ("sidepod_cooling", r"sidepod|side pod|cooling|coke|engine cover|louvre|louver|radiator|inlet|bodywork|top ?body"),
    ("suspension_aero", r"suspension|wishbone|push ?rod|pull ?rod|track rod|upright|fairing"),
    ("exhaust_tail", r"exhaust|tailpipe|tail\b|rv tail|rear tail|impact structure"),
    ("brakes", r"brake|drum|duct"),
    ("halo_mirror_minor", r"halo|mirror|winglet|bargeboard|cockpit|t-wing|monkey|camera|chassis|headrest|roll hoop"),
]
# 'Primary reason' is written '<type> - <detail>', e.g. 'Performance - Local Load',
# 'Circuit specific - Cooling Range', 'Reliability'. Both levels are kept.
REASON_TYPES = [("performance", r"^performance"), ("circuit_specific", r"^circuit"), ("reliability", r"^reliab")]
REASON_DETAILS = [
    ("local_load", r"load|downforce"),
    ("drag", r"drag"),
    ("cooling", r"cooling"),
    ("flow_conditioning", r"flow|conditioning|vortex"),
    ("balance", r"balance"),
    ("reliability", r"reliab|durab|safety|structural"),
]


def group(text: str, rules) -> str:
    t = (text or "").lower()
    for name, pattern in rules:
        if re.search(pattern, t):
            return name
    return "other"


def clean(s) -> str:
    s = re.sub(r"[–—�]", "-", s or "")  # en/em dashes (and their broken decodings)
    return re.sub(r"\s+", " ", s).strip()


def team_of(page_text: str) -> str:
    """The team heading is one of the first lines; other early lines are the title and (2026) dates."""
    lines = [clean(l) for l in page_text.splitlines() if l.strip()][:5]
    for l in lines:
        if group(l, TEAM_ALIASES) != "other":
            return l
    return ""


FIELDS = ["component", "primary_reason", "geometric_difference", "description"]
HEADERS = ["Updated", "Primary", "Geometric", "Brief"]  # first word of each column heading


def column_layout(page, words: list[dict]) -> tuple[list[float], float] | None:
    """Column boundaries from the table's vertical ruling lines: the cell edges of the main table
    cluster into 6 x-positions (No. | component | reason | geometric difference | description).
    Returns (starts of the 4 text columns, y below which the data rows begin), or None."""
    tables = page.find_tables()
    if not tables:
        return None
    main = max(tables, key=lambda t: (t.bbox[2] - t.bbox[0]) * (t.bbox[3] - t.bbox[1]))
    edges = sorted({round(c[0]) for c in main.cells} | {round(c[2]) for c in main.cells})
    clusters = [[edges[0]]]
    for e in edges[1:]:
        (clusters[-1] if e - clusters[-1][-1] <= 12 else clusters.append([e]) or clusters[-1]).append(e)
    if len(clusters) != 6:
        return None
    starts = [min(c) for c in clusters[1:5]]
    # Heading words sit at the top of the table; the same words can recur inside descriptions.
    heading = [w for w in words if w["text"] in HEADERS and w["top"] < main.bbox[1] + 25]
    # Data starts below the heading lines (incl. '(min 20, max 100 words)'), else at the table top.
    top = max(w["bottom"] for w in heading) + 12 if heading else main.bbox[1]
    return starts, top


def parse_words(words: list[dict], starts: list[float], top: float) -> list[dict]:
    """Assign every word to the column it sits under; a number left of the first column opens a
    new item. (pdfplumber's table extraction duplicates and shifts merged cells, so word positions
    are more reliable.)"""
    header_bottom = top
    body = [w for w in words if w["top"] > header_bottom]
    numbers = sorted((w for w in body if w["x0"] < starts[0] and re.fullmatch(r"\d{1,2}", w["text"])),
                     key=lambda w: w["top"])
    if not numbers:
        return []
    # Cells are vertically centred, so a cell's first line can sit above its row number:
    # each item owns the band between the midpoints to the neighbouring row numbers.
    mids = [(a["top"] + b["top"]) / 2 for a, b in zip(numbers, numbers[1:])]
    bands = list(zip([header_bottom] + mids, mids + [float("inf")]))
    items = [{"item_no": int(n["text"]), **{f: [] for f in FIELDS}} for n in numbers]
    for w in body:
        if w["x0"] < starts[0]:
            continue
        mid = (w["top"] + w["bottom"]) / 2
        k = next((i for i, (lo, hi) in enumerate(bands) if lo <= mid < hi), None)
        if k is None:
            continue
        col = max(i for i, s in enumerate(starts) if w["x0"] >= s)
        items[k][FIELDS[col]].append(w)
    for it in items:
        for f in FIELDS:
            it[f] = clean(" ".join(w["text"] for w in sorted(it[f], key=lambda w: (round(w["top"]), w["x0"]))))
    return items


def parse_table(table: list[list]) -> list[dict]:
    """Fallback for pages whose headings are images (e.g. Red Bull): read pdfplumber's table cells.
    A row starting with a number opens an item; later rows continue it; a cell's text goes to the
    field whose column it is nearest to, and duplicated merged-cell text is dropped."""
    items, cols = [], None
    for row in table:
        cells = [clean(c) for c in row]
        filled = [i for i, c in enumerate(cells) if c]
        if not filled:
            continue
        if re.fullmatch(r"\d{1,2}", cells[filled[0]]):
            cols = filled if cols is None or len(filled) >= 5 else cols
            items.append({"item_no": int(cells[filled[0]]), **{f: "" for f in FIELDS}})
            rest = filled[1:]
        elif items:
            rest = filled
        else:
            continue
        anchors = cols[1:5]
        for i in rest:
            f = FIELDS[min(range(len(anchors)), key=lambda j: abs(anchors[j] - i))]
            if cells[i] not in items[-1][f]:
                items[-1][f] = clean(f"{items[-1][f]} {cells[i]}")
    return items


def parse_pdf(path: Path) -> tuple[list[dict], list[dict]]:
    parts, teams = [], []
    last_team = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            if "FIA Formula One Media Delegate" in text and "Description" in text and "Title" in text:
                continue  # cover page
            team = team_of(text) or last_team  # a long table can continue on a page without heading
            if not team:
                continue
            if re.search(r"no updates submitted", text, re.I):
                teams.append({"team_raw": team, "n_updates": 0, "table_as_image": False})
                last_team = team
                continue
            words = page.extract_words()
            if not words:
                continue  # photo page of the parts
            layout = column_layout(page, words)
            if layout:
                items, method = parse_words(words, *layout), "positions"
            else:
                tables = sorted(page.extract_tables(), key=lambda t: -sum(len(r) for r in t))
                items, method = (parse_table(tables[0]) if tables else []), "table_cells"
            if not items:
                if team_of(text) and page.images:
                    # Heading is text but the table was pasted as a picture: updates exist, contents unknown.
                    teams.append({"team_raw": team, "n_updates": None, "table_as_image": True})
                    last_team = team
                continue
            for it in items:
                parts.append({"team_raw": team, **it, "parse_method": method})
            teams.append({"team_raw": team, "n_updates": len(items), "table_as_image": False})
            last_team = team
    return parts, teams


TEAM_ALIASES = [  # raw page heading -> canonical team id
    ("red_bull", r"red bull racing|oracle red bull|\brbr\b"), ("racing_bulls", r"racing bulls|visa cash app|\brb\b|alphatauri"),
    ("mercedes", r"mercedes"), ("ferrari", r"ferrari"), ("mclaren", r"mclaren"), ("aston_martin", r"aston martin"),
    ("alpine", r"alpine"), ("williams", r"williams"), ("haas", r"haas"), ("sauber", r"sauber|stake|kick"),
    ("audi", r"\baudi\b"), ("cadillac", r"cadillac"),  # \b: 'Saudi' must not match Audi
]


def team_id(raw: str) -> str:
    return group(raw, TEAM_ALIASES) if raw else "unknown"


def main() -> None:
    idx = pd.read_parquet(RAW / "fia" / "documents_index.parquet")
    idx = idx[idx.title.str.contains("Car Presentation Submissions", case=False)].copy()
    idx["file"] = idx.url.map(lambda u: unquote(u.rsplit("/", 1)[-1]))
    all_parts, all_teams = [], []
    for r in idx.itertuples():
        path = PDFS / str(r.season) / r.event / re.sub(r'[<>:"/\\|?*]', "_", r.file)
        if not path.exists():
            log.warning("%s %s: PDF not available (removed from fia.com)", r.season, r.event)
            continue
        parts, teams = parse_pdf(path)
        meta = {"season": r.season, "event": r.event, "published_utc": r.published_utc, "source_pdf": r.file}
        all_parts += [meta | p for p in parts]
        all_teams += [meta | t for t in teams]
        log.info("%s %s: %d teams, %d upgraded parts", r.season, r.event, len(teams), len(parts))
    parts = pd.DataFrame(all_parts)
    # A team-name heading repeated at the top of a continuation page can be read as a part.
    heading = parts.component.map(lambda c: group(c, TEAM_ALIASES) != "other") & (parts.primary_reason == "")
    parts = parts[~heading]
    parts.insert(2, "team", parts.team_raw.map(team_id))
    parts["component_group"] = parts.component.map(lambda c: group(c, COMPONENT_GROUPS))
    parts["reason_type"] = parts.primary_reason.map(lambda c: group(c, REASON_TYPES))
    detail = parts.primary_reason.str.split("-", n=1).str[-1]  # the part after '<type> -'
    parts["reason_detail"] = detail.map(lambda c: group(c, REASON_DETAILS))
    teams = pd.DataFrame(all_teams)
    teams.insert(2, "team", teams.team_raw.map(team_id))
    counts = parts.pivot_table(index=["season", "event", "team"], columns="component_group",
                               values="item_no", aggfunc="count", fill_value=0).add_prefix("n_").reset_index()
    teams = teams.groupby(["season", "event", "team"], as_index=False).agg(
        team_raw=("team_raw", "first"), n_updates=("n_updates", lambda s: s.sum(min_count=1)),
        table_as_image=("table_as_image", "any"), published_utc=("published_utc", "first"))
    teams = teams.merge(counts, on=["season", "event", "team"], how="left").fillna(
        {c: 0 for c in counts.columns if c.startswith("n_")})
    write_parquet(parts, OUT / "fia_upgrades.parquet")
    write_parquet(teams, OUT / "fia_upgrade_events.parquet")
    log.info("done: %d parts, %d team-events", len(parts), len(teams))


if __name__ == "__main__":
    main()
