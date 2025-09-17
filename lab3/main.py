"""Main ETL pipeline for Red Sea shipping risk analytics."""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from deepseek_enrichment import enrich_incidents, summarize_theater
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests import Response
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

try:  # pragma: no cover - optional accelerator
    import lxml  # type: ignore  # noqa: F401
except ImportError:  # pragma: no cover - optional accelerator
    BEAUTIFUL_SOUP_PARSER = "html.parser"
else:  # pragma: no cover - optional accelerator
    BEAUTIFUL_SOUP_PARSER = "lxml"

LOGGER = logging.getLogger(__name__)
GDELT_DOC_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
UKMTO_INCIDENT_URL = "https://www.ukmto.org/incident-reports"
REQUEST_TIMEOUT = 20
USER_AGENT = "RedSeaRiskETL/1.0"
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
ENRICHED_DIR = BASE_DIR / "data" / "enriched"
EXAMPLES_DIR = BASE_DIR / "examples"
REQUIRED_COLUMNS = [
    "dt",
    "lat",
    "lon",
    "source",
    "raw_text",
    "country",
    "grid_id",
]
FALLBACK_GRID = "R9999C9999"
FALLBACK_COUNTRY = "Unknown"
DECIMAL_RE = re.compile(r"-?\d+(?:\.\d+)?")
CARDINAL_RE = re.compile(
    r"(?P<value>-?\d+(?:\.\d+)?)[\s]*(?P<dir>[NSEW])",
    re.IGNORECASE,
)


def _ensure_directories() -> None:
    """Ensure project output directories exist."""

    for path in (RAW_DIR, ENRICHED_DIR, EXAMPLES_DIR):
        path.mkdir(parents=True, exist_ok=True)


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(requests.RequestException),
)
def _http_get(url: str, params: dict[str, Any] | None = None) -> Response:
    """Issue an HTTP GET with retry semantics."""

    headers = {"User-Agent": USER_AGENT}
    response = requests.get(
        url,
        params=params,
        headers=headers,
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return response


def _parse_gdelt_dt(value: str) -> datetime:
    """Parse a GDELT seendate string to a timezone-aware datetime."""

    try:
        dt = datetime.strptime(value, "%Y%m%d%H%M%S")
    except ValueError:
        return datetime.now(timezone.utc)
    return dt.replace(tzinfo=timezone.utc)


def _maybe_float(value: Any) -> float | None:
    """Convert a value to float when possible."""

    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result


def _grid_id(lat: float | None, lon: float | None, step: float = 0.5) -> str:
    """Bucket coordinates into R{row}C{col} bins."""

    if lat is None or lon is None:
        return FALLBACK_GRID
    try:
        if math.isnan(lat) or math.isnan(lon):
            return FALLBACK_GRID
    except TypeError:
        return FALLBACK_GRID
    row = int(math.floor((lat + 90.0) / step))
    col = int(math.floor((lon + 180.0) / step))
    return f"R{row:04d}C{col:04d}"


def _parse_latlon(text: str | None) -> tuple[float | None, float | None]:
    """Extract decimal degree coordinates from free text."""

    if not text:
        return (None, None)
    cardinals = CARDINAL_RE.findall(text)
    if len(cardinals) >= 2:
        lat_val = float(cardinals[0][0])
        if cardinals[0][1].upper() == "S":
            lat_val *= -1
        lon_val = float(cardinals[1][0])
        if cardinals[1][1].upper() == "W":
            lon_val *= -1
        return (lat_val, lon_val)
    decimals = DECIMAL_RE.findall(text)
    if len(decimals) >= 2:
        return (float(decimals[0]), float(decimals[1]))
    return (None, None)


def _parse_possible_dt(text: str) -> datetime:
    """Parse a wide range of datetime strings into UTC."""

    parsed = pd.to_datetime(text, utc=True, errors="coerce")
    if pd.isna(parsed):
        return datetime.now(timezone.utc)
    return parsed.to_pydatetime()


def extract_gdelt(
    hours: int = 6,
    bbox: list | None = None,
) -> pd.DataFrame:
    """Fetch recent GDELT documents covering the Red Sea theatre."""

    if hours <= 0:
        msg = "hours must be positive"
        raise ValueError(msg)
    params = {
        "query": "red sea shipping OR houthi OR maritime security",
        "mode": "artlist",
        "format": "json",
        "maxrecords": "250",
        "sort": "datedesc",
        "startdatetime": (
            datetime.now(timezone.utc) - timedelta(hours=hours)
        ).strftime("%Y%m%d%H%M%S"),
    }
    try:
        response = _http_get(GDELT_DOC_URL, params=params)
    except requests.RequestException as exc:  # pragma: no cover
        LOGGER.warning("GDELT request failed: %s", exc)
        return pd.DataFrame(columns=REQUIRED_COLUMNS + ["url"])
    try:
        payload = response.json()
    except ValueError:
        LOGGER.warning("GDELT returned invalid JSON; ignoring batch.")
        return pd.DataFrame(columns=REQUIRED_COLUMNS + ["url"])
    articles = payload.get("articles", []) if isinstance(payload, dict) else []
    records: list[dict[str, Any]] = []
    for article in articles:
        dt_raw = str(article.get("seendate") or "")
        dt = _parse_gdelt_dt(dt_raw)
        lat = _maybe_float(article.get("lat"))
        lon = _maybe_float(article.get("lon"))
        if bbox and lat is not None and lon is not None:
            min_lon, min_lat, max_lon, max_lat = map(float, bbox)
            inside_lat = min_lat <= lat <= max_lat
            inside_lon = min_lon <= lon <= max_lon
            if not (inside_lat and inside_lon):
                continue
        title = article.get("title") or ""
        content = article.get("content") or ""
        raw_text = f"{title} {content}".strip()
        records.append(
            {
                "dt": dt,
                "lat": lat,
                "lon": lon,
                "source": "gdelt",
                "raw_text": raw_text,
                "country": article.get("sourcecountry") or FALLBACK_COUNTRY,
                "grid_id": _grid_id(lat, lon),
                "url": article.get("url"),
            }
        )
    df = pd.DataFrame(records)
    if df.empty:
        return df
    df["dt"] = pd.to_datetime(df["dt"], utc=True)
    df["grid_id"] = df.apply(
        lambda row: _grid_id(row.get("lat"), row.get("lon")),
        axis=1,
    )
    return df


def scrape_ukmto() -> list[dict]:
    """Scrape the latest UKMTO advisories."""

    try:
        response = _http_get(UKMTO_INCIDENT_URL)
    except requests.RequestException as exc:  # pragma: no cover
        LOGGER.warning("UKMTO request failed: %s", exc)
        return []
    soup = BeautifulSoup(response.text, BEAUTIFUL_SOUP_PARSER)
    incidents: list[dict[str, Any]] = []
    for row in soup.select("table tr"):
        cells = [cell.get_text(" ", strip=True) for cell in row.find_all("td")]
        if len(cells) < 2:
            continue
        dt = _parse_possible_dt(cells[0])
        summary = " ".join(cells[1:]).strip()
        lat, lon = _parse_latlon(summary)
        incidents.append(
            {
                "dt": dt,
                "summary": summary,
                "lat": lat,
                "lon": lon,
                "raw_text": summary,
                "source": "ukmto",
            }
        )
    if incidents:
        return incidents
    for card in soup.select("article, li, div"):
        text = card.get_text(" ", strip=True)
        if not text:
            continue
        dt = _parse_possible_dt(text)
        lat, lon = _parse_latlon(text)
        incidents.append(
            {
                "dt": dt,
                "summary": text,
                "lat": lat,
                "lon": lon,
                "raw_text": text,
                "source": "ukmto",
            }
        )
    return incidents


def clean_merge(
    gdelt_df: pd.DataFrame,
    ukmto_rows: list[dict],
) -> pd.DataFrame:
    """Normalise and merge incident feeds into a single table."""

    frames: list[pd.DataFrame] = []
    if not gdelt_df.empty:
        gdelt = gdelt_df.copy()
        gdelt["dt"] = pd.to_datetime(gdelt["dt"], utc=True, errors="coerce")
        gdelt["source"] = gdelt.get("source", "gdelt").astype(str).str.lower()
        gdelt["country"] = gdelt.get("country", FALLBACK_COUNTRY).fillna(
            FALLBACK_COUNTRY
        )
        gdelt["raw_text"] = gdelt.get("raw_text", "").fillna("")
        gdelt["lat"] = pd.to_numeric(gdelt.get("lat"), errors="coerce")
        gdelt["lon"] = pd.to_numeric(gdelt.get("lon"), errors="coerce")
        gdelt["grid_id"] = gdelt.apply(
            lambda row: _grid_id(row.get("lat"), row.get("lon")),
            axis=1,
        )
        frames.append(gdelt)
    if ukmto_rows:
        ukmto = pd.DataFrame(ukmto_rows)
        if not ukmto.empty:
            ukmto["dt"] = pd.to_datetime(
                ukmto.get("dt", ukmto.get("date")),
                utc=True,
                errors="coerce",
            )
            ukmto["dt"] = ukmto["dt"].fillna(datetime.now(timezone.utc))
            text_cols = [
                col
                for col in (
                    "raw_text",
                    "summary",
                    "body",
                    "description",
                    "text",
                )
                if col in ukmto
            ]
            if text_cols:
                ukmto["raw_text"] = (
                    ukmto[text_cols]
                    .bfill(axis=1)
                    .iloc[:, 0]
                    .fillna("")
                    .astype(str)
                )
            else:
                ukmto["raw_text"] = ""
            if "lat" not in ukmto or "lon" not in ukmto:
                latlon = ukmto["raw_text"].apply(_parse_latlon)
                ukmto["lat"] = latlon.apply(lambda item: item[0])
                ukmto["lon"] = latlon.apply(lambda item: item[1])
            ukmto["lat"] = pd.to_numeric(ukmto.get("lat"), errors="coerce")
            ukmto["lon"] = pd.to_numeric(ukmto.get("lon"), errors="coerce")
            ukmto["source"] = "ukmto"
            ukmto["country"] = ukmto.get("country", FALLBACK_COUNTRY).fillna(
                FALLBACK_COUNTRY
            )
            ukmto["grid_id"] = ukmto.apply(
                lambda row: _grid_id(row.get("lat"), row.get("lon")),
                axis=1,
            )
            frames.append(ukmto)
    if not frames:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)
    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined["dt"] = pd.to_datetime(
        combined["dt"],
        utc=True,
        errors="coerce",
    )
    combined["raw_text"] = combined["raw_text"].fillna("").astype(str)
    combined["country"] = combined["country"].fillna(FALLBACK_COUNTRY)
    combined["source"] = combined["source"].astype(str).str.lower()
    combined["lat"] = pd.to_numeric(combined["lat"], errors="coerce")
    combined["lon"] = pd.to_numeric(combined["lon"], errors="coerce")
    combined["grid_id"] = combined.apply(
        lambda row: _grid_id(row.get("lat"), row.get("lon")),
        axis=1,
    )
    for column in REQUIRED_COLUMNS:
        if column not in combined:
            combined[column] = pd.NA
    extras = [
        column
        for column in combined.columns
        if column not in REQUIRED_COLUMNS
    ]
    ordered = combined[REQUIRED_COLUMNS + extras]
    return ordered.reset_index(drop=True)


def simulate_convoy_routes(
    df_enriched: pd.DataFrame,
    n_runs: int = 100,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate convoy ETA and damage simulations from risk scores."""

    if n_runs <= 0:
        msg = "n_runs must be positive"
        raise ValueError(msg)
    rng = np.random.default_rng(seed)
    risk_series = pd.to_numeric(
        df_enriched.get("risk_score", pd.Series(dtype=float)),
        errors="coerce",
    ).fillna(0.0)
    if risk_series.empty:
        risk_level = 0.0
    else:
        risk_level = float(risk_series.mean())
    risk_level = max(0.0, min(risk_level, 1.0))
    base_eta = 96.0
    eta_mean = base_eta * (1.0 + 0.5 * risk_level)
    eta_std = 6.0 + 6.0 * risk_level
    damage_alpha = 1.0 + 3.0 * risk_level
    damage_beta = max(1.0, 5.0 - 2.0 * risk_level)
    runs: list[dict[str, float]] = []
    for run_id in range(1, n_runs + 1):
        eta_hours = max(rng.normal(eta_mean, eta_std), 12.0)
        beta_sample = rng.beta(damage_alpha, damage_beta)
        damage = min(max(beta_sample * (0.6 + risk_level), 0.0), 1.0)
        runs.append(
            {
                "run_id": run_id,
                "eta_hours": eta_hours,
                "damage": damage,
            }
        )
    return pd.DataFrame(runs)


def _persist_dataframe(df: pd.DataFrame, path: Path) -> None:
    """Persist a dataframe to parquet when available, else CSV."""

    path.parent.mkdir(parents=True, exist_ok=True)
    parquet_path = path.with_suffix(".parquet")
    csv_path = path.with_suffix(".csv")
    try:
        df.to_parquet(parquet_path, index=False)
    except Exception:
        df.to_csv(csv_path, index=False)


def _persist_json(data: Any, path: Path) -> None:
    """Write structured data to JSON with UTF-8 encoding."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=str)


def _daily_grid_risk(df: pd.DataFrame) -> pd.DataFrame:
    """Produce daily risk aggregates per grid cell."""

    if df.empty:
        columns = ["date", "grid_id", "risk_mean", "count"]
        return pd.DataFrame(columns=columns)
    temp = df.copy()
    temp["date"] = temp["dt"].dt.floor("D")
    grouped = temp.groupby(["date", "grid_id"], as_index=False).agg(
        risk_mean=("risk_score", "mean"),
        count=("grid_id", "count"),
    )
    return grouped


def run_pipeline(hours: int, bbox: list | None, summary_horizon: str) -> None:
    """Execute extraction, cleaning, enrichment, and loading."""

    _ensure_directories()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    gdelt_df = extract_gdelt(hours=hours, bbox=bbox)
    _persist_dataframe(gdelt_df, RAW_DIR / f"gdelt_{timestamp}")
    ukmto_rows = scrape_ukmto()
    _persist_json(ukmto_rows, RAW_DIR / f"ukmto_{timestamp}.json")
    merged = clean_merge(gdelt_df, ukmto_rows)
    _persist_dataframe(merged, RAW_DIR / f"merged_{timestamp}")
    enriched = enrich_incidents(merged)
    _persist_dataframe(enriched, ENRICHED_DIR / f"incidents_{timestamp}")
    daily = _daily_grid_risk(enriched)
    _persist_dataframe(daily, ENRICHED_DIR / f"daily_grid_{timestamp}")
    brief = summarize_theater(enriched, horizon=summary_horizon)
    brief_path = EXAMPLES_DIR / f"convoy_brief_{summary_horizon}.md"
    with brief_path.open("w", encoding="utf-8") as handle:
        handle.write(brief)
    simulation = simulate_convoy_routes(enriched, n_runs=200, seed=42)
    _persist_dataframe(simulation, ENRICHED_DIR / f"simulation_{timestamp}")


def _parse_bbox(text: str | None) -> list | None:
    """Parse a comma-separated bounding box string."""

    if not text:
        return None
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if len(parts) != 4:
        msg = "bbox must have four comma separated floats"
        raise ValueError(msg)
    return [float(part) for part in parts]


def main() -> None:
    """CLI entry point for the ETL pipeline."""

    parser = argparse.ArgumentParser(
        description="AI-enhanced Red Sea incident ETL pipeline.",
    )
    parser.add_argument(
        "--hours",
        type=int,
        default=6,
        help="Lookback window in hours for GDELT documents.",
    )
    parser.add_argument(
        "--bbox",
        type=str,
        default=None,
        help="Optional min_lon,min_lat,max_lon,max_lat filter.",
    )
    parser.add_argument(
        "--summary-horizon",
        type=str,
        default="72h",
        help="Horizon label for the convoy brief output.",
    )
    args = parser.parse_args()
    bbox = _parse_bbox(args.bbox)
    run_pipeline(
        hours=args.hours,
        bbox=bbox,
        summary_horizon=args.summary_horizon,
    )


if __name__ == "__main__":
    main()
