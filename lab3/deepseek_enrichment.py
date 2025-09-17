"""DeepSeek enrichment helpers for Red Sea shipping incidents."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import requests
from pydantic import BaseModel, ValidationError, validator
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

LOGGER = logging.getLogger(__name__)
DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"
DEEPSEEK_MODEL = "deepseek-chat"
REQUEST_TIMEOUT = 30
BATCH_SIZE = 20
SYSTEM_PROMPT = (
    "You are a maritime risk analyst producing strict JSON for convoy risk. "
    "Return objects that comply with the provided schema."
)
CATEGORY_CANONICAL = {
    "uav/drone": "UAV/Drone",
    "uav": "UAV/Drone",
    "drone": "UAV/Drone",
    "missile": "Missile",
    "boarding": "Boarding",
    "seizure": "Seizure",
    "piracy": "Piracy",
    "mine": "Mine",
    "mines": "Mine",
    "electronicinterference": "Electronic Interference",
    "interference": "Electronic Interference",
    "jamming": "Electronic Interference",
    "jam": "Electronic Interference",
    "other": "Other",
}
ENRICHMENT_COLUMNS = [
    "category",
    "severity_0_5",
    "risk_score",
    "actors",
    "weapon_class",
    "geo_quality",
    "summary_one_line",
    "where_guess",
    "needs_review",
]


class DeepSeekFormatError(ValueError):
    """Raised when DeepSeek returns malformed JSON."""

    def __init__(self, message: str, payload: str):
        super().__init__(message)
        self.payload = payload


class IncidentEnrichment(BaseModel):
    """Structured enrichment payload for one incident."""

    category: str
    severity_0_5: int
    risk_score: float
    actors: list[str]
    weapon_class: str | None = None
    geo_quality: str
    summary_one_line: str
    where_guess: str | None = None
    needs_review: bool = False

    @validator("category", pre=True)
    def _normalise_category(cls, value: Any) -> str:  # noqa: D401
        label = str(value or "").strip()
        token = label.lower().replace("-", "/").replace(" ", "")
        return CATEGORY_CANONICAL.get(token, "Other")

    @validator("severity_0_5", pre=True)
    def _clamp_severity(cls, value: Any) -> int:  # noqa: D401
        try:
            number = int(value)
        except (TypeError, ValueError):
            number = 0
        return max(0, min(number, 5))

    @validator("risk_score", pre=True)
    def _clamp_risk(cls, value: Any) -> float:  # noqa: D401
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = 0.0
        return max(0.0, min(number, 1.0))

    @validator("actors", pre=True, always=True)
    def _ensure_actors(cls, value: Any) -> list[str]:  # noqa: D401
        if value is None:
            return []
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        return [str(value).strip()]

    @validator("geo_quality", pre=True)
    def _normalise_geo(cls, value: Any) -> str:  # noqa: D401
        text = str(value or "").strip().lower()
        return text or "low"

    @validator("summary_one_line", pre=True)
    def _summary_guard(cls, value: Any) -> str:  # noqa: D401
        text = str(value or "").strip()
        if not text:
            return "No summary provided."
        return text[:280]

    class Config:
        allow_mutation = False


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(requests.RequestException),
)
def _post_to_deepseek(payload: dict[str, Any], api_key: str) -> dict[str, Any]:
    """POST a payload to DeepSeek with retries."""

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    response = requests.post(
        DEEPSEEK_API_URL,
        json=payload,
        headers=headers,
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


def _extract_content(response_json: dict[str, Any]) -> str:
    """Extract assistant content from a chat completion."""

    try:
        return response_json["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        payload = json.dumps(response_json)
        raise DeepSeekFormatError("Missing content", payload) from exc


def _build_messages(texts: list[str]) -> list[dict[str, str]]:
    """Construct chat messages for the LLM call."""

    schema = (
        "Return JSON with key 'incidents' mapping to a list. Each item must "
        "include category, severity_0_5, risk_score, actors, weapon_class, "
        "summary_one_line, where_guess, geo_quality, needs_review."
    )
    prompt_lines = [schema, "Analyse each incident separately."]
    for idx, text in enumerate(texts, start=1):
        prompt_lines.append(f"INCIDENT {idx}:")
        prompt_lines.append(text.strip())
    prompt_lines.append("Respond with JSON only.")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(prompt_lines)},
    ]


def _call_deepseek_batch(texts: list[str]) -> list[dict]:
    """Call the DeepSeek API for a batch of incident texts."""

    if not texts:
        return []
    if len(texts) > BATCH_SIZE:
        msg = "Batch size exceeds BATCH_SIZE"
        raise ValueError(msg)
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set")
    payload = {
        "model": DEEPSEEK_MODEL,
        "temperature": 0,
        "max_tokens": 700,
        "messages": _build_messages(texts),
    }
    response_json = _post_to_deepseek(payload, api_key)
    content = _extract_content(response_json)
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        raise DeepSeekFormatError(
            "Invalid JSON from DeepSeek",
            content,
        ) from exc
    incidents = parsed.get("incidents")
    if not isinstance(incidents, list):
        raise DeepSeekFormatError("Missing incidents list", content)
    return incidents


def _invoke_with_retry(texts: list[str]) -> list[Any]:
    """Call DeepSeek at most twice, falling back after repeated failures."""

    attempts = 0
    last_error: Exception | None = None
    while attempts < 2:
        attempts += 1
        try:
            payloads = _call_deepseek_batch(texts)
        except (
            DeepSeekFormatError,
            RuntimeError,
            requests.RequestException,
        ) as exc:
            last_error = exc
            continue
        if not isinstance(payloads, list):
            continue
        if len(payloads) != len(texts):
            continue
        if not all(isinstance(item, dict) for item in payloads):
            continue
        return payloads
    if last_error:
        LOGGER.warning("DeepSeek batch failed: %s", last_error)
    return [None] * len(texts)


def _heuristic_profile(text: str) -> dict[str, Any]:
    """Build a deterministic enrichment profile when AI output fails."""

    lowered = text.lower()
    category = "Other"
    severity = 1
    risk_score = 0.2
    actors: list[str] = []
    weapon_class = None
    if "drone" in lowered or "uav" in lowered:
        category = "UAV/Drone"
        severity = 3
        risk_score = 0.5
        weapon_class = "UAV"
    elif "missile" in lowered or "ballistic" in lowered:
        category = "Missile"
        severity = 4
        risk_score = 0.7
        weapon_class = "Missile"
    elif "seize" in lowered or "hijack" in lowered:
        category = "Seizure"
        severity = 4
        risk_score = 0.6
    elif "mine" in lowered:
        category = "Mine"
        severity = 3
        risk_score = 0.6
    elif "jam" in lowered or "interference" in lowered:
        category = "Electronic Interference"
        severity = 2
        risk_score = 0.45
    elif "pirate" in lowered:
        category = "Piracy"
        severity = 3
        risk_score = 0.5
    elif "board" in lowered or "skiff" in lowered or "approach" in lowered:
        category = "Boarding"
        severity = 2
        risk_score = 0.4
    if "houthi" in lowered:
        actors.append("Houthi Movement")
        risk_score = max(risk_score, 0.6)
    summary = text.strip()[:240] or "No description provided."
    geo_quality = "medium" if any(ch.isdigit() for ch in text) else "low"
    return {
        "category": category,
        "severity": max(0, min(severity, 5)),
        "risk_score": max(0.0, min(risk_score, 1.0)),
        "actors": actors,
        "weapon_class": weapon_class,
        "geo_quality": geo_quality,
        "summary": summary,
    }


def _fallback_model(text: str) -> dict[str, Any]:
    """Create a validated fallback enrichment record."""

    profile = _heuristic_profile(text)
    model = IncidentEnrichment(
        category=profile["category"],
        severity_0_5=profile["severity"],
        risk_score=profile["risk_score"],
        actors=profile["actors"],
        weapon_class=profile["weapon_class"],
        geo_quality=profile["geo_quality"],
        summary_one_line=profile["summary"],
        where_guess=None,
        needs_review=True,
    )
    return model.dict()


def _normalise_payload(payload: Any, text: str) -> dict[str, Any]:
    """Validate LLM output, falling back to heuristics when needed."""

    if not isinstance(payload, dict):
        return _fallback_model(text)
    try:
        model = IncidentEnrichment(**payload)
    except ValidationError as exc:
        LOGGER.debug("DeepSeek validation error: %s", exc)
        return _fallback_model(text)
    data = model.dict()
    data.setdefault("needs_review", False)
    return data


def enrich_incidents(df: pd.DataFrame) -> pd.DataFrame:
    """Enrich incidents with DeepSeek metadata."""

    result = df.copy()
    if result.empty:
        for column in ENRICHMENT_COLUMNS:
            result[column] = []
        return result
    result["raw_text"] = result["raw_text"].fillna("").astype(str)
    enriched_rows: list[dict[str, Any]] = []
    for start in range(0, len(result), BATCH_SIZE):
        batch = result.iloc[start : start + BATCH_SIZE]
        texts = batch["raw_text"].tolist()
        payloads = _invoke_with_retry(texts)
        for payload, text in zip(payloads, texts):
            enriched_rows.append(_normalise_payload(payload, text))
    enrichment_df = pd.DataFrame(enriched_rows)
    return pd.concat([result.reset_index(drop=True), enrichment_df], axis=1)


def summarize_theater(df: pd.DataFrame, horizon: str = "72h") -> str:
    """Create a plain-text convoy brief for the specified horizon."""

    title = f"Convoy Brief ({horizon})"
    lines = [title, "=" * len(title)]
    if df.empty:
        lines.append("No incidents were observed in the selected window.")
        return "\n".join(lines)
    temp = df.copy()
    temp["risk_score"] = pd.to_numeric(
        temp.get("risk_score", pd.Series(dtype=float)),
        errors="coerce",
    ).fillna(0.0)
    temp["severity_0_5"] = pd.to_numeric(
        temp.get("severity_0_5", pd.Series(dtype=float)),
        errors="coerce",
    ).fillna(0)
    lines.append(f"Incidents analysed: {len(temp)}")
    lines.append(f"Average risk score: {temp['risk_score'].mean():.2f}")
    severe_ratio = (
        temp[temp["severity_0_5"] >= 4]["severity_0_5"].count()
        / max(len(temp), 1)
    )
    lines.append(f"High-severity share: {severe_ratio:.0%}")
    top_categories = (
        temp["category"].fillna("Other").value_counts().head(3).items()
    )
    lines.append("Top categories:")
    for name, count in top_categories:
        lines.append(f"- {name}: {count}")
    recent = temp.sort_values("dt", ascending=False).head(3)
    lines.append("Recent highlights:")
    for _, row in recent.iterrows():
        timestamp = row.get("dt")
        if isinstance(timestamp, pd.Timestamp):
            if timestamp.tzinfo is None:
                timestamp = timestamp.tz_localize("UTC")
            else:
                timestamp = timestamp.tz_convert("UTC")
            dt_str = timestamp.strftime("%Y-%m-%d %H:%MZ")
        elif isinstance(timestamp, datetime):
            dt_str = timestamp.astimezone(timezone.utc).strftime(
                "%Y-%m-%d %H:%MZ"
            )
        else:
            dt_str = "Time unknown"
        summary = str(
            row.get("summary_one_line") or row.get("raw_text", "")
        ).strip()[:120]
        lines.append(f"- {dt_str} | {summary}")
    lines.append(
        "Recommendation: maintain layered defence and coordinate convoy "
        "timings with regional escorts."
    )
    return "\n".join(lines)
