"""Parse VLM text and validate the fields used for routing and retrieval."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator


class SceneAnalysis(BaseModel):
    incident_type: Literal[
        "collision", "stopped_vehicle", "congestion", "flooding",
        "priority_vehicle_blocked", "false_positive", "unknown", "potential_collision",
    ]
    summary: str = ""
    probable_cause: str = ""
    false_positive_risk: Literal["low", "medium", "high"] = "medium"
    priority_vehicle_blocked: bool = False
    lane_blocked: bool = False
    weather_or_visibility: str = "unknown"
    recommended_keywords: list[str] = Field(default_factory=list, max_length=32)

    @field_validator("priority_vehicle_blocked", "lane_blocked", mode="before")
    @classmethod
    def parse_boolean(cls, value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().casefold() in ("true", "false"):
            return value.strip().casefold() == "true"
        raise ValueError("Expected a boolean")


_JSON_BLOCK_RE = re.compile(r"\x60{3}(?:json)?\s*(\{.*?\})\s*\x60{3}", re.DOTALL | re.IGNORECASE)


def parse_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    candidates = [stripped]
    match = _JSON_BLOCK_RE.search(stripped)
    if match:
        candidates.append(match.group(1))
    start, end = stripped.find("{"), stripped.rfind("}")
    if start != -1 and end > start:
        candidates.append(stripped[start : end + 1])
    for candidate in candidates:
        try:
            # Some VLMs emit literal newlines inside JSON strings.
            parsed = json.loads(candidate, strict=False)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, RecursionError):
            continue
    return SceneAnalysis(
        incident_type="unknown", summary=stripped, probable_cause="unparsed_vlm_output"
    ).model_dump()


def validate_scene(text: str, provider: str) -> dict[str, Any]:
    from .providers import ProviderError

    try:
        scene = SceneAnalysis.model_validate(parse_json_object(text))
    except (ValidationError, ValueError, TypeError) as exc:
        raise ProviderError(provider, "Invalid scene fields.") from exc
    if scene.incident_type == "unknown":
        raise ProviderError(provider, "No usable scene classification.")
    return scene.model_dump()
