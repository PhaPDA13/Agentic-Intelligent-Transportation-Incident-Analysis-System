"""VLM providers with Gemini (free tier) primary and Qwen2.5-VL fallback."""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import httpx

from app.core.evidence import MAX_EVIDENCE_BYTES, MAX_IMAGES, EvidenceError, EvidenceImage, read_image

from .scene import validate_scene


class ProviderError(RuntimeError):
    """Raised when a VLM provider call fails."""

    def __init__(self, provider: str, message: str, status_code: int | None = None) -> None:
        super().__init__(f"[{provider}] {message}")
        self.provider = provider
        self.status_code = status_code

    @property
    def is_quota_or_rate_limit(self) -> bool:
        return self.status_code in (402, 429) or "quota" in str(self).casefold() or "rate" in str(self).casefold()


@dataclass(frozen=True)
class VLMResponse:
    text: str
    provider: str
    model: str
    fallback_reason: str | None = None


class VLMProvider(Protocol):
    name: str
    model: str

    def analyze_scene(
        self,
        prompt: str,
        image_paths: Sequence[str | EvidenceImage] = (),
        system_prompt: str | None = None,
    ) -> VLMResponse: ...


def _encoded_images(paths: Sequence[str | EvidenceImage]) -> list[tuple[str, str]]:
    if len(paths) > MAX_IMAGES:
        raise ProviderError("evidence", "Too many images.")
    encoded = []
    size = 0
    for item in paths:
        try:
            image = item if isinstance(item, EvidenceImage) else read_image(Path(item))
        except EvidenceError as exc:
            raise ProviderError("evidence", str(exc)) from exc
        size += len(image.data)
        if size > MAX_EVIDENCE_BYTES:
            raise ProviderError("evidence", "Images exceed total size limit.")
        encoded.append((image.mime, base64.b64encode(image.data).decode("ascii")))
    return encoded


class GeminiVLMProvider:
    """Calls Google AI Studio Gemini generateContent REST API (free tier supported)."""

    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        timeout_s: float = 45.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("Gemini API key is required.")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self._client = client

    def _endpoint(self) -> str:
        return f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"

    def analyze_scene(
        self,
        prompt: str,
        image_paths: Sequence[str | EvidenceImage] = (),
        system_prompt: str | None = None,
    ) -> VLMResponse:
        parts: list[dict[str, Any]] = []
        for mime_type, b64 in _encoded_images(image_paths):
            parts.append({"inline_data": {"mime_type": mime_type, "data": b64}})
        parts.append({"text": prompt})

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
        }
        if system_prompt:
            payload["system_instruction"] = {"parts": [{"text": system_prompt}]}

        try:
            if self._client is not None:
                resp = self._client.post(
                    self._endpoint(),
                    headers={"x-goog-api-key": self.api_key},
                    json=payload,
                    timeout=self.timeout_s,
                )
            else:
                with httpx.Client(timeout=self.timeout_s) as client:
                    resp = client.post(
                        self._endpoint(),
                        headers={"x-goog-api-key": self.api_key},
                        json=payload,
                    )
        except httpx.HTTPError as exc:
            raise ProviderError(self.name, f"Request failed ({type(exc).__name__})") from exc

        if resp.status_code >= 400:
            raise ProviderError(self.name, f"HTTP {resp.status_code}", status_code=resp.status_code)

        try:
            data = resp.json()
            text_parts = data["candidates"][0]["content"]["parts"]
            text = "\n".join(p["text"] for p in text_parts if isinstance(p, dict) and isinstance(p.get("text"), str)).strip()
        except (KeyError, IndexError, TypeError, ValueError, RecursionError) as exc:
            raise ProviderError(self.name, "Unexpected response payload.") from exc

        if not text:
            raise ProviderError(self.name, "Empty text returned by Gemini.")
        validate_scene(text, self.name)
        return VLMResponse(text=text, provider=self.name, model=self.model)


class QwenVLProvider:
    """Calls Qwen2.5-VL via an OpenAI-compatible /chat/completions endpoint (Ollama/vLLM/LM Studio)."""

    name = "qwen"

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "qwen2.5vl:7b",
        api_key: str | None = None,
        timeout_s: float = 90.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or "ollama"
        self.timeout_s = timeout_s
        self._client = client

    def _endpoint(self) -> str:
        return f"{self.base_url}/chat/completions"

    def analyze_scene(
        self,
        prompt: str,
        image_paths: Sequence[str | EvidenceImage] = (),
        system_prompt: str | None = None,
    ) -> VLMResponse:
        content: list[dict[str, Any]] = []
        for mime_type, b64 in _encoded_images(image_paths):
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}})
        content.append({"type": "text", "text": prompt})

        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": content})

        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload = {"model": self.model, "messages": messages, "temperature": 0.2}

        try:
            if self._client is not None:
                resp = self._client.post(self._endpoint(), headers=headers, json=payload, timeout=self.timeout_s)
            else:
                with httpx.Client(timeout=self.timeout_s) as client:
                    resp = client.post(self._endpoint(), headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise ProviderError(self.name, f"Request failed ({type(exc).__name__})") from exc

        if resp.status_code >= 400:
            raise ProviderError(self.name, f"HTTP {resp.status_code}", status_code=resp.status_code)

        try:
            data = resp.json()
            raw_content = data["choices"][0]["message"]["content"]
            if isinstance(raw_content, list):
                text = "\n".join(item["text"] for item in raw_content if isinstance(item, dict) and isinstance(item.get("text"), str)).strip()
            else:
                text = raw_content.strip() if isinstance(raw_content, str) else ""
        except (KeyError, IndexError, TypeError, ValueError, RecursionError) as exc:
            raise ProviderError(self.name, "Unexpected response payload.") from exc

        if not text:
            raise ProviderError(self.name, "Empty text returned by Qwen.")
        validate_scene(text, self.name)
        return VLMResponse(text=text, provider=self.name, model=self.model)


class FallbackVLMProvider:
    """Tries Gemini first, automatically falling back to Qwen2.5-VL on failure or quota limits."""

    name = "gemini_or_qwen"

    def __init__(self, primary: VLMProvider | None, fallback: VLMProvider) -> None:
        self.primary = primary
        self.fallback = fallback
        self.model = primary.model if primary is not None else fallback.model

    def analyze_scene(
        self,
        prompt: str,
        image_paths: Sequence[str | EvidenceImage] = (),
        system_prompt: str | None = None,
    ) -> VLMResponse:
        if self.primary is None:
            resp = self.fallback.analyze_scene(prompt, image_paths, system_prompt)
            return VLMResponse(
                text=resp.text,
                provider=resp.provider,
                model=resp.model,
                fallback_reason="GEMINI_API_KEY not configured",
            )
        try:
            return self.primary.analyze_scene(prompt, image_paths, system_prompt)
        except ProviderError as exc:
            reason = str(exc)
            resp = self.fallback.analyze_scene(prompt, image_paths, system_prompt)
            return VLMResponse(
                text=resp.text,
                provider=resp.provider,
                model=resp.model,
                fallback_reason=reason,
            )


class MockVLMProvider:
    """Deterministic offline provider for unit tests and local dry runs."""

    name = "mock"
    model = "mock-vlm-v1"

    def __init__(self, response_override: dict[str, Any] | None = None) -> None:
        self.response_override = response_override

    def analyze_scene(
        self,
        prompt: str,
        image_paths: Sequence[str | EvidenceImage] = (),
        system_prompt: str | None = None,
    ) -> VLMResponse:
        if self.response_override is not None:
            return VLMResponse(text=json.dumps(self.response_override, ensure_ascii=False), provider=self.name, model=self.model)

        prompt_lower = prompt.casefold()
        if '"anomaly_type": "potential_collision"' in prompt_lower or (
            '"anomaly_type"' not in prompt_lower and "potential_collision" in prompt_lower
        ):
            payload = {
                "incident_type": "collision",
                "summary": "Phát hiện nguy cơ va chạm giữa các phương tiện kèm giảm tốc đột ngột.",
                "probable_cause": "Hai phương tiện áp sát/giao nhau đột ngột trên làn lưu thông.",
                "false_positive_risk": "low",
                "priority_vehicle_blocked": False,
                "lane_blocked": True,
                "weather_or_visibility": "unknown",
                "recommended_keywords": ["potential_collision", "tai nạn giao thông", "giữ nguyên hiện trường"],
            }
        elif '"anomaly_type": "congestion"' in prompt_lower or (
            '"anomaly_type"' not in prompt_lower and "congestion" in prompt_lower
        ):
            payload = {
                "incident_type": "congestion",
                "summary": "Mật độ phương tiện cao và tốc độ trung bình giảm thấp kéo dài.",
                "probable_cause": "Ùn tắc cục bộ do lưu lượng tăng cao hoặc vật cản phía trước.",
                "false_positive_risk": "low",
                "priority_vehicle_blocked": False,
                "lane_blocked": False,
                "weather_or_visibility": "unknown",
                "recommended_keywords": ["congestion", "điều chỉnh chu kỳ đèn", "phân luồng"],
            }
        else:
            payload = {
                "incident_type": "stopped_vehicle",
                "summary": "Phương tiện dừng bất thường trên khu vực giám sát cần kiểm tra hiện trường.",
                "probable_cause": "Xe hỏng máy hoặc dừng đỗ tạm thời.",
                "false_positive_risk": "medium",
                "priority_vehicle_blocked": False,
                "lane_blocked": True,
                "weather_or_visibility": "unknown",
                "recommended_keywords": ["stopped_vehicle", "dừng đỗ sai quy định", "cứu hộ"],
            }
        return VLMResponse(text=json.dumps(payload, ensure_ascii=False), provider=self.name, model=self.model)


def build_vlm_provider_from_env(mode: str | None = None) -> VLMProvider:
    """Create a VLM provider using environment variables (default: Gemini -> Qwen fallback)."""
    selected = (mode or os.getenv("VLM_PROVIDER", "auto")).strip().casefold()
    gemini_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    qwen_base = os.getenv("QWEN_BASE_URL", "http://localhost:11434/v1").strip()
    qwen_model = os.getenv("QWEN_MODEL", "qwen2.5vl:7b").strip() or "qwen2.5vl:7b"
    qwen_key = os.getenv("QWEN_API_KEY", "").strip() or None

    if selected == "mock":
        return MockVLMProvider()
    if selected == "gemini":
        return GeminiVLMProvider(api_key=gemini_key, model=gemini_model)
    if selected == "qwen":
        return QwenVLProvider(base_url=qwen_base, model=qwen_model, api_key=qwen_key)
    if selected == "auto":
        primary = GeminiVLMProvider(api_key=gemini_key, model=gemini_model) if gemini_key else None
        fallback = QwenVLProvider(base_url=qwen_base, model=qwen_model, api_key=qwen_key)
        return FallbackVLMProvider(primary=primary, fallback=fallback)
    raise ValueError(f"Unsupported VLM_PROVIDER mode: {selected!r}. Use auto|gemini|qwen|mock.")
