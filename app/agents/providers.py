"""VLM providers with Gemini (free tier) primary and Qwen2.5-VL fallback."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import httpx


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
        image_paths: Sequence[str] = (),
        system_prompt: str | None = None,
    ) -> VLMResponse: ...


def _encode_image(path: str | Path) -> tuple[str, str]:
    file_path = Path(path)
    mime_type, _ = mimetypes.guess_type(file_path.name)
    if not mime_type or not mime_type.startswith("image/"):
        mime_type = "image/jpeg"
    data = base64.b64encode(file_path.read_bytes()).decode("ascii")
    return mime_type, data


def _existing_images(image_paths: Sequence[str], max_images: int = 6) -> list[Path]:
    found = [Path(p) for p in image_paths if p and Path(p).is_file()]
    return found[-max_images:]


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
        image_paths: Sequence[str] = (),
        system_prompt: str | None = None,
    ) -> VLMResponse:
        parts: list[dict[str, Any]] = []
        for img_path in _existing_images(image_paths):
            mime_type, b64 = _encode_image(img_path)
            parts.append({"inline_data": {"mime_type": mime_type, "data": b64}})
        parts.append({"text": prompt})

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": 0.2},
        }
        if system_prompt:
            payload["system_instruction"] = {"parts": [{"text": system_prompt}]}

        try:
            if self._client is not None:
                resp = self._client.post(
                    self._endpoint(),
                    params={"key": self.api_key},
                    json=payload,
                    timeout=self.timeout_s,
                )
            else:
                with httpx.Client(timeout=self.timeout_s) as client:
                    resp = client.post(
                        self._endpoint(),
                        params={"key": self.api_key},
                        json=payload,
                    )
        except httpx.HTTPError as exc:
            raise ProviderError(self.name, f"Request failed: {exc}") from exc

        if resp.status_code >= 400:
            raise ProviderError(self.name, f"HTTP {resp.status_code}: {resp.text[:300]}", status_code=resp.status_code)

        data = resp.json()
        try:
            text_parts = data["candidates"][0]["content"]["parts"]
            text = "\n".join(str(p.get("text", "")) for p in text_parts if p.get("text")).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(self.name, f"Unexpected response payload: {str(data)[:300]}") from exc

        if not text:
            raise ProviderError(self.name, "Empty text returned by Gemini.")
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
        image_paths: Sequence[str] = (),
        system_prompt: str | None = None,
    ) -> VLMResponse:
        content: list[dict[str, Any]] = []
        for img_path in _existing_images(image_paths):
            mime_type, b64 = _encode_image(img_path)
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
            raise ProviderError(self.name, f"Request failed: {exc}") from exc

        if resp.status_code >= 400:
            raise ProviderError(self.name, f"HTTP {resp.status_code}: {resp.text[:300]}", status_code=resp.status_code)

        data = resp.json()
        try:
            raw_content = data["choices"][0]["message"]["content"]
            if isinstance(raw_content, list):
                text = "\n".join(str(item.get("text", "")) for item in raw_content if isinstance(item, dict)).strip()
            else:
                text = str(raw_content).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(self.name, f"Unexpected response payload: {str(data)[:300]}") from exc

        if not text:
            raise ProviderError(self.name, "Empty text returned by Qwen.")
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
        image_paths: Sequence[str] = (),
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
        image_paths: Sequence[str] = (),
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
