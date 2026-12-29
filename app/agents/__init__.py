"""LangGraph multi-agent incident reasoning module.

Submodules are imported lazily so provider/node utilities work without optional
runtime dependencies until the full StateGraph is compiled.
"""

from .nodes import (
    log_low_risk_node,
    make_law_retriever_node,
    make_scene_analyst_node,
    parse_json_object,
    report_generator_node,
    route_by_severity,
    severity_router_node,
)
from .providers import (
    FallbackVLMProvider,
    GeminiVLMProvider,
    MockVLMProvider,
    ProviderError,
    QwenVLProvider,
    VLMResponse,
    build_vlm_provider_from_env,
)
from .state import AgentState

__all__ = [
    "AgentState",
    "FallbackVLMProvider",
    "GeminiVLMProvider",
    "MockVLMProvider",
    "ProviderError",
    "QwenVLProvider",
    "VLMResponse",
    "build_vlm_provider_from_env",
    "log_low_risk_node",
    "make_law_retriever_node",
    "make_scene_analyst_node",
    "parse_json_object",
    "report_generator_node",
    "route_by_severity",
    "severity_router_node",
]
