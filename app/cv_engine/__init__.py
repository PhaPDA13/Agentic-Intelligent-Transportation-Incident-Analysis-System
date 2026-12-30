"""Computer vision engine: YOLOv11 detection, tracking, homography, and anomaly triggers."""

from typing import TYPE_CHECKING

from .detector import TrackedObject, VehicleDetector
from .homography import HomographyTransformer, KinematicState, SpeedEstimator
from .trigger import AnomalyEvent, AnomalyTrigger, AnomalyType, TrackedSnapshot, TriggerConfig

if TYPE_CHECKING:
    from .pipeline import CVPipeline, PipelineConfig, draw_annotations


def __getattr__(name: str):
    # Keep package exports without running pipeline twice under python -m.
    if name in ("CVPipeline", "PipelineConfig", "draw_annotations"):
        from . import pipeline

        return getattr(pipeline, name)
    raise AttributeError(name)


__all__ = [
    "AnomalyEvent",
    "AnomalyTrigger",
    "AnomalyType",
    "CVPipeline",
    "HomographyTransformer",
    "KinematicState",
    "PipelineConfig",
    "SpeedEstimator",
    "TrackedObject",
    "TrackedSnapshot",
    "TriggerConfig",
    "VehicleDetector",
    "draw_annotations",
]
