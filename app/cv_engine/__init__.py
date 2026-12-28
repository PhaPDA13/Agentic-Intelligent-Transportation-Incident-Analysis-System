"""Computer vision engine: YOLOv11 detection, tracking, homography, and anomaly triggers."""

from .detector import TrackedObject, VehicleDetector
from .homography import HomographyTransformer, KinematicState, SpeedEstimator
from .pipeline import CVPipeline, PipelineConfig, draw_annotations
from .trigger import AnomalyEvent, AnomalyTrigger, AnomalyType, TrackedSnapshot, TriggerConfig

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
