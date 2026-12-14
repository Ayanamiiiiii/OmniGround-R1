"""Multimodal data flywheel: schema, provenance tracking, hygiene filters, mining, and synthesis."""

from .provenance import ProvenanceRecord, ProvenanceTracker
from .schema import (
    BBOX_SCALE,
    CuratedSample,
    DifficultyBucket,
    EvidenceItem,
    RawSample,
    TaskType,
    denormalize_bbox,
    normalize_bbox,
)

__all__ = [
    "BBOX_SCALE",
    "CuratedSample",
    "DifficultyBucket",
    "EvidenceItem",
    "ProvenanceRecord",
    "ProvenanceTracker",
    "RawSample",
    "TaskType",
    "denormalize_bbox",
    "normalize_bbox",
]
