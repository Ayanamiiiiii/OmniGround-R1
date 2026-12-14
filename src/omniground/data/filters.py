"""Week 1 Task 1: L1 Multimodal Image Hygiene & Deduplication Filters.

This module intentionally defines clean interfaces and specifications for hands-on
implementation (see learning/CURRENT_TASK.md for exact requirements & edge cases).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .provenance import ProvenanceTracker
from .schema import RawSample


@dataclass(frozen=True)
class HygieneConfig:
    """Configuration thresholds loaded from configs/data_pipeline.yaml."""

    min_short_edge: int = 64
    max_long_edge: int = 1280
    max_aspect_ratio: float = 6.0
    min_laplacian_var: float = 45.0
    phash_hamming_threshold: int = 4


def compute_laplacian_variance(image_path: str | Path) -> float:
    """Compute grayscale Laplacian variance as a sharpness metric.

    Higher values indicate sharper images; values below ``min_laplacian_var``
    indicate severely blurred / unreadable images.
    """
    raise NotImplementedError("Week 1 Task 1: implement compute_laplacian_variance")


def check_image_geometry(
    width: int,
    height: int,
    config: HygieneConfig,
) -> tuple[bool, str]:
    """Validate image dimensions and aspect ratio.

    Returns:
        (is_valid, reason_code): e.g., (True, "OK") or (False, "TOO_SMALL" / "EXTREME_ASPECT_RATIO").
    """
    raise NotImplementedError("Week 1 Task 1: implement check_image_geometry")


def compute_phash_hex(image_path: str | Path) -> str:
    """Compute 64-bit perceptual hash (pHash) returned as a hex string."""
    raise NotImplementedError("Week 1 Task 1: implement compute_phash_hex")


def run_l1_hygiene_filter(
    samples: Iterable[RawSample],
    config: HygieneConfig,
    tracker: ProvenanceTracker,
) -> list[RawSample]:
    """Run L1 hygiene + pHash deduplication and log every decision to ProvenanceTracker.

    Required stage names & reason codes:
    - File missing / unreadable image -> stage="L1_decode", reason_code="CORRUPT_OR_MISSING_IMAGE"
    - Geometry failure -> stage="L1_geometry", reason_code="TOO_SMALL" | "EXTREME_ASPECT_RATIO"
    - Blur failure -> stage="L1_blur", reason_code="LOW_LAPLACIAN_VARIANCE"
    - pHash near-duplicate -> stage="L1_phash_dedup", reason_code="PHASH_DUPLICATE"
    - Passed all checks -> stage="L1_hygiene", decision="kept", reason_code="OK"
    """
    raise NotImplementedError("Week 1 Task 1: implement run_l1_hygiene_filter")
