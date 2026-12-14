"""Unit tests for unified multimodal data schema and [0, 1000] bbox utilities."""

import pytest

from omniground.data.schema import (
    CuratedSample,
    DifficultyBucket,
    EvidenceItem,
    TaskType,
    denormalize_bbox,
    normalize_bbox,
)


def test_normalize_and_denormalize_bbox_roundtrip() -> None:
    norm = normalize_bbox([200, 100, 600, 500], image_width=1000, image_height=1000)
    assert norm == (200, 100, 600, 500)
    px = denormalize_bbox(norm, image_width=2000, image_height=1000)
    assert px == (400.0, 100.0, 1200.0, 500.0)


def test_invalid_bbox_raises() -> None:
    with pytest.raises(ValueError):
        EvidenceItem(text="bad box", bbox=(500, 100, 500, 200))
    with pytest.raises(ValueError):
        EvidenceItem(text="out of range", bbox=(0, 0, 1001, 500))
    with pytest.raises(ValueError):
        EvidenceItem(text="   ", bbox=None)


def test_evidence_xml_serialization() -> None:
    item = EvidenceItem(text="2025 Revenue: 42.8M", bbox=(620, 185, 780, 410))
    assert item.to_xml() == '<evidence bbox="[620, 185, 780, 410]">2025 Revenue: 42.8M</evidence>'


def test_curated_sample_difficulty_bucketing() -> None:
    sample = CuratedSample(
        sample_id="chartqa_001",
        source="chartqa",
        task_type=TaskType.NUMERIC_REASONING,
        image_path="data/samples/chart_01.jpg",
        image_size=(800, 600),
        question="What is the YoY growth?",
        answer="33.75%",
        pass_at_8=0.375,
    )
    assert sample.assign_difficulty_bucket() == DifficultyBucket.MEDIUM_HARD

    sample.pass_at_8 = 0.0
    assert sample.assign_difficulty_bucket() == DifficultyBucket.IMPOSSIBLE_OR_NOISY

    sample.pass_at_8 = 0.875
    assert sample.assign_difficulty_bucket() == DifficultyBucket.EASY
