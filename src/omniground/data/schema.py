"""Unified multimodal data schema and [0, 1000] normalized BBox contract.

Coordinate convention (aligned with Qwen2.5-VL / Qwen3-VL grounding):
- Bounding boxes use integer coordinates in [0, 1000]: [x1, y1, x2, y2],
  where 0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

BBOX_SCALE = 1000


class TaskType(str, Enum):
    GROUNDED_QA = "grounded_qa"
    NUMERIC_REASONING = "numeric_reasoning"
    ADVERSARIAL_VERIFY = "adversarial_verify"
    GENERAL_REPLAY = "general_replay"


class DifficultyBucket(str, Enum):
    EASY = "easy"
    MEDIUM_HARD = "medium_hard"
    IMPOSSIBLE_OR_NOISY = "impossible_or_noisy"


def validate_normalized_bbox(bbox: list[int] | tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Validate and return a canonical [0, 1000] integer bbox (x1, y1, x2, y2)."""
    if len(bbox) != 4:
        raise ValueError(f"Expected bbox of length 4, got {len(bbox)}: {bbox}")
    x1, y1, x2, y2 = (int(v) for v in bbox)
    if not (0 <= x1 < x2 <= BBOX_SCALE and 0 <= y1 < y2 <= BBOX_SCALE):
        raise ValueError(
            f"Invalid normalized bbox [{x1}, {y1}, {x2}, {y2}]: "
            f"must satisfy 0 <= x1 < x2 <= {BBOX_SCALE} and 0 <= y1 < y2 <= {BBOX_SCALE}."
        )
    return (x1, y1, x2, y2)


def normalize_bbox(
    pixel_bbox: list[float] | tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    """Convert absolute pixel coordinates [x1, y1, x2, y2] to [0, 1000] integers."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({image_width}, {image_height})")
    if len(pixel_bbox) != 4:
        raise ValueError(f"Expected pixel_bbox of length 4, got {len(pixel_bbox)}")

    px1, py1, px2, py2 = pixel_bbox
    x1 = max(0, min(BBOX_SCALE, round(px1 / image_width * BBOX_SCALE)))
    y1 = max(0, min(BBOX_SCALE, round(py1 / image_height * BBOX_SCALE)))
    x2 = max(0, min(BBOX_SCALE, round(px2 / image_width * BBOX_SCALE)))
    y2 = max(0, min(BBOX_SCALE, round(py2 / image_height * BBOX_SCALE)))
    return validate_normalized_bbox((x1, y1, x2, y2))


def denormalize_bbox(
    norm_bbox: list[int] | tuple[int, int, int, int],
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    """Convert [0, 1000] normalized bbox back to absolute pixel coordinates."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({image_width}, {image_height})")
    x1, y1, x2, y2 = validate_normalized_bbox(norm_bbox)
    return (
        x1 / BBOX_SCALE * image_width,
        y1 / BBOX_SCALE * image_height,
        x2 / BBOX_SCALE * image_width,
        y2 / BBOX_SCALE * image_height,
    )


@dataclass(frozen=True)
class EvidenceItem:
    """Single visual evidence anchor linking textual facts to an image region."""

    text: str = ""
    bbox: tuple[int, int, int, int] | None = None

    def __post_init__(self) -> None:
        if self.bbox is not None:
            validated = validate_normalized_bbox(self.bbox)
            object.__setattr__(self, "bbox", validated)
        if self.bbox is None and not self.text.strip():
            raise ValueError("EvidenceItem must specify at least a non-empty text or a valid bbox.")

    def to_xml(self) -> str:
        """Render as canonical <evidence bbox="[x1, y1, x2, y2]">text</evidence> tag."""
        clean_text = self.text.strip()
        if self.bbox is None:
            return f"<evidence>{clean_text}</evidence>"
        x1, y1, x2, y2 = self.bbox
        return f'<evidence bbox="[{x1}, {y1}, {x2}, {y2}]">{clean_text}</evidence>'


@dataclass
class RawSample:
    """Standardized input record ingested from heterogeneous open-source datasets."""

    sample_id: str
    source: str
    task_type: TaskType
    image_path: str
    image_size: tuple[int, int]
    question: str
    answer: str
    answer_aliases: list[str] = field(default_factory=list)
    evidences: list[EvidenceItem] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self) # 把一个 dataclass 实例递归转换成普通字典 dict，键是字段名，值是对应的字段值
        data["task_type"] = self.task_type.value
        return data


@dataclass
class CuratedSample(RawSample): # CuratedSample 继承了 RawSample 的所有字段，同时又增加了四个新字段。
    """Post-flywheel sample enriched with Pass@8 difficulty metadata and verified CoT."""

    cot_response: str | None = None
    pass_at_8: float | None = None
    difficulty_bucket: DifficultyBucket | None = None
    is_adversarial: bool = False

    def assign_difficulty_bucket(
        self,
        keep_min: float = 0.125,
        keep_max: float = 0.75,
    ) -> DifficultyBucket:
        """Bucket sample by Pass@8 accuracy for difficulty-aware curation."""
        if self.pass_at_8 is None:
            raise ValueError("pass_at_8 must be computed before bucketing.")
        if not (0.0 <= self.pass_at_8 <= 1.0):
            raise ValueError(f"pass_at_8 must be in [0, 1], got {self.pass_at_8}")

        if self.pass_at_8 < keep_min:
            self.difficulty_bucket = DifficultyBucket.IMPOSSIBLE_OR_NOISY
        elif self.pass_at_8 > keep_max:
            self.difficulty_bucket = DifficultyBucket.EASY
        else:
            self.difficulty_bucket = DifficultyBucket.MEDIUM_HARD
        return self.difficulty_bucket

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["difficulty_bucket"] = (
            self.difficulty_bucket.value if self.difficulty_bucket is not None else None
        )
        return data
