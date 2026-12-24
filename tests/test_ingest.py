from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image
import json

from omniground.data.ingest import (
    save_standardized_image,
    adapt_chartqa_record,
    adapt_docvqa_record,
    adapt_visual_cot_record,
    filter_eval_leakage,
    save_samples_jsonl,
    load_raw_samples_jsonl
)
from omniground.data.schema import (
    RawSample, 
    TaskType, 
    EvidenceItem,
    CuratedSample,
    DifficultyBucket

)
from omniground.data.filters import compute_phash_hex
from omniground.data.provenance import ProvenanceTracker


def test_save_standardized_image(tmp_path: Path) -> None:
    """验证大图缩小、小图不放大以及颜色模式转换。"""
    large = Image.new("RGBA", (2560, 1280))
    path = tmp_path / "images" / "large.jpg"

    size = save_standardized_image(large, path)

    assert size == (1280, 640)
    assert path.exists()

    with Image.open(path) as saved:
        saved.load()
        assert saved.size == (1280, 640)
        assert saved.mode == "RGB"
        assert saved.format == "JPEG"

    small = Image.new("RGB", (400, 300))
    size = save_standardized_image(small, tmp_path / "small.jpg")

    assert size == (400, 300)
    assert large.size == (2560, 1280)
    assert large.mode == "RGBA"

def test_save_standardized_image_invalid_config(tmp_path: Path) -> None:
    """验证非法的最大长边和压缩质量会被拒绝。"""
    image = Image.new("RGB", (400, 300))
    path = tmp_path / "invalid.jpg"

    with pytest.raises(ValueError, match="最大长边"):
        save_standardized_image(image, path, max_long_edge=0)

    with pytest.raises(ValueError, match="压缩质量"):
        save_standardized_image(image, path, jpeg_quality=96)

    with pytest.raises(ValueError, match="压缩质量"):
        save_standardized_image(image, path, jpeg_quality=0)

    assert not path.exists()
####################################################
def test_adapt_chartqa_string_label(tmp_path: Path) -> None:
    """验证字符串答案、字段映射和图片尺寸。"""
    record = {
        "image": Image.new("RGB", (2560, 1280)),
        "query": " 今年的增长率是多少？ ",
        "label": "33.75%",
    }

    sample = adapt_chartqa_record(record, 7, tmp_path)

    assert isinstance(sample, RawSample)
    assert sample.sample_id == "chartqa_000007"
    assert sample.source == "chartqa"
    assert sample.task_type == TaskType.NUMERIC_REASONING
    assert sample.question == "今年的增长率是多少？"
    assert sample.answer == "33.75%"
    assert sample.answer_aliases == []
    assert sample.image_size == (1280, 640)
    assert Path(sample.image_path).exists()

def test_adapt_chartqa_list_label(tmp_path: Path) -> None:
    """验证主答案、别名拆分和原始数据保护。"""
    record = {
        "image": Image.new("RGB", (800, 400)),
        "query": "今年的增长率是多少？",
        "label": [" 33.75% ", "0.3375", "33.750%"],
    }

    sample = adapt_chartqa_record(record, 12, tmp_path, max_long_edge=400)

    assert sample.answer == "33.75%"
    assert sample.answer_aliases == ["0.3375", "33.750%"]
    assert sample.image_size == (400, 200)
    assert sample.evidences == []

    assert record["label"] == [" 33.75% ", "0.3375", "33.750%"]

def test_adapt_chartqa_missing_fields(tmp_path: Path) -> None:
    """验证 ChartQA 缺少关键字段时主动报错且不保存图片。"""
    record = {
        "image": Image.new("RGB", (400, 300)),
        "query": "增长率是多少？",
        "label": "33.75%",
    }

    for key, message in [
        ("image", "图片"),
        ("query", "问题"),
        ("label", "答案"),
    ]:
        invalid = record.copy()
        del invalid[key]

        with pytest.raises(ValueError, match=message):
            adapt_chartqa_record(invalid, 1, tmp_path)

    assert not (tmp_path / "chartqa_000001.jpg").exists()

##################################################
def test_adapt_docvqa_record(tmp_path: Path) -> None:
    """验证答案去重、空白清理、顺序保留和字段映射。"""
    record = {
        "image": Image.new("RGB", (2000, 1000)),
        "question": " 该公司成立于哪一年？ ",
        "answers": [" ", "1998年", "1998", " 1998年 ", "", "1998"],
    }

    sample = adapt_docvqa_record(record, 15, tmp_path)

    assert isinstance(sample, RawSample)
    assert sample.sample_id == "docvqa_000015"
    assert sample.source == "docvqa"
    assert sample.task_type == TaskType.GROUNDED_QA
    assert sample.question == "该公司成立于哪一年？"

    assert sample.answer == "1998年"
    assert sample.answer_aliases == ["1998"]

    assert sample.image_size == (1280, 640)
    assert Path(sample.image_path).exists()

    assert record["answers"] == [" ", "1998年", "1998", " 1998年 ", "", "1998"]

def test_adapt_docvqa_invalid_answers(tmp_path: Path) -> None:
    """验证空答案、非法类型和清洗后无有效答案的情况。"""
    record = {
        "image": Image.new("RGB", (400, 300)),
        "question": "该公司成立于哪一年？",
    }

    invalid_answers = [
        None,
        [],
        "1998",
        ["", "  ", "\t"],
        ["1998", None],
        [1998],
    ]

    for answers in invalid_answers:
        record["answers"] = answers

        with pytest.raises(ValueError, match="答案"):
            adapt_docvqa_record(record, 1, tmp_path)

    assert not (tmp_path / "docvqa_000001.jpg").exists()
##################################################
def test_visual_cot_bbox(tmp_path: Path) -> None:
    """验证原图坐标归一化与图片缩放后的尺度不变性。"""
    image = Image.new("RGB", (2000, 1000), "white")
    image.paste((0, 0, 255), (500, 250, 1000, 750))

    record = {
        "image": image,
        "question": "矩形是什么颜色？",
        "answer": "蓝色",
        "bbox": [500, 250, 1000, 750],
    }

    sample = adapt_visual_cot_record(record, 3, tmp_path)

    assert sample.sample_id == "visual_cot_000003"
    assert sample.source == "visual_cot"
    assert sample.task_type == TaskType.GROUNDED_QA
    assert sample.image_size == (1280, 640)
    assert sample.answer == "蓝色"

    assert len(sample.evidences) == 1
    assert isinstance(sample.evidences[0], EvidenceItem)
    assert sample.evidences[0].bbox == (250, 250, 500, 750)

    with Image.open(sample.image_path) as saved:
        assert saved.size == (1280, 640)

    assert record["bbox"] == [500, 250, 1000, 750]
    assert image.size == (2000, 1000)

def test_visual_cot_without_bbox(tmp_path: Path) -> None:
    """验证没有证据框时仍能生成合法样本。"""
    record = {
        "image": Image.new("RGB", (800, 400), "white"),
        "question": "图片背景是什么颜色？",
        "answer": "白色",
    }

    sample = adapt_visual_cot_record(record, 4, tmp_path)

    assert sample.evidences == []
    assert sample.image_size == (800, 400)
    assert sample.answer == "白色"
    assert Path(sample.image_path).exists()

def test_visual_cot_invalid_bbox(tmp_path: Path) -> None:
    """验证非法证据框会触发异常且不会保存图片。"""
    record = {
        "image": Image.new("RGB", (1000, 1000)),
        "question": "图片中有什么？",
        "answer": "矩形",
    }

    invalid_boxes = [
        [],
        [100, 200, 300],
        [100, 200, 100, 400],
        [300, 200, 100, 400],
        [100, 400, 300, 200],
    ]

    for bbox in invalid_boxes:
        record["bbox"] = bbox

        with pytest.raises(ValueError, match="证据框"):
            adapt_visual_cot_record(record, 5, tmp_path)

    assert not (tmp_path / "visual_cot_000005.jpg").exists()

##################################################
def test_filter_eval_leakage(tmp_path: Path) -> None:
    """验证跨集近重复过滤、阈值边界和漏斗统计。"""
    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")

    white = Image.new("RGB", (128, 128), "white")
    black = Image.new("RGB", (128, 128), "black")

    record_a = {"image": white, "query": "背景颜色？", "label": "白色"}
    record_b = {"image": black, "query": "背景颜色？", "label": "黑色"}

    sample_a = adapt_chartqa_record(record_a, 1, tmp_path)
    sample_b = adapt_chartqa_record(record_b, 2, tmp_path)

    assert compute_phash_hex(sample_a.image_path) == "8000000000000000"
    assert compute_phash_hex(sample_b.image_path) == "0000000000000000"

    eval_phashes = iter(["000000000000000f"])

    result = filter_eval_leakage(
        [sample_a, sample_b], eval_phashes, 4, tracker
    )

    assert result == [sample_a]

    records = tracker.iter_records()
    assert len(records) == 2
    assert records[0].decision == "kept"
    assert records[0].reason_code == "正常"

    assert records[1].decision == "rejected"
    assert records[1].reason_code == "评测集近重复泄漏"
    assert records[1].metrics == {"hamming_distance": 4}
    
    # 验证防泄漏阶段的漏斗统计
    report = tracker.summarize_funnel()

    assert report["total_events"] == 2
    assert set(report["stages"]) == {"L1_防泄漏隔离"}

    stage = report["stages"]["L1_防泄漏隔离"]

    assert stage["total"] == 2
    assert stage["kept"] == 1
    assert stage["rejected"] == 1
    assert stage["retention_rate"] == 0.5
    assert stage["rejection_reasons"] == {"评测集近重复泄漏": 1}


def test_filter_eval_leakage_exact_match(tmp_path: Path) -> None:
    """验证完全重复的图片只产生一条拒绝日志。"""
    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")

    image = Image.new("RGB", (128, 128), "black")
    image.paste((255, 255, 255), (0, 0, 40, 40))

    record = {
        "image": image,
        "query": "有几个白色方块？",
        "label": "1",
    }

    sample = adapt_chartqa_record(record, 1, tmp_path)
    phash = compute_phash_hex(sample.image_path)

    result = filter_eval_leakage([sample], [phash, phash], 0, tracker)

    assert result == []

    records = tracker.iter_records()
    assert len(records) == 1
    assert records[0].decision == "rejected"
    assert records[0].metrics == {"hamming_distance": 0}

##################################################
def test_save_samples_jsonl(tmp_path: Path) -> None:
    """验证原始样本和精选样本的 JSONL 序列化。"""
    raw = RawSample(
        sample_id="visual_cot_000001",
        source="visual_cot",
        task_type=TaskType.GROUNDED_QA,
        image_path="images/001.jpg",
        image_size=(1280, 640),
        question="矩形是什么颜色？",
        answer="蓝色",
        evidences=[EvidenceItem(bbox=(250, 250, 500, 750))],
    )

    curated = CuratedSample(
        sample_id="chartqa_000002",
        source="chartqa",
        task_type=TaskType.NUMERIC_REASONING,
        image_path="images/002.jpg",
        image_size=(800, 400),
        question="增长率是多少？",
        answer="33.75%",
        pass_at_8=0.5,
        difficulty_bucket=DifficultyBucket.MEDIUM_HARD,
    )
    path = tmp_path / "processed" / "samples.jsonl"
    count = save_samples_jsonl(iter([raw, curated]), path)

    assert count == 2
    assert path.exists()

    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    assert len(lines) == 2
    assert "蓝色" in text
    assert "增长率是多少？" in text

    first = json.loads(lines[0])
    second = json.loads(lines[1])

    assert first["sample_id"] == "visual_cot_000001"
    assert first["task_type"] == "grounded_qa"
    assert first["image_size"] == [1280, 640]
    assert first["evidences"][0]["bbox"] == [250, 250, 500, 750]

    assert second["sample_id"] == "chartqa_000002"
    assert second["pass_at_8"] == 0.5
    assert second["difficulty_bucket"] == "medium_hard"

def test_save_samples_jsonl_empty(tmp_path: Path) -> None:
    """验证空输入返回零，并覆盖已有文件内容。"""
    path = tmp_path / "empty.jsonl"

    path.write_text("旧数据\n", encoding="utf-8")

    count = save_samples_jsonl([], str(path))

    assert count == 0
    assert path.exists()
    assert path.read_text(encoding="utf-8") == ""
############################################################
def test_load_raw_samples_jsonl_round_trip(tmp_path: Path) -> None:
    """验证样本经过保存和读取后，所有字段及关键类型保持一致。"""
    original = RawSample(
        sample_id="visual_cot_000001",
        source="visual_cot",
        task_type=TaskType.GROUNDED_QA,
        image_path="images/001.jpg",
        image_size=(1280, 640),
        question="矩形是什么颜色？",
        answer="蓝色",
        answer_aliases=["蓝", "blue"],
        evidences=[
            EvidenceItem(text="蓝色", bbox=(250, 250, 500, 750)),
            EvidenceItem(text="图例"),
        ],
        metadata={"doc_id": "001", "page_no": 2},
    )

    path = tmp_path / "samples.jsonl"

    assert save_samples_jsonl([original], path) == 1

    restored = load_raw_samples_jsonl(path)

    assert len(restored) == 1
    assert restored[0] == original
    assert restored[0] is not original

    sample = restored[0]

    assert isinstance(sample, RawSample)
    assert isinstance(sample.task_type, TaskType)
    assert isinstance(sample.image_size, tuple)

    assert len(sample.evidences) == 2
    assert isinstance(sample.evidences[0], EvidenceItem)
    assert isinstance(sample.evidences[0].bbox, tuple)
    assert sample.evidences[0].bbox == (250, 250, 500, 750)
    assert sample.evidences[1].bbox is None

    assert sample.answer_aliases == ["蓝", "blue"]
    assert sample.metadata == {"doc_id": "001", "page_no": 2}

def test_load_raw_samples_jsonl_empty(tmp_path: Path) -> None:
    """验证空 JSONL 文件返回空列表。"""
    path = tmp_path / "empty.jsonl"

    save_samples_jsonl([], path)

    result = load_raw_samples_jsonl(str(path))

    assert result == []

def test_load_raw_samples_jsonl_invalid_line(tmp_path: Path) -> None:
    """验证损坏的 JSON 数据能够准确报告异常行号。"""
    path = tmp_path / "invalid.jsonl"

    sample = RawSample(
        sample_id="docvqa_000001",
        source="docvqa",
        task_type=TaskType.GROUNDED_QA,
        image_path="images/001.jpg",
        image_size=(800, 400),
        question="成立年份？",
        answer="1998",
    )

    save_samples_jsonl([sample], path)

    with path.open("a", encoding="utf-8") as file:
        file.write('{"sample_id": "broken"\n')

    with pytest.raises(ValueError, match="第2行"):
        load_raw_samples_jsonl(path)

