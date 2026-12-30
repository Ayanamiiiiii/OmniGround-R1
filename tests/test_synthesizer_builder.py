from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest
import json
from pathlib import Path
from unittest.mock import Mock
import random
import base64
import os
import sys
from PIL import Image

from omniground.data.synthesizer import (
    SynthesisConfig,
    verify_synthesized_cot,
    build_grounded_cot_prompt,
    build_adversarial_prompt,
    synthesize_grounded_cot_batch,
    synthesize_adversarial_sample,
    make_openai_compatible_api_fn,


)
from omniground.data.schema import (
    RawSample, 
    CuratedSample,
    TaskType,
    EvidenceItem,
    DifficultyBucket,
)
from omniground.data.provenance import (
    ProvenanceTracker
)

from omniground.data.builder import (
    BuildConfig,
    _filter_curated_cot_samples,
    _sample_general_replay,
    _to_general_replay,
    _finalize_sft_samples,
    _build_rl_pool,
    build_sft_and_rl_datasets,

)


# 编写一个测试样本构造函数，后续多个单元测试都会用到
def make_mock_sample() -> RawSample:
    """构造用于合成回检测试的模拟图表样本。"""
    return RawSample(
        sample_id="chartqa_001",
        source="chartqa",
        task_type=TaskType.NUMERIC_REASONING,
        image_path="mock_chart.jpg",
        image_size=(1000, 1000),
        question="营收同比增长了多少？",
        answer="33.75%",
    )

# 定义为一个可复用的模拟函数
def mock_grounded_api(image_path: str, prompt: str) -> str:
    """模拟教师模型返回合法的视觉证据响应。"""
    return (
        '<think>'
        '<evidence bbox="[250,250,500,750]">42.8M</evidence>'
        '</think>'
        '<answer>33.75%</answer>'
    )

##############################################

def test_synthesis_config_defaults() -> None:
    """验证合成配置的默认参数及最大调用次数。"""
    config = SynthesisConfig()

    assert config.model_name == "qwen-vl-max"
    assert config.budget_cap_cny == 80.0
    assert config.estimated_cost_per_call == 0.015
    assert config.numeric_rel_tol == 0.01
    assert config.require_bbox is True

    assert config.max_calls == 5333
    assert type(config.max_calls) is int

def test_synthesis_config_boundary() -> None:
    """验证合法边界、零容差和不足一次调用的预算。"""
    config = SynthesisConfig(
        budget_cap_cny=1.0,
        estimated_cost_per_call=0.5,
        numeric_rel_tol=0.0,
        require_bbox=False,
    )

    assert config.max_calls == 2
    assert config.numeric_rel_tol == 0.0
    assert config.require_bbox is False

    small_budget = SynthesisConfig(
        budget_cap_cny=0.01,
        estimated_cost_per_call=0.015,
    )

    assert small_budget.max_calls == 0

def test_synthesis_config_invalid_values() -> None:
    """验证非法数值、布尔值、NaN 和无穷值会被拒绝。"""
    invalid_values = [
        -1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
    ]

    for value in invalid_values:
        with pytest.raises(ValueError):
            SynthesisConfig(budget_cap_cny=value)

        with pytest.raises(ValueError):
            SynthesisConfig(estimated_cost_per_call=value)

        with pytest.raises(ValueError):
            SynthesisConfig(numeric_rel_tol=value)

    with pytest.raises(ValueError, match="预算"):
        SynthesisConfig(budget_cap_cny=0.0)

    with pytest.raises(ValueError, match="单次费用必须大于零"):
        SynthesisConfig(estimated_cost_per_call=0.0)

def test_synthesis_config_frozen() -> None:
    """验证配置对象不可修改，且证据框开关必须为布尔值。"""
    config = SynthesisConfig()

    with pytest.raises(FrozenInstanceError):
        config.budget_cap_cny = 1000.0

    with pytest.raises(ValueError, match="布尔值"):
        SynthesisConfig(require_bbox=1)

    with pytest.raises(ValueError, match="模型名称"):
        SynthesisConfig(model_name=None)

##########################################################
@pytest.mark.parametrize(
    ("response_text", "expected_reason"),
    [
        ("", "缺少思维链标签"),
        ("<answer>33.75%</answer>", "缺少思维链标签"),
        ("<think></think><answer>33.75%</answer>", "缺少思维链标签"),
        ("<think> \n\t </think><answer>33.75%</answer>", "缺少思维链标签"),
        ("<think>测试内容</think>", "缺少答案标签"),
        ("<think>测试</think><answer></answer>", "缺少答案标签"),
        ("<think>测试</think><answer> \n </answer>", "缺少答案标签"),
        ("<THINK>\n测试内容\n</THINK>", "缺少答案标签"),
    ],
)
def test_verify_required_tags(
    response_text: str,
    expected_reason: str,
) -> None:
    """验证必需标签缺失、空白、大小写及跨行匹配。"""
    sample = make_mock_sample()
    config = SynthesisConfig()

    result = verify_synthesized_cot(response_text, sample, config)

    assert result == (False, expected_reason, [])

########################################################

@pytest.mark.parametrize(
    "bbox_text",
    [
        "1200,0,1500,100",
        "500,100,500,200",
        "100,500,200,500",
        "800,100,200,500",
        "-10,0,200,500",
        "100,200,300",
        "100,200,300,400,500",
        "100.5,200,300,400",
        "abc,200,300,400",
        "100,,300,400",
    ],
)
def test_verify_invalid_bbox(bbox_text: str) -> None:
    """验证坐标越界、退化、数量错误和格式异常均会被拒绝。"""
    sample = make_mock_sample()
    config = SynthesisConfig()

    response = (
        f'<think><evidence bbox="[{bbox_text}]">42.8M</evidence></think>'
        '<answer>33.75%</answer>'
    )

    result = verify_synthesized_cot(response, sample, config)

    assert result == (False, "证据框坐标非法", [])

@pytest.mark.parametrize(
    "response",
    [
        "<think>测试内容</think><answer>33.75%</answer>",
        (
            '<think>测试内容</think>'
            '<answer>33.75%</answer>'
            '<evidence bbox="[100,200,300,400]">42.8M</evidence>'
        ),
    ],
)
def test_verify_missing_bbox(response: str) -> None:
    """验证缺少证据框及证据框位于思维链外部的情况。"""
    sample = make_mock_sample()
    config = SynthesisConfig(require_bbox=True)

    result = verify_synthesized_cot(response, sample, config)

    assert result == (False, "缺少视觉证据框", [])

@pytest.mark.parametrize("require_bbox", [True, False])
def test_verify_mixed_bbox(require_bbox: bool) -> None:
    """验证合法框与非法框同时出现时，必须拒绝整条样本。"""
    sample = make_mock_sample()
    config = SynthesisConfig(require_bbox=require_bbox)

    response = (
        '<think>'
        '<evidence bbox="[100,200,300,400]">42.8M</evidence>'
        '<evidence bbox="[abc,200,300,400]">32.0M</evidence>'
        '</think>'
        '<answer>33.75%</answer>'
    )

    result = verify_synthesized_cot(response, sample, config)

    assert result == (False, "证据框坐标非法", [])
#############################################
@pytest.mark.parametrize(
    ("answer", "rel_tol", "expected_ok"),
    [
        ("33.75%", 0.01, True),
        ("0.3375", 0.01, True),
        ("34%", 0.01, True),
        ("34%", 0.005, False),
        ("50%", 0.01, False),
    ],
)
def test_verify_answer_consistency(
    answer: str, rel_tol: float, expected_ok: bool
) -> None:
    """验证答案一致性、百分数转换及自定义数值容差。"""
    sample = make_mock_sample()
    config = SynthesisConfig(numeric_rel_tol=rel_tol)

    response = (
        '<think><evidence bbox="[250,250,500,750]">42.8M</evidence></think>'
        f'<answer>{answer}</answer>'
    )

    result = verify_synthesized_cot(response, sample, config)

    if expected_ok:
        evidence = EvidenceItem(text="42.8M", bbox=(250, 250, 500, 750))
        assert result == (True, "正常", [evidence])
    else:
        assert result == (False, "合成答案与真值矛盾", [])

def test_verify_answer_multiple_evidences() -> None:
    """验证多个合法证据框的坐标、文本及返回顺序。"""
    sample = make_mock_sample()
    config = SynthesisConfig()

    response = (
        '<think>\n'
        '<evidence bbox="[620, 185, 780, 410]"> 42.8M </evidence>\n'
        '<evidence bbox="[210, 260, 370, 410]">32.0M</evidence>\n'
        '</think>'
        '<answer>33.75%</answer>'
    )

    result = verify_synthesized_cot(response, sample, config)

    expected_evidences = [
        EvidenceItem(text="42.8M", bbox=(620, 185, 780, 410)),
        EvidenceItem(text="32.0M", bbox=(210, 260, 370, 410)),
    ]

    assert result == (True, "正常", expected_evidences)

def test_verify_answer_alias_without_bbox() -> None:
    """验证允许缺少证据框时仍须检查答案及别名。"""
    sample = make_mock_sample()
    config = SynthesisConfig(require_bbox=False)

    response = (
        "<think>图表摘要</think>"
        "<answer>百分之三十三点七五</answer>"
    )

    # 尚未提供答案别名，无法匹配
    result = verify_synthesized_cot(response, sample, config)

    assert result == (False, "合成答案与真值矛盾", [])

    # 添加合法的答案别名
    sample.answer_aliases = ["百分之三十三点七五"]

    result = verify_synthesized_cot(response, sample, config)

    assert result == (True, "正常", [])
############################################################
prompt = build_grounded_cot_prompt(sample)

print(prompt)

def test_build_grounded_cot_prompt_basic() -> None:
    """验证提示词包含原始问题、坐标约束及规定的标签结构。"""
    sample = make_mock_sample()
    sample.answer_aliases = ["百分之三十三点七五"]

    prompt = build_grounded_cot_prompt(sample)

    assert isinstance(prompt, str)
    assert sample.question in prompt
    assert "[0, 1000]" in prompt

    assert "<think>" in prompt
    assert "</think>" in prompt
    assert '<evidence bbox="[x1, y1, x2, y2]">' in prompt
    assert "</evidence>" in prompt
    assert "<answer>" in prompt
    assert "</answer>" in prompt

    assert sample.answer not in prompt
    assert sample.answer_aliases[0] not in prompt
    assert "【参考区域】" not in prompt

def test_build_grounded_cot_prompt_with_evidences() -> None:
    """验证已有坐标被正确加入提示词，且原始样本保持不变。"""
    sample = make_mock_sample()

    sample.evidences = [
        EvidenceItem(text="42.8M", bbox=(620, 185, 780, 410)),
        EvidenceItem(text="32.0M", bbox=(210, 260, 370, 410)),
        EvidenceItem(text="仅有文字的证据"),
    ]

    original = sample.to_dict()

    prompt = build_grounded_cot_prompt(sample)

    assert "[620, 185, 780, 410]" in prompt
    assert "[210, 260, 370, 410]" in prompt
    assert prompt.count("【参考区域】") == 2

    assert "42.8M" not in prompt
    assert "32.0M" not in prompt
    assert "仅有文字的证据" not in prompt
    assert "None" not in prompt

    assert sample.to_dict() == original

def test_build_grounded_cot_prompt_tag_order() -> None:
    """验证视觉证据位于思维链内部，答案位于思维链之后。"""
    sample = make_mock_sample()
    prompt = build_grounded_cot_prompt(sample)

    think_start = prompt.index("<think>")
    evidence_start = prompt.index("<evidence bbox=")
    evidence_end = prompt.index("</evidence>")
    think_end = prompt.index("</think>")
    answer_start = prompt.index("<answer>")
    answer_end = prompt.index("</answer>")

    assert think_start < evidence_start < evidence_end
    assert evidence_end < think_end
    assert think_end < answer_start < answer_end
############################################################
def test_build_adversarial_prompt_basic() -> None:
    """验证对抗提示词包含原始问题、扰动要求和坐标约束。"""
    sample = make_mock_sample()
    sample.answer_aliases = ["百分之三十三点七五"]

    original = sample.to_dict()

    prompt = build_adversarial_prompt(sample)

    assert isinstance(prompt, str)
    assert sample.question in prompt
    assert "数字" in prompt
    assert "实体" in prompt
    assert "属性" in prompt
    assert "[0, 1000]" in prompt
    assert "JSON" in prompt

    assert sample.answer not in prompt
    assert sample.answer_aliases[0] not in prompt
    assert sample.to_dict() == original

def test_build_adversarial_prompt_json_template() -> None:
    """验证提示词末尾的 JSON 模板能够被正确反序列化。"""
    sample = make_mock_sample()
    prompt = build_adversarial_prompt(sample)

    json_text = prompt.splitlines()[-1]
    template = json.loads(json_text)

    assert isinstance(template, dict)
    assert set(template) == {"misleading_question", "cot_response"}

    assert isinstance(template["misleading_question"], str)
    assert template["misleading_question"].strip()

    response = template["cot_response"]

    assert isinstance(response, str)
    assert response.startswith("<think>")
    assert '<evidence bbox="[x1, y1, x2, y2]">' in response
    assert "</evidence>" in response
    assert response.endswith("</think><answer>不一致</answer>")

def test_build_adversarial_prompt_dynamic_question() -> None:
    """验证不同样本的提示词相互独立。"""
    sample_a = make_mock_sample()
    sample_b = make_mock_sample()

    sample_a.question = "2025年的营收是多少？"
    sample_b.question = "商品的内存容量是多少？"

    prompt_a = build_adversarial_prompt(sample_a)
    prompt_b = build_adversarial_prompt(sample_b)

    assert sample_a.question in prompt_a
    assert sample_b.question in prompt_b

    assert sample_a.question not in prompt_b
    assert sample_b.question not in prompt_a

    assert prompt_a != prompt_b
#######################################################
def test_batch_rejection_paths(tmp_path: Path) -> None:
    """验证调用异常、回检失败、预算熔断及逐条血缘记录。"""
    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")
    config = SynthesisConfig(budget_cap_cny=0.03, estimated_cost_per_call=0.015)

    samples = []
    for name in ["A", "B", "C", "D"]:
        sample = make_mock_sample()
        sample.sample_id = name
        sample.image_path = f"{name}.jpg"
        samples.append(sample)

    called_paths: list[str] = []

    def mock_api(image_path: str, prompt: str) -> str:
        called_paths.append(image_path)
        if image_path == "A.jpg":
            raise RuntimeError("模拟网络超时")
        return "<answer>33.75%</answer>"

    results = synthesize_grounded_cot_batch(samples, mock_api, config, tracker)

    assert results == []
    assert called_paths == ["A.jpg", "B.jpg"]

    records = tracker.iter_records()
    assert len(records) == 4
    assert [r.sample_id for r in records] == ["A", "B", "C", "D"]

    assert [r.reason_code for r in records] == [
        "API调用失败",
        "缺少思维链标签",
        "超出预算熔断",
        "超出预算熔断",
    ]

    for record in records:
        assert record.stage == "L3_合成回检"
        assert record.decision == "rejected"

def test_batch_success_raw_sample(tmp_path: Path) -> None:
    """验证原始样本成功转换为独立的精选样本。"""
    sample = make_mock_sample()
    config = SynthesisConfig(model_name="mock-teacher")
    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")

    results = synthesize_grounded_cot_batch(
        [sample], mock_grounded_api, config, tracker
    )

    assert len(results) == 1

    curated = results[0]

    assert isinstance(curated, CuratedSample)
    assert curated is not sample
    assert curated.sample_id == sample.sample_id
    assert curated.task_type is sample.task_type
    assert curated.answer == sample.answer
    assert curated.cot_response == mock_grounded_api("", "")
    assert curated.metadata["teacher_model"] == "mock-teacher"
    assert curated.pass_at_8 is None
    assert curated.difficulty_bucket is None

    assert curated.evidences == [
        EvidenceItem(text="42.8M", bbox=(250, 250, 500, 750))
    ]

    records = tracker.iter_records()
    assert len(records) == 1
    assert records[0].sample_id == sample.sample_id
    assert records[0].stage == "L3_合成回检"
    assert records[0].decision == "kept"
    assert records[0].reason_code == "正常"

def test_batch_success_deepcopy(tmp_path: Path) -> None:
    """验证合成后的嵌套元数据与答案别名相互独立。"""
    sample = make_mock_sample()
    sample.metadata = {"scores": [80, 90]}
    sample.answer_aliases = ["0.3375"]
    sample.evidences = [EvidenceItem(text="原始证据")]

    original = sample.to_dict()

    config = SynthesisConfig()
    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")

    results = synthesize_grounded_cot_batch(
        [sample], mock_grounded_api, config, tracker
    )

    curated = results[0]

    assert sample.to_dict() == original
    assert curated.metadata["scores"] == [80, 90]
    assert curated.metadata is not sample.metadata
    assert curated.metadata["scores"] is not sample.metadata["scores"]

    # 主动修改新对象，检查是否影响原始输入
    curated.metadata["scores"].append(100)
    curated.answer_aliases.append("百分之三十三点七五")
    curated.evidences.clear()

    assert sample.to_dict() == original

def test_batch_success_preserve_l2(tmp_path: Path) -> None:
    """验证已有精选样本的正确率和难度分桶不会丢失。"""
    sample = CuratedSample(
        sample_id="chartqa_002",
        source="chartqa",
        task_type=TaskType.NUMERIC_REASONING,
        image_path="mock_chart.jpg",
        image_size=(1000, 1000),
        question="营收同比增长了多少？",
        answer="33.75%",
        pass_at_8=0.5,
        difficulty_bucket=DifficultyBucket.MEDIUM_HARD,
    )

    config = SynthesisConfig()
    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")

    results = synthesize_grounded_cot_batch(
        [sample], mock_grounded_api, config, tracker
    )

    assert len(results) == 1
    curated = results[0]

    assert curated is not sample
    assert curated.pass_at_8 == 0.5
    assert curated.difficulty_bucket is DifficultyBucket.MEDIUM_HARD
    assert curated.cot_response is not None

    assert sample.cot_response is None
    assert sample.evidences == []
    assert "teacher_model" not in sample.metadata
##############################################
def test_batch_integration(tmp_path: Path) -> None:
    """集成验证异常隔离、预算熔断、数据隔离和血缘漏斗。"""
    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")
    config = SynthesisConfig(budget_cap_cny=0.03, estimated_cost_per_call=0.015)

    # 构造四条相互独立的输入样本
    samples: list[RawSample] = []
    for name in ["A", "B", "C", "D"]:
        sample = make_mock_sample()
        sample.sample_id = name
        sample.image_path = f"{name}.jpg"
        sample.question = f"图{name}的营收同比增长了多少？"
        sample.metadata = {"scores": [80, 90]}
        samples.append(sample)

    original = [s.to_dict() for s in samples]
    calls: list[tuple[str, str]] = []

    def mock_api(image_path: str, prompt: str) -> str:
        calls.append((image_path, prompt))
        if image_path == "A.jpg":
            raise RuntimeError("模拟网络超时")
        return mock_grounded_api(image_path, prompt)

    results = synthesize_grounded_cot_batch(
        iter(samples), mock_api, config, tracker
    )
    # 验证实际调用次数及图片与提示词的对应关系
    assert calls == [
        ("A.jpg", build_grounded_cot_prompt(samples[0])),
        ("B.jpg", build_grounded_cot_prompt(samples[1])),
    ]

    assert [s.sample_id for s in results] == ["B"]
    assert results[0] is not samples[1]
    assert [s.to_dict() for s in samples] == original

    # 逐条检查血缘日志
    records = tracker.iter_records()
    assert [(r.sample_id, r.decision, r.reason_code) for r in records] == [
        ("A", "rejected", "API调用失败"),
        ("B", "kept", "正常"),
        ("C", "rejected", "超出预算熔断"),
        ("D", "rejected", "超出预算熔断"),
    ]

    # 验证漏斗统计与样本数量守恒
    report = tracker.summarize_funnel()
    stage = report["stages"]["L3_合成回检"]

    assert report["total_events"] == stage["total"] == len(samples)
    assert stage["kept"] == len(results) == 1
    assert stage["rejected"] == 3
    assert stage["retention_rate"] == 0.25
    assert stage["total"] == stage["kept"] + stage["rejected"]

    expected_reasons = {"API调用失败": 1, "超出预算熔断": 2}
    assert stage["rejection_reasons"] == expected_reasons
    assert report["rejections_by_source"] == {"chartqa": expected_reasons}
###################################################
def test_adversarial_api_failure() -> None:
    """验证教师模型调用失败时返回 None。"""
    sample = make_mock_sample()
    config = SynthesisConfig()

    api_fn = Mock(side_effect=RuntimeError("模拟网络超时"))

    result = synthesize_adversarial_sample(sample, api_fn, config)

    assert result is None

    api_fn.assert_called_once_with(
        sample.image_path,
        build_adversarial_prompt(sample),
    )

@pytest.mark.parametrize(
    "raw_text",
    [
        "",
        "普通的模型回答",
        '{"misleading_question": "测试问题"',
        "[]",
        "null",
        "123",
        "true",
        '"一段普通字符串"',
    ],
)
def test_adversarial_invalid_json(raw_text: str) -> None:
    """验证非法 JSON 和错误的顶层数据类型会被拒绝。"""
    sample = make_mock_sample()
    config = SynthesisConfig()

    api_fn = Mock(return_value=raw_text)

    result = synthesize_adversarial_sample(sample, api_fn, config)

    assert result is None
    api_fn.assert_called_once()

@pytest.mark.parametrize(
    "missing_key",
    ["misleading_question", "cot_response"],
)
def test_adversarial_missing_field(missing_key: str) -> None:
    """验证缺少任意必填字段时返回 None。"""
    sample = make_mock_sample()
    config = SynthesisConfig()

    data = {
        "misleading_question": "图中营收为48.2M，这一说法一致吗？",
        "cot_response": (
            '<think><evidence bbox="[100,200,300,400]">42.8M</evidence>'
            '</think><answer>不一致</answer>'
        ),
    }

    del data[missing_key]

    api_fn = Mock(return_value=json.dumps(data, ensure_ascii=False))

    result = synthesize_adversarial_sample(sample, api_fn, config)

    assert result is None

@pytest.mark.parametrize("field", ["misleading_question", "cot_response"])
@pytest.mark.parametrize("invalid_value", [None, 123, True, [], "", " \n\t "])
def test_adversarial_invalid_field(
    field: str,
    invalid_value: object,
) -> None:
    """验证必填字段的类型错误、空字符串及纯空白情况。"""
    sample = make_mock_sample()
    config = SynthesisConfig()

    data: dict[str, object] = {
        "misleading_question": "图中营收为48.2M，这一说法一致吗？",
        "cot_response": (
            '<think><evidence bbox="[100,200,300,400]">42.8M</evidence>'
            '</think><answer>不一致</answer>'
        ),
    }

    data[field] = invalid_value

    api_fn = Mock(return_value=json.dumps(data, ensure_ascii=False))

    result = synthesize_adversarial_sample(sample, api_fn, config)

    assert result is None
##############################################
def test_adversarial_success() -> None:
    """验证对抗样本构造、答案回检及证据提取。"""
    sample = make_mock_sample()
    sample.answer_aliases = ["0.3375"]
    original = sample.to_dict()
    config = SynthesisConfig()

    data = {
        "misleading_question": "营收同比增长38.75%，这一说法一致吗？",
        "cot_response": (
            '<think><evidence bbox="[100,200,300,400]">33.75%</evidence>'
            '图中标注为33.75%。</think><answer>不一致</answer>'
        ),
    }

    api_fn = Mock(return_value=json.dumps(data, ensure_ascii=False))
    result = synthesize_adversarial_sample(sample, api_fn, config)

    assert isinstance(result, CuratedSample)
    assert result.task_type == TaskType.ADVERSARIAL_VERIFY
    assert result.is_adversarial is True
    assert result.answer == "不一致"
    assert result.answer_aliases == []
    assert result.question == data["misleading_question"]
    assert result.cot_response == data["cot_response"]
    assert result.sample_id != sample.sample_id
    assert result.metadata["parent_sample_id"] == sample.sample_id
    assert result.evidences == [
        EvidenceItem(text="33.75%", bbox=(100, 200, 300, 400))
    ]
    assert sample.to_dict() == original
    api_fn.assert_called_once_with(sample.image_path, build_adversarial_prompt(sample))

@pytest.mark.parametrize(
    ("answer", "bbox"),
    [
        ("一致", "100,200,300,400"),
        ("33.75%", "100,200,300,400"),
        ("0.3375", "100,200,300,400"),
        ("不一致", "500,100,500,200"),
        ("不一致", "100,200,1200,400"),
    ],
)
def test_adversarial_verification_failure(
    answer: str,
    bbox: str,
) -> None:
    """验证错误答案、原题别名以及非法证据框被拒绝。"""
    sample = make_mock_sample()
    sample.answer_aliases = ["0.3375"]
    config = SynthesisConfig()

    data = {
        "misleading_question": "营收同比增长38.75%，这一说法一致吗？",
        "cot_response": (
            f'<think><evidence bbox="[{bbox}]">33.75%</evidence>'
            f'</think><answer>{answer}</answer>'
        ),
    }

    api_fn = Mock(return_value=json.dumps(data, ensure_ascii=False))
    result = synthesize_adversarial_sample(sample, api_fn, config)

    assert result is None
######################################################
def test_build_config_defaults() -> None:
    """验证打包配置的默认值与不可变性。"""
    config = BuildConfig()

    assert config.general_replay_ratio == 0.20
    assert config.sft_max_size is None
    assert config.seed == 42

    with pytest.raises(FrozenInstanceError):
        config.seed = 100


def test_build_config_boundary() -> None:
    """验证合法的参数边界。"""
    config = BuildConfig(
        general_replay_ratio=0.0,
        sft_max_size=1,
        seed=0,
    )

    assert config.general_replay_ratio == 0.0
    assert config.sft_max_size == 1
    assert config.seed == 0

    assert BuildConfig(general_replay_ratio=0.999).general_replay_ratio == 0.999
    assert BuildConfig(seed=-1).seed == -1

@pytest.mark.parametrize(
    "ratio",
    [
        -0.1,
        1.0,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        "0.2",
        None,
    ],
)
def test_build_config_invalid_ratio(ratio: object) -> None:
    """验证非法回放比例会被拒绝。"""
    with pytest.raises(ValueError, match="回放占比"):
        BuildConfig(general_replay_ratio=ratio)

@pytest.mark.parametrize(
    "size",
    [0, -1, 1.5, True, False, "3000", float("nan"), float("inf")],
)
def test_build_config_invalid_size(size: object) -> None:
    """验证非法 SFT 样本数量上限会被拒绝。"""
    with pytest.raises(ValueError, match="样本数量"):
        BuildConfig(sft_max_size=size)


@pytest.mark.parametrize(
    "seed",
    [True, False, 1.5, "42", None, float("nan")],
)
def test_build_config_invalid_seed(seed: object) -> None:
    """验证非法随机种子会被拒绝。"""
    with pytest.raises(ValueError, match="随机种子"):
        BuildConfig(seed=seed)

########################################################
def test_filter_curated_cot_samples(tmp_path: Path) -> None:
    """验证无效思维链过滤、候选顺序与拒绝日志。"""
    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")
    valid_cot = mock_grounded_api("mock_chart.jpg", "")

    cases = [
        ("A", valid_cot),
        ("B", None),
        ("C", ""),
        ("D", "  \n\t "),
        ("E", valid_cot),
    ]

    samples: list[CuratedSample] = []
    for sample_id, cot in cases:
        sample = CuratedSample(
            sample_id=sample_id,
            source="chartqa",
            task_type=TaskType.NUMERIC_REASONING,
            image_path="mock_chart.jpg",
            image_size=(1000, 1000),
            question="营收同比增长了多少？",
            answer="33.75%",
            cot_response=cot,
        )
        samples.append(sample)

    results = _filter_curated_cot_samples(iter(samples), tracker)

    assert [s.sample_id for s in results] == ["A", "E"]
    records = tracker.iter_records()

    assert len(records) == 3
    assert [r.sample_id for r in records] == ["B", "C", "D"]

    for record in records:
        assert record.source == "chartqa"
        assert record.stage == "L4_配比打包"
        assert record.decision == "rejected"
        assert record.reason_code == "缺少合成思维链"

    assert len(samples) == len(results) + len(records)

def test_filter_curated_cot_empty(tmp_path: Path) -> None:
    """验证空输入返回空列表，且不产生血缘日志。"""
    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")

    results = _filter_curated_cot_samples([], tracker)

    assert results == []
    assert tracker.iter_records() == []

########################################################################
@pytest.mark.parametrize(
    ("curated_count", "ratio", "available", "expected"),
    [
        (8, 0.2, 5, 2),
        (16, 0.2, 5, 4),
        (40, 0.2, 5, 5),
        (8, 0.0, 5, 0),
        (0, 0.2, 5, 0),
        (8, 0.2, 0, 0),
    ],
)
def test_sample_general_replay_count(
    curated_count: int,
    ratio: float,
    available: int,
    expected: int,
    tmp_path: Path,
) -> None:
    """验证回放抽样数量与供应不足等边界情况。"""
    config = BuildConfig(general_replay_ratio=ratio)
    rng = random.Random(config.seed)
    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")

    samples: list[RawSample] = []
    for i in range(available):
        sample = make_mock_sample()
        sample.sample_id = f"R{i}"
        sample.source = "replay_general"
        samples.append(sample)

    results = _sample_general_replay(
        iter(samples), curated_count, config, rng, tracker
    )

    assert len(results) == expected

    records = tracker.iter_records()

    assert len(records) == available - expected

    for record in records:
        assert record.source == "replay_general"
        assert record.stage == "L4_配比打包"
        assert record.decision == "rejected"
        assert record.reason_code == "配比截断降采样"

    selected_ids = {s.sample_id for s in results}
    rejected_ids = {r.sample_id for r in records}
    original_ids = {s.sample_id for s in samples}

    assert selected_ids.isdisjoint(rejected_ids)
    assert selected_ids | rejected_ids == original_ids

def test_sample_general_replay_reproducible(tmp_path: Path) -> None:
    """验证相同种子可复现，且不改变输入顺序和全局随机状态。"""
    config = BuildConfig(general_replay_ratio=0.2, seed=42)

    samples: list[RawSample] = []
    for i in range(10):
        sample = make_mock_sample()
        sample.sample_id = f"R{i}"
        samples.append(sample)

    original_ids = [s.sample_id for s in samples]
    original_state = random.getstate()

    tracker1 = ProvenanceTracker(tmp_path / "first.jsonl")
    tracker2 = ProvenanceTracker(tmp_path / "second.jsonl")

    results1 = _sample_general_replay(
        samples, 16, config, random.Random(config.seed), tracker1
    )
    results2 = _sample_general_replay(
        samples, 16, config, random.Random(config.seed), tracker2
    )

    assert len(results1) == 4
    assert [s.sample_id for s in results1] == [s.sample_id for s in results2]
    assert [s.sample_id for s in samples] == original_ids
    assert random.getstate() == original_state

###############################################################
def test_to_general_replay_raw() -> None:
    """验证原始样本能够正确转换为通用回放样本。"""
    sample = make_mock_sample()
    original = sample.to_dict()

    replay = _to_general_replay(sample)

    assert isinstance(replay, CuratedSample)
    assert replay is not sample

    assert replay.task_type is TaskType.GENERAL_REPLAY
    assert replay.sample_id == sample.sample_id
    assert replay.source == sample.source
    assert replay.image_path == sample.image_path
    assert replay.image_size == sample.image_size
    assert replay.question == sample.question
    assert replay.answer == sample.answer

    assert replay.cot_response is None
    assert replay.pass_at_8 is None
    assert replay.difficulty_bucket is None
    assert replay.is_adversarial is False

    assert sample.to_dict() == original

def test_to_general_replay_deepcopy() -> None:
    """验证转换后的可变字段不会与原始样本共享修改。"""
    sample = make_mock_sample()
    sample.answer_aliases = ["0.3375"]
    sample.metadata = {"scores": [80, 90]}
    sample.evidences = [
        EvidenceItem(text="33.75%", bbox=(100, 200, 300, 400))
    ]

    original = sample.to_dict()
    replay = _to_general_replay(sample)

    assert replay.answer_aliases == sample.answer_aliases
    assert replay.evidences == sample.evidences
    assert replay.metadata == sample.metadata

    replay.answer_aliases.append("百分之三十三点七五")
    replay.evidences.clear()
    replay.metadata["scores"].append(100)

    assert sample.to_dict() == original

def test_to_general_replay_curated() -> None:
    """验证已有的合成响应、正确率和难度信息得到保留。"""
    sample = CuratedSample(
        sample_id="chartqa_002",
        source="chartqa",
        task_type=TaskType.NUMERIC_REASONING,
        image_path="mock_chart.jpg",
        image_size=(1000, 1000),
        question="营收同比增长了多少？",
        answer="33.75%",
        cot_response=mock_grounded_api("mock_chart.jpg", ""),
        pass_at_8=0.5,
        difficulty_bucket=DifficultyBucket.MEDIUM_HARD,
        metadata={"scores": [80, 90]},
    )

    original = sample.to_dict()
    replay = _to_general_replay(sample)

    assert replay is not sample
    assert replay.task_type is TaskType.GENERAL_REPLAY
    assert replay.cot_response == sample.cot_response
    assert replay.pass_at_8 == 0.5
    assert replay.difficulty_bucket == DifficultyBucket.MEDIUM_HARD

    replay.metadata["scores"].append(100)

    assert sample.to_dict() == original
##############################################
def test_finalize_sft_samples_truncate(tmp_path: Path) -> None:
    """验证先打乱再截断，并为所有候选样本正确记账。"""
    config = BuildConfig(sft_max_size=2)
    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")

    rng = Mock(spec=random.Random)
    rng.shuffle.side_effect = list.reverse

    a = Mock(spec=CuratedSample, sample_id="A", source="chartqa")
    b = Mock(spec=CuratedSample, sample_id="B", source="chartqa")
    r = Mock(spec=CuratedSample, sample_id="R", source="replay_general")

    curated = [a, b]
    replay = [r]

    results = _finalize_sft_samples(
        curated, replay, config, rng, tracker
    )

    assert [s.sample_id for s in results] == ["R", "B"]
    assert curated == [a, b]
    assert replay == [r]
    rng.shuffle.assert_called_once()
    records = tracker.iter_records()

    assert len(records) == 3

    for record in records:
        assert record.stage == "L4_配比打包"

    assert [(r.sample_id, r.decision, r.reason_code) for r in records] == [
        ("R", "kept", "进入SFT训练集"),
        ("B", "kept", "进入SFT训练集"),
        ("A", "rejected", "配比截断降采样"),
    ]

    report = tracker.summarize_funnel()
    stage = report["stages"]["L4_配比打包"]

    assert stage["total"] == 3
    assert stage["kept"] == 2
    assert stage["rejected"] == 1
    assert stage["retention_rate"] == 0.6667

@pytest.mark.parametrize(
    ("limit", "expected"),
    [
        (None, 3),
        (1, 1),
        (2, 2),
        (3, 3),
        (100, 3),
    ],
)
def test_finalize_sft_samples_boundary(
    limit: int | None,
    expected: int,
    tmp_path: Path,
) -> None:
    """验证未设置上限、恰好达到上限及超过上限等情况。"""
    config = BuildConfig(sft_max_size=limit)
    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")
    rng = random.Random(config.seed)

    samples = [
        Mock(spec=CuratedSample, sample_id=f"S{i}", source="chartqa")
        for i in range(3)
    ]

    results = _finalize_sft_samples(samples, [], config, rng, tracker)

    assert len(results) == expected

    stage = tracker.summarize_funnel()["stages"]["L4_配比打包"]

    assert stage["total"] == 3
    assert stage["kept"] == expected
    assert stage["rejected"] == 3 - expected

def test_finalize_sft_samples_empty(tmp_path: Path) -> None:
    """验证两个输入列表都为空时不产生血缘日志。"""
    config = BuildConfig()
    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")
    rng = random.Random(config.seed)

    results = _finalize_sft_samples([], [], config, rng, tracker)

    assert results == []
    assert tracker.iter_records() == []
###################################################
def test_build_rl_pool_overlap(tmp_path: Path) -> None:
    """验证 SFT 与 RL 题库隔离以及血缘日志。"""
    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")

    sft_samples = [
        Mock(spec=CuratedSample, sample_id="A", source="chartqa"),
        Mock(spec=CuratedSample, sample_id="B", source="chartqa"),
    ]

    rl_candidates = [
        Mock(spec=RawSample, sample_id="B", source="chartqa"),
        Mock(spec=RawSample, sample_id="C", source="docvqa"),
        Mock(spec=CuratedSample, sample_id="D", source="chartqa"),
    ]

    rl_pool = _build_rl_pool(sft_samples, iter(rl_candidates), tracker)

    assert [s.sample_id for s in rl_pool] == ["C", "D"]

    sft_ids = {s.sample_id for s in sft_samples}
    rl_ids = {s.sample_id for s in rl_pool}

    assert sft_ids.isdisjoint(rl_ids)
    records = tracker.iter_records()

    assert len(records) == 3

    for record in records:
        assert record.stage == "L4_配比打包"

    assert [(r.sample_id, r.decision, r.reason_code) for r in records] == [
        ("B", "rejected", "与SFT训练集重叠隔离"),
        ("C", "kept", "进入RL题库"),
        ("D", "kept", "进入RL题库"),
    ]

    stage = tracker.summarize_funnel()["stages"]["L4_配比打包"]

    assert stage["total"] == 3
    assert stage["kept"] == 2
    assert stage["rejected"] == 1
    assert stage["retention_rate"] == 0.6667
    assert stage["rejection_reasons"] == {"与SFT训练集重叠隔离": 1}

@pytest.mark.parametrize(
    ("sft_ids", "candidate_ids", "expected_ids"),
    [
        ([], [], []),
        ([], ["A", "B"], ["A", "B"]),
        (["A", "B"], [], []),
        (["A", "B"], ["A", "B"], []),
        (["A", "B"], ["C", "D"], ["C", "D"]),
    ],
)
def test_build_rl_pool_boundary(
    sft_ids: list[str],
    candidate_ids: list[str],
    expected_ids: list[str],
    tmp_path: Path,
) -> None:
    """验证空输入、全部重叠和完全不重叠的情况。"""
    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")

    sft_samples = [
        Mock(spec=CuratedSample, sample_id=sid, source="chartqa")
        for sid in sft_ids
    ]

    candidates = [
        Mock(spec=RawSample, sample_id=sid, source="chartqa")
        for sid in candidate_ids
    ]

    results = _build_rl_pool(sft_samples, candidates, tracker)

    assert [s.sample_id for s in results] == expected_ids
    assert len(tracker.iter_records()) == len(candidate_ids)

###########################################
def test_build_sft_and_rl_datasets_basic(tmp_path: Path) -> None:
    """验证完整的数据集构建流程、回放配比和题库隔离。"""
    config = BuildConfig(general_replay_ratio=0.2, seed=42)
    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")

    # 构造8条有效的精选样本
    curated: list[CuratedSample] = []
    for i in range(8):
        sample = CuratedSample(
            sample_id=f"S{i}",
            source="chartqa",
            task_type=TaskType.NUMERIC_REASONING,
            image_path="mock_chart.jpg",
            image_size=(1000, 1000),
            question="营收同比增长了多少？",
            answer="33.75%",
            cot_response=mock_grounded_api("mock_chart.jpg", ""),
        )
        curated.append(sample)

    # 构造5条通用回放样本
    replay: list[RawSample] = []
    for i in range(5):
        raw = make_mock_sample()
        raw.sample_id = f"R{i}"
        raw.source = "replay_general"
        replay.append(raw)
    # 构造3条RL候选，其中S0与精选样本重叠
    rl_candidates: list[RawSample] = []
    for sid in ["S0", "X", "Y"]:
        candidate = make_mock_sample()
        candidate.sample_id = sid
        rl_candidates.append(candidate)

    sft_samples, rl_pool = build_sft_and_rl_datasets(
        curated,
        replay,
        rl_candidates,
        config,
        tracker,
    )

    assert len(sft_samples) == 10
    assert len(rl_pool) == 2

    assert all(isinstance(s, CuratedSample) for s in sft_samples)

    replay_ids = {
        s.sample_id
        for s in sft_samples
        if s.task_type == TaskType.GENERAL_REPLAY
    }

    assert len(replay_ids) == 2
    assert len(replay_ids) / len(sft_samples) == 0.2

    sft_ids = {s.sample_id for s in sft_samples}
    rl_ids = {s.sample_id for s in rl_pool}

    assert replay_ids.issubset({s.sample_id for s in replay})
    assert sft_ids == {s.sample_id for s in curated} | replay_ids
    assert rl_ids == {"X", "Y"}
    assert sft_ids.isdisjoint(rl_ids)
    report = tracker.summarize_funnel()
    stage = report["stages"]["L4_配比打包"]

    assert report["total_events"] == 16
    assert stage["total"] == 16
    assert stage["kept"] == 12
    assert stage["rejected"] == 4
    assert stage["retention_rate"] == 0.75

    assert stage["rejection_reasons"] == {
        "配比截断降采样": 3,
        "与SFT训练集重叠隔离": 1,
    }

    assert stage["total"] == stage["kept"] + stage["rejected"]
    assert stage["kept"] == len(sft_samples) + len(rl_pool)
    tracker2 = ProvenanceTracker(tmp_path / "second.jsonl")

    sft_samples2, rl_pool2 = build_sft_and_rl_datasets(
        iter(curated),
        iter(replay),
        iter(rl_candidates),
        config,
        tracker2,
    )

    assert sft_samples2 == sft_samples
    assert rl_pool2 == rl_pool

    assert tracker2.summarize_funnel() == tracker.summarize_funnel()

############################################################
# 集成测试
def test_l3_to_l4_integration(tmp_path: Path) -> None:
    """集成验证 L3 合成回检与 L4 数据集打包的完整流程。"""
    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")

    # 构造9条独立的原始样本
    raw_samples: list[RawSample] = []
    for i in range(9):
        sample = make_mock_sample()
        sample.sample_id = f"S{i}"
        sample.image_path = f"S{i}.jpg"
        raw_samples.append(sample)

    # 模拟前8次成功，第9次缺少思维链标签
    valid_cot = mock_grounded_api("mock_chart.jpg", "")
    responses = [valid_cot] * 8 + ["<answer>33.75%</answer>"]
    api_fn = Mock(side_effect=responses)

    curated = synthesize_grounded_cot_batch(
        samples=raw_samples,
        api_fn=api_fn,
        config=SynthesisConfig(),
        tracker=tracker,
    )

    assert api_fn.call_count == 9
    assert len(curated) == 8
    assert [s.sample_id for s in curated] == [f"S{i}" for i in range(8)]
    # 构造3条通用回放样本
    replay_samples: list[RawSample] = []
    for i in range(3):
        sample = make_mock_sample()
        sample.sample_id = f"R{i}"
        sample.source = "replay_general"
        replay_samples.append(sample)

    # RL候选覆盖所有有效原始样本与回放候选
    rl_candidates = raw_samples[:8] + replay_samples

    build_config = BuildConfig(
        general_replay_ratio=0.2,
        sft_max_size=9,
        seed=42,
    )

    sft_samples, rl_pool = build_sft_and_rl_datasets(
        curated_cot_samples=curated,
        general_replay_samples=replay_samples,
        rl_candidate_samples=rl_candidates,
        config=build_config,
        tracker=tracker,
    )
    sft_ids = {s.sample_id for s in sft_samples}
    rl_ids = {s.sample_id for s in rl_pool}
    candidate_ids = {s.sample_id for s in rl_candidates}

    assert len(sft_samples) == len(sft_ids) == 9
    assert len(rl_pool) == len(rl_ids) == 2

    # 验证零重叠以及样本守恒
    assert sft_ids.isdisjoint(rl_ids)
    assert rl_ids == candidate_ids - sft_ids
    assert sft_ids | rl_ids == candidate_ids

    # L3拒绝的样本不能进入本次SFT训练集
    assert "S8" not in sft_ids

    # 验证精选样本的合成响应与证据没有丢失
    for sample in sft_samples:
        assert isinstance(sample, CuratedSample)

        if sample.sample_id.startswith("S"):
            assert sample.cot_response == valid_cot
            assert sample.evidences == [
                EvidenceItem(text="42.8M", bbox=(250, 250, 500, 750))
            ]
        else:
            assert sample.task_type == TaskType.GENERAL_REPLAY
    report = tracker.summarize_funnel()

    l3 = report["stages"]["L3_合成回检"]
    l4 = report["stages"]["L4_配比打包"]

    assert report["total_events"] == 31

    assert l3["total"] == 9
    assert l3["kept"] == 8
    assert l3["rejected"] == 1
    assert l3["retention_rate"] == 0.8889

    assert l3["rejection_reasons"] == {
        "缺少思维链标签": 1,
    }

    assert l4["total"] == 22
    assert l4["kept"] == 11
    assert l4["rejected"] == 11
    assert l4["retention_rate"] == 0.5

    assert l4["rejection_reasons"] == {
        "配比截断降采样": 2,
        "与SFT训练集重叠隔离": 9,
    }

    assert l4["kept"] == len(sft_samples) + len(rl_pool)
    assert report["total_events"] == l3["total"] + l4["total"]
#########################################################
def test_openai_adapter_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证适配器的图片编码、请求构造和响应提取。"""
    image_path = tmp_path / "mock.jpg"
    Image.new("RGB", (100, 100), "white").save(image_path)

    fake_sdk = Mock()
    client = fake_sdk.OpenAI.return_value

    choice = Mock()
    choice.message.content = "模拟视觉模型回答"
    client.chat.completions.create.return_value = Mock(choices=[choice])

    monkeypatch.setitem(sys.modules, "openai", fake_sdk)
    monkeypatch.setattr(os, "environ", {
        "OPENAI_API_KEY": "YOUR_API_KEY_HERE",
        "OPENAI_BASE_URL": "https://example.invalid/v1",
    })

    api_fn = make_openai_compatible_api_fn("mock-vision-model")

    assert callable(api_fn)
    client.chat.completions.create.assert_not_called()

    result = api_fn(str(image_path), "请描述图片")

    assert result == "模拟视觉模型回答"
    client.chat.completions.create.assert_called_once()
    fake_sdk.OpenAI.assert_called_once_with(
        api_key="YOUR_API_KEY_HERE",
        base_url="https://example.invalid/v1",
        max_retries=0,
    )

    kwargs = client.chat.completions.create.call_args.kwargs

    assert kwargs["model"] == "mock-vision-model"

    message = kwargs["messages"][0]

    assert message["role"] == "user"

    content = message["content"]

    assert content[0]["type"] == "image_url"
    assert content[1] == {"type": "text", "text": "请描述图片"}

    image_url = content[0]["image_url"]["url"]

    assert image_url.startswith("data:image/jpeg;base64,")

    encoded = image_url.split(",", 1)[1]

    assert base64.b64decode(encoded) == image_path.read_bytes()

@pytest.mark.parametrize("invalid_text", [None, "", "  \n\t "])
def test_openai_adapter_invalid_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    invalid_text: str | None,
) -> None:
    """验证模型返回空内容时抛出异常。"""
    image_path = tmp_path / "mock.jpg"
    Image.new("RGB", (100, 100), "white").save(image_path)

    fake_sdk = Mock()
    client = fake_sdk.OpenAI.return_value

    choice = Mock()
    choice.message.content = invalid_text
    client.chat.completions.create.return_value = Mock(choices=[choice])

    monkeypatch.setitem(sys.modules, "openai", fake_sdk)
    monkeypatch.setattr(os, "environ", {
        "OPENAI_API_KEY": "YOUR_API_KEY_HERE",
        "OPENAI_BASE_URL": "https://example.invalid/v1",
    })

    api_fn = make_openai_compatible_api_fn()

    with pytest.raises(ValueError, match="有效的文本响应"):
        api_fn(str(image_path), "测试问题")

def test_openai_adapter_api_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证接口超时异常能够交给上层合成函数处理。"""
    image_path = tmp_path / "mock.jpg"
    Image.new("RGB", (100, 100), "white").save(image_path)

    fake_sdk = Mock()
    client = fake_sdk.OpenAI.return_value

    client.chat.completions.create.side_effect = RuntimeError("模拟网络超时")

    monkeypatch.setitem(sys.modules, "openai", fake_sdk)
    monkeypatch.setattr(os, "environ", {
        "OPENAI_API_KEY": "YOUR_API_KEY_HERE",
        "OPENAI_BASE_URL": "https://example.invalid/v1",
    })

    api_fn = make_openai_compatible_api_fn()

    with pytest.raises(RuntimeError, match="模拟网络超时"):
        api_fn(str(image_path), "测试问题")

    client.chat.completions.create.assert_called_once()
