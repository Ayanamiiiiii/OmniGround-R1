from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest
from pathlib import Path
from PIL import Image

from omniground.data.filters import HygieneConfig, run_l1_hygiene_filter
from omniground.data.provenance import ProvenanceTracker
from omniground.data.schema import (
    CuratedSample,
    DifficultyBucket,
    RawSample,
    TaskType
)

from omniground.data.pass_at_k import (
    MiningConfig,
    normalize_answer_text,
    parse_numeric_value,
    is_prediction_correct,
    score_sample_rollouts,
    run_l2_difficulty_mining,
    _score_and_bucket_sample,

)

# 构建测试样本
def make_score_sample() -> RawSample:
    """创建用于验证单样本评分逻辑的模拟样本。"""
    return RawSample(
        sample_id="chartqa_001",
        source="chartqa",
        task_type=TaskType.NUMERIC_REASONING,
        image_path="mock.png",
        image_size=(640, 480),
        question="该商品的销量是多少件？",
        answer="1000",
        answer_aliases=["一千"],
    )

############################################################ 

def test_mining_config_defaults() -> None:
    """验证默认配置参数。"""
    config = MiningConfig()

    assert config.num_rollouts_k == 8
    assert config.keep_min_pass_rate == 0.125
    assert config.keep_max_pass_rate == 0.75
    assert config.numeric_rel_tol == 0.01


def test_mining_config_boundary() -> None:
    """验证采样次数的最小合法边界。"""
    config = MiningConfig(num_rollouts_k=1)
    assert config.num_rollouts_k == 1


def test_mining_config_invalid_k() -> None:
    """验证非法采样次数会抛出异常。"""
    for k in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="采样次数"):
            MiningConfig(num_rollouts_k=k)


def test_mining_config_frozen() -> None:
    """验证配置对象不可修改。"""
    config = MiningConfig()

    with pytest.raises(FrozenInstanceError):
        config.num_rollouts_k = 16

########################################################################
def test_normalize_answer_text_basic() -> None:
    """验证大小写转换、首尾空白清理和连续空白压缩。"""
    assert normalize_answer_text("  HELLO  ") == "hello"
    assert normalize_answer_text("New    York") == "new york"
    assert normalize_answer_text("Hello\n\tWorld") == "hello world"


def test_normalize_answer_text_punctuation() -> None:
    """验证末尾中英文标点清理，并保留数值信息。"""
    assert normalize_answer_text("Beijing.") == "beijing"
    assert normalize_answer_text("北京市。") == "北京市"
    assert normalize_answer_text("Yes!!!") == "yes"
    assert normalize_answer_text("New York 。") == "new york"
    assert normalize_answer_text("33.75%.") == "33.75%"
    assert normalize_answer_text("-1,234.50。") == "-1,234.50"


def test_normalize_answer_text_empty() -> None:
    """验证空字符串、纯空白和纯标点输入。"""
    assert normalize_answer_text("") == ""
    assert normalize_answer_text("   \n\t") == ""
    assert normalize_answer_text("。！？") == ""

########################################################## 
def test_parse_numeric_value_basic() -> None:
    """验证普通数值、千分位数字和货币金额解析。"""
    assert parse_numeric_value("1000") == 1000.0
    assert parse_numeric_value("1,234.5") == 1234.5
    assert parse_numeric_value("-1,234.50") == -1234.5
    assert parse_numeric_value("$42.8") == 42.8
    assert parse_numeric_value("￥99") == 99.0
    assert parse_numeric_value("0") == 0.0


def test_parse_numeric_value_percent() -> None:
    """验证百分数与对应小数的等价性。"""
    assert parse_numeric_value("33.75%") == pytest.approx(0.3375) # 允许浮点计算产生的微小精度误差。
    assert parse_numeric_value("0.3375") == pytest.approx(0.3375)
    assert parse_numeric_value("-20%") == pytest.approx(-0.2)
    assert parse_numeric_value("0%") == 0.0
    assert parse_numeric_value("100%") == 1.0


def test_parse_numeric_value_invalid() -> None:
    """验证非法格式、非数值文本和非有限数值。"""
    for text in ("", "Beijing", "1,2,3", "50%%", "NaN", "inf", "-inf"):
        assert parse_numeric_value(text) is None
##############################################################
def test_is_prediction_correct_text() -> None:
    """验证文本标准化、答案标签提取和多别名匹配。"""
    assert is_prediction_correct("  BEIJING. ", "Beijing")
    assert is_prediction_correct("New    York", "new york")
    assert is_prediction_correct("NYC", "New York", ["纽约", "NYC"])
    assert not is_prediction_correct("London", "Beijing")


def test_is_prediction_correct_answer_tag() -> None:
    """验证仅使用最终答案标签中的内容进行评判。"""
    prediction = "<think>最初认为是100</think><answer>\n200\n</answer>"

    assert is_prediction_correct(prediction, "200")
    assert not is_prediction_correct(prediction, "100")


def test_is_prediction_correct_numeric() -> None:
    """验证数值容差、百分数等价性和相对误差边界。"""
    assert is_prediction_correct("1,000", "1005")
    assert not is_prediction_correct("1000", "1020")
    assert is_prediction_correct("33.75%", "0.3375")
    assert is_prediction_correct("1010", "1000")
    assert not is_prediction_correct("1011", "1000")
    assert not is_prediction_correct("1005", "1000", rel_tol=0.001)


def test_is_prediction_correct_zero() -> None:
    """验证标准答案为零时的绝对误差边界。"""
    assert is_prediction_correct("0.0", "0")
    assert is_prediction_correct("1e-9", "0")
    assert not is_prediction_correct("1e-8", "0")
    assert not is_prediction_correct("Beijing", "0")

##################################################################
def test_score_sample_rollouts_basic() -> None:
    """验证正确次数、正确率、别名匹配和自定义容差。"""
    sample = make_score_sample()
    predictions = ["1,000", "<answer>一千</answer>", "1005", "800"]

    config = MiningConfig(num_rollouts_k=4)
    assert score_sample_rollouts(sample, predictions, config) == (0.75, 3)

    strict_config = MiningConfig(num_rollouts_k=4, numeric_rel_tol=0.0)
    assert score_sample_rollouts(sample, predictions, strict_config) == (0.5, 2)


def test_score_sample_rollouts_boundary() -> None:
    """验证全部正确和全部错误两种边界情况。"""
    sample = make_score_sample()
    config = MiningConfig()

    assert score_sample_rollouts(sample, ["1000"] * 8, config) == (1.0, 8)
    assert score_sample_rollouts(sample, ["800"] * 8, config) == (0.0, 0)


def test_score_sample_rollouts_invalid_length() -> None:
    """验证回答数量与配置采样次数不一致时抛出异常。"""
    sample = make_score_sample()
    config = MiningConfig(num_rollouts_k=4)

    for n in (0, 3, 5):
        with pytest.raises(ValueError, match="回答数量"):
            score_sample_rollouts(sample, ["1000"] * n, config)

##########################################################
# 测试空输入不能调用模型
def test_l2_empty_samples(tmp_path: Path) -> None:
    """验证空输入直接返回，且不会调用模型采样器。"""
    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")
    config = MiningConfig()

    def mock_rollout(samples: list[RawSample], k: int) -> list[list[str]]:
        raise AssertionError("空样本列表不应该调用采样器")

    result = run_l2_difficulty_mining([], mock_rollout, config, tracker)

    assert result == []
    assert tracker.iter_records() == []

# 测试回答组数与样本数量不匹配
def test_l2_invalid_prediction_groups(tmp_path: Path) -> None:
    """验证采样器返回的回答组数与样本数量不一致时抛出异常。"""
    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")
    config = MiningConfig(num_rollouts_k=4)

    sample_1 = make_score_sample()
    sample_2 = make_score_sample()
    sample_2.sample_id = "chartqa_002"
    samples = [sample_1, sample_2]

    def mock_rollout(batch: list[RawSample], k: int) -> list[list[str]]:
        assert batch == samples
        assert k == 4
        return [["1000"] * k]

    with pytest.raises(ValueError, match="回答组数"):
        run_l2_difficulty_mining(iter(samples), mock_rollout, config, tracker)

    assert tracker.iter_records() == []

#######################################################################
def test_score_and_bucket_sample_boundary() -> None:
    """验证三类难度及中难区间的上下界。"""
    sample = make_score_sample()
    config = MiningConfig()

    cases = [
        (0, DifficultyBucket.IMPOSSIBLE_OR_NOISY),
        (1, DifficultyBucket.MEDIUM_HARD),
        (6, DifficultyBucket.MEDIUM_HARD),
        (7, DifficultyBucket.EASY),
        (8, DifficultyBucket.EASY),
    ]

    for count, expected_bucket in cases:
        predictions = ["1000"] * count + ["800"] * (8 - count)

        curated, correct_count = _score_and_bucket_sample(
            sample, predictions, config
        )

        assert isinstance(curated, CuratedSample)
        assert correct_count == count
        assert curated.pass_at_8 == count / 8
        assert curated.difficulty_bucket == expected_bucket

def test_score_and_bucket_sample_no_side_effect() -> None:
    """验证加工后的样本与原始样本之间不存在可变数据污染。"""
    sample = make_score_sample()
    sample.metadata = {"scores": [80, 90]}
    config = MiningConfig()

    predictions = ["1000"] * 4 + ["800"] * 4

    curated, _ = _score_and_bucket_sample(sample, predictions, config)

    assert curated is not sample
    assert curated.sample_id == sample.sample_id
    assert curated.answer_aliases == sample.answer_aliases
    assert curated.metadata == sample.metadata

    # 主动修改新样本中的可变字段
    curated.answer_aliases.append("1000件")
    curated.metadata["scores"].append(100)

    # 原始样本必须保持不变
    assert sample.answer_aliases == ["一千"]
    assert sample.metadata == {"scores": [80, 90]}
    assert not hasattr(sample, "pass_at_8")
#######################################################################

# 用于test1.2最后一个函数的测试
# 构建四条样本与模拟回答
def test_l2_difficulty_mining_funnel(tmp_path: Path) -> None:
    """验证三类难度筛选、血缘记录和 L2 漏斗统计。"""
    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")
    config = MiningConfig()

    samples = []
    for sample_id in ["A", "B", "C", "D"]:
        sample = make_score_sample()
        sample.sample_id = sample_id
        samples.append(sample)

    def mock_rollout(batch: list[RawSample], k: int) -> list[list[str]]:
        assert len(batch) == 4
        assert k == 8

        return [
            ["800"] * 8,
            ["1000"] * 1 + ["800"] * 7,
            ["1000"] * 6 + ["800"] * 2,
            ["1000"] * 7 + ["800"] * 1,
        ]

    result = run_l2_difficulty_mining(samples, mock_rollout, config, tracker)

    # 验证返回结果与漏斗统计
        # 验证只有两条中难样本被保留
    assert len(result) == 2
    assert result[0].sample_id == "B"
    assert result[1].sample_id == "C"
    assert result[0].pass_at_8 == 0.125
    assert result[1].pass_at_8 == 0.75

    # 验证每条样本恰好记录一次
    records = tracker.iter_records()
    assert len(records) == 4
    assert [record.sample_id for record in records] == ["A", "B", "C", "D"]

    for record, count in zip(records, [0, 1, 6, 7]):
        assert record.stage == "L2_难度挖掘"
        assert record.metrics == {
            "pass_at_k": count / 8,
            "correct_count": count,
            "k": 8,
        }

    assert records[1].reason_code == "中难黄金样本"
    assert records[2].reason_code == "中难黄金样本"

    # 验证整体漏斗统计
    stage = tracker.summarize_funnel()["stages"]["L2_难度挖掘"]

    assert stage["total"] == 4
    assert stage["kept"] == 2
    assert stage["rejected"] == 2
    assert stage["retention_rate"] == 0.5
    assert stage["rejection_reasons"] == {
        "样本过难或疑似脏标签": 1,
        "样本过于简单": 1,
    }

################################################################
def test_l1_l2_funnel(tmp_path: Path) -> None:
    """验证 L1 卫生过滤与 L2 难度挖掘的两级清洗漏斗。"""
    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")

    # 构造四张具有不同空间结构的清晰图片
    positions = [
        ("A", 0, 0),
        ("B", 88, 0),
        ("C", 0, 88),
        ("D", 88, 88),
    ]

    for name, x, y in positions:
        image = Image.new("L", (128, 128), 0)
        image.paste(255, (x, y, x + 40, y + 40))
        image.save(tmp_path / f"{name}.png")

    # 构造一张尺寸过小的图片
    Image.new("L", (32, 32), 0).save(tmp_path / "E.png")

    # 复用已有的样本构造函数
    samples = []
    for name in ["A", "E", "B", "C", "D"]:
        sample = make_score_sample()
        sample.sample_id = name
        sample.image_path = str(tmp_path / f"{name}.png")
        samples.append(sample)

# 串联L1 L2

    # 执行真实的 L1 图像质量过滤
    l1_result = run_l1_hygiene_filter(samples, HygieneConfig(), tracker)

    assert [s.sample_id for s in l1_result] == ["A", "B", "C", "D"]

    # 模拟模型对通过 L1 的样本进行采样
    def mock_rollout(batch: list[RawSample], k: int) -> list[list[str]]:
        assert [s.sample_id for s in batch] == ["A", "B", "C", "D"]
        assert k == 8

        return [
            ["800"] * 8,
            ["1000"] * 1 + ["800"] * 7,
            ["1000"] * 6 + ["800"] * 2,
            ["1000"] * 7 + ["800"] * 1,
        ]

    # 将 L1 的真实输出直接交给 L2，复用同一个追踪器
    l2_result = run_l2_difficulty_mining(
        l1_result, mock_rollout, MiningConfig(), tracker
    )

    assert [s.sample_id for s in l2_result] == ["B", "C"]
    assert l2_result[0].image_size == (128, 128)
    assert l2_result[1].image_size == (128, 128)
    assert samples[2].image_size == (640, 480)

# 验证完整漏斗统计
    # 获取两个阶段共用的漏斗报告
    report = tracker.summarize_funnel()
    stages = report["stages"]

    assert report["total_events"] == 9
    assert set(stages) == {"L1_卫生过滤", "L2_难度挖掘"}

    l1 = stages["L1_卫生过滤"]
    l2 = stages["L2_难度挖掘"]

    # 验证 L1 阶段
    assert l1["total"] == 5
    assert l1["kept"] == 4
    assert l1["rejected"] == 1
    assert l1["retention_rate"] == 0.8
    assert l1["rejection_reasons"] == {"图片尺寸过小": 1}

    # 验证 L2 阶段
    assert l2["total"] == 4
    assert l2["kept"] == 2
    assert l2["rejected"] == 2
    assert l2["retention_rate"] == 0.5
    assert l2["rejection_reasons"] == {
        "样本过难或疑似脏标签": 1,
        "样本过于简单": 1,
    }

    # 验证阶段之间的数据衔接和整体留存率
    assert l1["kept"] == l2["total"]
    assert len(l2_result) / len(samples) == 0.4
