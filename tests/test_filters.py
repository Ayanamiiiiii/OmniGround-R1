from __future__ import annotations

from omniground.data.filters import HygieneConfig, check_image_geometry, compute_laplacian_variance
from pathlib import Path
from PIL import Image, ImageFilter
from omniground.data.filters import compute_phash_hex
from omniground.data.filters import hamming_distance_hex

from omniground.data.filters import run_l1_hygiene_filter
from omniground.data.schema import RawSample, TaskType
from omniground.data.provenance import ProvenanceTracker




def test_image_geometry() -> None:
    config = HygieneConfig()

    assert check_image_geometry(800, 600, config) == (True, "正常")

    assert check_image_geometry(0, 600, config) == (False, "图片尺寸非法")
    assert check_image_geometry(800, -1, config) == (False, "图片尺寸非法")

    assert check_image_geometry(32, 32, config) == (False, "图片尺寸过小")

    assert check_image_geometry(1000, 100, config) == (False, "长宽比异常")
    assert check_image_geometry(100, 1000, config) == (False, "长宽比异常")


def test_geometry_boundaries() -> None:
    config = HygieneConfig()

    assert check_image_geometry(64, 64, config) == (True, "正常")
    assert check_image_geometry(63, 64, config) == (False, "图片尺寸过小")
    assert check_image_geometry(384, 64, config) == (True, "正常")
    assert check_image_geometry(385, 64, config) == (False, "长宽比异常")

###################################################################################
def test_laplacian_variance(tmp_path: Path) -> None:
    """验证纯色图、清晰边缘图和模糊图的拉普拉斯方差。"""

    image = Image.new("L", (64, 64), 0)
    plain_path = tmp_path / "纯色图片.png"
    image.save(plain_path)

    assert compute_laplacian_variance(plain_path) == 0.0, "纯色图方差应为零"

    # 将图片右半部分填充为浅灰色
    image.paste(200, (32, 0, 64, 64))
    sharp_path = tmp_path / "清晰图片.png"
    image.save(sharp_path)

    sharp_score = compute_laplacian_variance(sharp_path)
    assert type(sharp_score) is float, "返回值应为原生浮点数"
    assert sharp_score == 1250.0, "清晰图片的方差计算错误"

    # 对同一张图片进行高斯模糊
    blurred = image.filter(ImageFilter.GaussianBlur(radius=4))
    blur_path = tmp_path / "模糊图片.png"
    blurred.save(blur_path)

    blur_score = compute_laplacian_variance(blur_path)
    assert blur_score < sharp_score, "模糊后的图片方差应该降低"
###################################################################################
def test_compute_phash_hex(tmp_path: Path) -> None:
    """验证感知哈希的类型、长度、格式和计算一致性。"""

    # 创建一张纯黑色图片
    image = Image.new("RGB", (64, 64), "black")
    black_path = tmp_path / "纯黑图片.png"
    image.save(black_path)

    black_hash = compute_phash_hex(black_path)

    assert isinstance(black_hash, str), "哈希值应该是字符串"
    assert len(black_hash) == 16, "哈希值长度应该为16"
    assert black_hash == "0000000000000000", "纯黑图片哈希值错误"

    # 创建一张具有明显明暗分界的图片
    image.paste((255, 255, 255), (32, 0, 64, 64)) #[RBG],(左上右下)
    edge_path = tmp_path / "黑白分界图片.png"
    image.save(edge_path)

    edge_hash = compute_phash_hex(edge_path)

    assert edge_hash != black_hash, "这两张测试图片的哈希值应该不同"
    assert len(edge_hash) == 16, "哈希值长度错误"
    assert compute_phash_hex(str(edge_path)) == edge_hash, "重复计算结果应该一致"

    for char in edge_hash:
        assert char in "0123456789abcdef", "哈希值包含非法字符"

###################################################################################
def test_hamming_distance_hex() -> None:
    """验证汉明距离的计算结果以及边界条件。"""

    h1 = "0000000000000000"
    h2 = "0000000000000001"
    h3 = "000000000000000f"
    h4 = "ffffffffffffffff"
    h5 = "000000000000001f"

    assert hamming_distance_hex(h1, h1) == 0, "相同哈希的距离应为0"
    assert hamming_distance_hex(h1, h2) == 1, "只有一个二进制位不同"
    assert hamming_distance_hex(h1, h3) == 4, "汉明距离应为4"
    assert hamming_distance_hex(h1, h5) == 5, "汉明距离应为5"
    assert hamming_distance_hex(h1, h4) == 64, "所有二进制位均不同"

    assert hamming_distance_hex(h2, h3) == 3, "非零哈希之间的距离计算错误"
    assert hamming_distance_hex(h3, h2) == 3, "汉明距离应满足对称性"

###################################################################################
def test_l1_decode_failure(tmp_path: Path) -> None:
    """验证图片缺失和损坏时能正确拒绝并记录日志。"""

    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")
    config = HygieneConfig()

    missing_path = tmp_path / "缺失图片.png"
    broken_path = tmp_path / "损坏图片.png"
    broken_path.write_bytes(b"\x00\xff\x01\x02")

    samples: list[RawSample] = []

    for path in [missing_path, broken_path]:
        sample = RawSample(
            sample_id=path.stem,
            source="chartqa",
            task_type=TaskType.GROUNDED_QA,
            image_path=str(path),
            image_size=(800, 600),
            question="图片中的数字是多少？",
            answer="100",
        )
        samples.append(sample)

    result = run_l1_hygiene_filter(samples, config, tracker)
    records = tracker.iter_records()

    assert result == [], "异常图片不应该被保留"
    assert len(records) == 2, "两条异常样本应该产生两条记录"

    for sample, record in zip(samples, records):
        assert record.sample_id == sample.sample_id, "样本编号不匹配"
        assert record.stage == "L1_卫生过滤", "过滤阶段错误"
        assert record.decision == "rejected", "异常图片应该被拒绝"
        assert record.reason_code == "图片缺失或损坏", "拒绝原因错误"

###################################################################################
def test_l1_geometry_failure(tmp_path: Path) -> None:
    """验证几何检查使用真实图片尺寸，并正确记录拒绝原因。"""

    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")
    config = HygieneConfig()
    samples: list[RawSample] = []

    sizes = [(32, 32), (1000, 100)]

    for width, height in sizes:
        path = tmp_path / f"{width}x{height}.png"
        Image.new("RGB", (width, height), "white").save(path)

        sample = RawSample(
            sample_id=path.stem,
            source="chartqa",
            task_type=TaskType.GROUNDED_QA,
            image_path=str(path),
            image_size=(800, 600),  # 故意填写错误的尺寸
            question="图片中的数字是多少？",
            answer="100",
        )
        samples.append(sample)

    result = run_l1_hygiene_filter(samples, config, tracker)
    records = tracker.iter_records()

    assert result == [], "尺寸异常的图片不应被保留"
    assert len(records) == 2, "每条样本应该只记录一次"

    assert records[0].reason_code == "图片尺寸过小"
    assert records[1].reason_code == "长宽比异常"

    for sample, size, record in zip(samples, sizes, records):
        assert record.sample_id == sample.sample_id, "样本编号错误"
        assert record.stage == "L1_卫生过滤", "过滤阶段错误"
        assert record.decision == "rejected", "应该拒绝该样本"
        assert record.metrics == {"width": size[0], "height": size[1]}, "真实尺寸错误"
########################################################################
def test_l1_blur_failure(tmp_path: Path) -> None:
    """验证纯色图片会在模糊度检查阶段被拒绝。"""

    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")
    config = HygieneConfig()

    # 创建一张尺寸合格的纯白图片
    path = tmp_path / "纯白图片.png"
    Image.new("RGB", (128, 128), "white").save(path)

    sample = RawSample(
        sample_id="chartqa_001",
        source="chartqa",
        task_type=TaskType.GROUNDED_QA,
        image_path=str(path),
        image_size=(128, 128),
        question="图片中的数字是多少？",
        answer="100",
    )

    result = run_l1_hygiene_filter([sample], config, tracker)
    records = tracker.iter_records()

    assert result == [], "纯色图片不应该被保留"
    assert len(records) == 1, "每条样本只能记录一次"

    record = records[0]

    assert record.sample_id == sample.sample_id, "样本编号错误"
    assert record.source == sample.source, "数据来源错误"
    assert record.stage == "L1_卫生过滤", "过滤阶段错误"
    assert record.decision == "rejected", "应该拒绝该图片"
    assert record.reason_code == "图像过于模糊", "拒绝原因错误"
    assert record.metrics == {"laplacian_var": 0.0, "threshold": 45.0}, "指标错误"
###############################################################
def test_l1_phash_dedup(tmp_path: Path) -> None:
    """验证感知哈希去重及按输入顺序保留第一张图片。"""

    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")
    config = HygieneConfig()

    # 创建一张具有明显黑白边界的图片
    image = Image.new("RGB", (128, 128), "black")
    image.paste((255, 255, 255), (64, 0, 128, 128))

    path_a = tmp_path / "原始图片.png"
    image.save(path_a)

    # 轻微修改一个像素
    image.putpixel((0, 0), (0, 0, 1))
    path_b = tmp_path / "近重复图片.png"
    image.save(path_b)

    samples: list[RawSample] = []

    for path in [path_a, path_b]:
        sample = RawSample(
            sample_id=path.stem,
            source="chartqa",
            task_type=TaskType.GROUNDED_QA,
            image_path=str(path),
            image_size=(800, 600),
            question="图片中有什么？",
            answer="黑白分界",
        )
        samples.append(sample)

    result = run_l1_hygiene_filter(samples, config, tracker)
    records = tracker.iter_records()


    # 验证保留结果
    assert len(result) == 1, "应该只保留第一张图片"
    assert result[0].sample_id == "原始图片"
    assert result[0].image_size == (128, 128), "应该使用真实尺寸"

    # 验证没有修改调用者传入的原始对象
    assert samples[0].image_size == (800, 600)
    assert samples[1].image_size == (800, 600)
    assert result[0] is not samples[0], "保留样本应该是新对象"

    # 验证每条样本只产生一次记录
    assert len(records) == 2, "日志数量错误"

    assert records[0].decision == "kept"
    assert records[0].stage == "L1_卫生过滤"
    assert records[0].reason_code == "正常"

    assert records[1].decision == "rejected"
    assert records[1].stage == "L1_卫生过滤"
    assert records[1].reason_code == "图像近重复"

    metrics = records[1].metrics
    assert metrics["duplicate_of"] == "原始图片"
    assert 0 <= metrics["hamming_distance"] <= 4

############################################
    # 创建测试图片
def test_l1_funnel(tmp_path: Path) -> None:
    """验证完整图像清洗流水线的漏斗统计结果。"""

    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")
    config = HygieneConfig()

    # 创建损坏的图片文件，缺失图片则无需创建
    (tmp_path / "损坏.png").write_bytes(b"\x00\xff\x01")

    # 创建几何尺寸不合格的图片
    Image.new("RGB", (32, 32), "white").save(tmp_path / "小图.png")
    Image.new("RGB", (1000, 100), "white").save(tmp_path / "横幅.png")

    # 创建纯色图片
    Image.new("RGB", (128, 128), "white").save(tmp_path / "模糊.png")

    # 创建清晰的黑白线条图
    image = Image.new("RGB", (128, 128), "white")

    for x in range(8, 128, 16):
        image.paste((0, 0, 0), (x, 0, x + 4, 128))

    image.save(tmp_path / "正常.png")
    image.save(tmp_path / "重复.png")


    # 构建样本并清洗
    names = ["缺失", "损坏", "小图", "横幅", "模糊", "正常", "重复"]

    samples: list[RawSample] = []

    for name in names:
        sample = RawSample(
            sample_id=name,
            source="chartqa",
            task_type=TaskType.GROUNDED_QA,
            image_path=str(tmp_path / f"{name}.png"),
            image_size=(800, 600),
            question="图片中的内容是什么？",
            answer="测试答案",
        )
        samples.append(sample)

    # 执行完整过滤流水线
    result = run_l1_hygiene_filter(samples, config, tracker)

    # 获取统计报告
    report = tracker.summarize_funnel()
    stages = report["stages"]
    # 验证统计结果
        # 验证整体结果
    assert len(result) == 1, "应该只保留一张图片"
    assert result[0].sample_id == "正常", "保留的图片错误"
    assert report["total_events"] == 7, "日志总数量错误"

       # 验证所有清洗事件均属于同一个L1阶段
    assert set(stages) == {"L1_卫生过滤"}, "清洗阶段名称错误"

    l1 = stages["L1_卫生过滤"]

    # 验证整体漏斗统计
    assert l1["total"] == 7, "样本总数量错误"
    assert l1["kept"] == 1, "保留数量错误"
    assert l1["rejected"] == 6, "拒绝数量错误"
    assert l1["retention_rate"] == 0.1429, "留存率计算错误"

    # 验证每一种拒绝原因的数量
    expected_reasons = {
        "图片缺失或损坏": 2,
        "图片尺寸过小": 1,
        "长宽比异常": 1,
        "图像过于模糊": 1,
        "图像近重复": 1,
    }

    assert l1["rejection_reasons"] == expected_reasons, "拒绝原因统计错误"

    # 验证按数据来源统计的拒绝原因
    assert report["rejections_by_source"] == {"chartqa": expected_reasons}


    records = tracker.iter_records()
    assert [record.sample_id for record in records] == names, "存在漏记或重复记录"
##############################################################
def test_summarize_funnel(tmp_path: Path) -> None:
    """验证漏斗统计、拒绝原因及不同数据来源的分类计数。"""

    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")
    stage = "L1_卫生过滤"

    # 手动构造四条日志
    tracker.log("001", "chartqa", stage, "kept", "正常")
    tracker.log("002", "chartqa", stage, "rejected", "图片尺寸过小")
    tracker.log("003", "chartqa", stage, "rejected", "图片尺寸过小")
    tracker.log("004", "docvqa", stage, "rejected", "图像过于模糊")

    report = tracker.summarize_funnel()
    l1 = report["stages"][stage]

    assert report["total_events"] == 4
    assert l1["total"] == 4
    assert l1["kept"] == 1
    assert l1["rejected"] == 3
    assert l1["retention_rate"] == 0.25

    assert l1["rejection_reasons"] == {
        "图片尺寸过小": 2,
        "图像过于模糊": 1,
    }

    assert report["rejections_by_source"] == {
        "chartqa": {"图片尺寸过小": 2},
        "docvqa": {"图像过于模糊": 1},
    }
