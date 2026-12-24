"""Week 1 Task 1: L1 Multimodal Image Hygiene & Deduplication Filters.

This module intentionally defines clean interfaces and specifications for hands-on
implementation (see learning/CURRENT_TASK.md for exact requirements & edge cases).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable
import numpy as np
from PIL import Image
# import cv2
import imagehash

from .provenance import ProvenanceTracker
from .schema import RawSample

# 创建一个“不可变”的数据类实例
@dataclass(frozen=True)
class HygieneConfig:
    """从 configs/data_pipeline.yaml 加载了配置阈值。"""

    min_short_edge: int = 64 # 图片最短边允许的最小像素数
    max_long_edge: int = 1280 # 图片最长边允许的最大像素数
    max_aspect_ratio: float = 6.0 # 图片允许的最大长宽比
    min_laplacian_var: float = 45.0 # 最小允许的拉普拉斯方差
    phash_hamming_threshold: int = 4 # 最小的汉明距离阈值


def compute_laplacian_variance(image_path: str | Path) -> float:
    """计算灰度拉普拉斯方差，以此作为清晰度指标。 

    数值越高，图像越清晰；若数值低于min_laplacian_var，则表明图像严重模糊或无法辨认。
    """
    # 打开图像，并转成灰度值，精度上升
    with Image.open(image_path) as img:
        gray = np.array(img.convert('L'), dtype=np.float64)
    # 在gray周围填充一圈大小变为[H+2, W+2]
    paded = np.pad(gray, 1, mode='reflect')
    
    # 获得所有像素的上下左右对应像素
    up = paded[:-2, 1:-1] # 最后两行最左边一列和最右边一列不要
    down = paded[2:,1:-1]
    left = paded[1:-1, :-2]
    right = paded[1:-1, 2:]

    # 拉普拉斯响应
    lapulasi = -4 * gray + up + down + left + right

    # 计算整个方差
    var = lapulasi.var()
    return float(var)

# def compute_laplacian_variance(image_path: str | Path) -> float:
#     with Image.open(image_path) as img:
#         gray = np.array(img.convert('L'))

#     lapulasi = cv2.Laplacian(gray, cv2.CV_64F)

#     var = lapulasi.var()
#     return float(var)


def check_image_geometry(
    width: int,
    height: int,
    config: HygieneConfig,
) -> tuple[bool, str]:
    """Validate image dimensions and aspect ratio.

    Returns:
        (is_valid, reason_code): e.g., (True, "OK") or (False, "TOO_SMALL" / "EXTREME_ASPECT_RATIO").
    """
    # 输入的长和宽都得是大于零的数
    if width <= 0 or height <= 0:
        return (False, '图片尺寸非法')
    # 记录图片的最小边长度
    input_min = min(width, height)
    # 如果图片的最短边小于配置中的最小值，则不通过
    if input_min < config.min_short_edge:
        return (False, '图片尺寸过小')
    # 计算图片的长宽比
    picture_ratio = max(width, height) / input_min
    # 如果超过配置中的最大值，则不通过
    if picture_ratio > config.max_aspect_ratio:
        return (False, '长宽比异常')
    return (True, '正常')


def compute_phash_hex(image_path: str | Path) -> str:
    """计算 64 位感知哈希（pHash），并以十六进制字符串形式返回。"""
    # 这个函数只负责提取一张图片的感知哈希值。不负责比较
    # 打开图片并统一转换成RGB格式
    with Image.open(image_path) as img:
        rgb_img = img.convert('RGB')
 
        # 计算8x8的感知哈希
        phash = imagehash.phash(rgb_img, hash_size=8)

    # 将哈希对象转换为十六进制的字符串
    return str(phash)

def hamming_distance_hex(h1: str, h2: str) -> int:
    '''比较两个字符串之间的汉明距离'''
    
    h1 = h1.strip()
    h2 = h2.strip()
    
    if not h1 or not h2:
        raise ValueError('十六进制字符串不能为空')

    if len(h1) != len(h2):
        raise ValueError(f'十六进制字符串长度不一致: {len(h1)} != {len(h2)}')

    h1_int = int(h1, 16) # 把h1当作十六进制数来解析转换成python整数
    h2_int = int(h2, 16)

    xor_value = h1_int ^ h2_int

    return xor_value.bit_count()


def run_l1_hygiene_filter(
    samples: Iterable[RawSample],
    config: HygieneConfig,
    tracker: ProvenanceTracker,
) -> list[RawSample]:
    """执行 L1 质量筛查（L1 hygiene）及基于 pHash 的去重处理，并将每一项判定结果记录至 ProvenanceTracker。 
    必需的阶段名称（stage）及原因代码（reason_code）：
    - 文件缺失或图像无法读取 -> stage="L1_卫生过滤", reason_code="图片缺失或损坏"
    - 几何属性不合格 -> stage="L1_卫生过滤", reason_code="图片尺寸非法|图片尺寸过小|长宽比异常|正常"
    - 模糊度不合格 -> stage="L1_卫生过滤", reason_code="图像过于模糊"
    - pHash 近似重复 -> stage="L1_卫生过滤", reason_code="图像近重复"
    - 通过所有检查 -> stage="L1_卫生过滤", decision="kept", reason_code="正常"
    """

    verified_samples: list[RawSample] = [] # 最终返回合格数据
    kept_hashes: list[tuple[str, str]] = [] # 保留样本编号与哈希值 供后续去重比较

    for sample in samples:
        # 执行图像质量过滤与去重，并记录每一条样本的最终处理结果
        try:
            with Image.open(sample.image_path) as img:
                real_w, real_h = img.size
                img.load() # 校验图片文件

        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
            tracker.log(
                sample_id=sample.sample_id,
                source=sample.source,
                stage='L1_卫生过滤',
                decision='rejected',
                reason_code='图片缺失或损坏'
            )
            continue

        #图片几何尺寸检查 
        is_valid, reason = check_image_geometry(width=real_w, height=real_h, config=config)
        if not is_valid:
            tracker.log(
                sample_id=sample.sample_id,
                source=sample.source,
                stage='L1_卫生过滤',
                decision='rejected',
                reason_code=reason,
                metrics={
                    'width': real_w,
                    'height': real_h
                }
            )
            continue

        # 模糊度检查
        laplacian_var = compute_laplacian_variance(image_path=sample.image_path)
        if laplacian_var < config.min_laplacian_var:
            tracker.log(
                sample_id=sample.sample_id,
                source=sample.source,
                stage='L1_卫生过滤',
                decision='rejected',
                reason_code='图像过于模糊',
                metrics={
                    'laplacian_var': round(laplacian_var, 2),
                    'threshold': config.min_laplacian_var
                }
            )
            continue

        # 哈希去重
        # 计算当前图片的感知哈希
        phash_hex = compute_phash_hex(sample.image_path)
        # 重复标志初始化为False
        # 这个变量必须在外层循环内部、内层循环外部初始化。
        is_duplicate = False

        # 遍历已经保留的哈希
        for kept_id, kept_hash in kept_hashes:
            distance = hamming_distance_hex(kept_hash, phash_hex)
            if distance <= config.phash_hamming_threshold:
                tracker.log(
                    sample_id=sample.sample_id,
                    source=sample.source,
                    stage='L1_卫生过滤',
                    decision='rejected',
                    reason_code='图像近重复',
                    metrics={
                        'duplicate_of': kept_id,
                        'hamming_distance': distance
                    }
                )
                is_duplicate = True
                break
        # 如果重复标志为true则跳过当前样本
        if is_duplicate:
            continue
        # 如果没有发生重复，则记录保留日志
        tracker.log(
            sample_id=sample.sample_id,
            source=sample.source,
            stage='L1_卫生过滤',
            decision='kept',
            reason_code='正常',
            metrics={
                'width': real_w,
                'height': real_h,
                'laplacian_var': round(laplacian_var, 2),
                'phash': phash_hex
            }
        )
        # 保存已保留样本的编号和感知哈希值
        kept_hashes.append((sample.sample_id, phash_hex))
        new_sample = replace(sample, image_size=(real_w, real_h))
        verified_samples.append(new_sample)
    return verified_samples





