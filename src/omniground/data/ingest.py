from __future__ import annotations

from pathlib import Path
from typing import Any
from collections.abc import Iterable
import json

from PIL import Image

from omniground.data.schema import (
    RawSample, 
    TaskType,
    EvidenceItem,
    CuratedSample,
    normalize_bbox
)
from omniground.data.provenance import (
    ProvenanceTracker,
    DecisionType
)
from omniground.data.filters import(
    compute_phash_hex,
    hamming_distance_hex
)

def save_standardized_image(
        image: Image.Image, # 前面的是模块名，后面的是类名，这里的image指的是已经加载到内存中的 PIL 图片对象
        output_path: str | Path,
        max_long_edge: int = 1280,
        jpeg_quality: int = 90,
) -> tuple[int, int]:
    '''将图片转换成RGB，按比例缩小并保存为JPEG'''
    # 检验最长的边长是否合法
    if max_long_edge < 1:
        raise ValueError('最大长边必须大于或等于1')
    # 校验JPEG压缩质量是否合法
    if not 1 <= jpeg_quality <=95:
        raise ValueError('JPEG 压缩质量必须在 1-95 之间')

    # 判断传入的图像是否含有透明信息，如果含有先转RGBA，在背景下铺一层纯白画布
    # 再用Alpha通道做遮罩把前景贴上去
    has_transparency = image.mode in ('RGBA', 'LA') or(
        image.mode == 'P' and 'transparency' in image.info
    )
    if has_transparency:
        rgba = image.convert('RGBA')
        background = Image.new('RGB', image.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel('A'))
        rgb = background
    # 否则直接转为RGB模式
    else:
        rgb = image.convert('RGB')

    # 获取最大边长
    width, height = rgb.size
    max_length = max(width, height)

    # 如果最长边超过最大限制max_long_edge,则进行缩放
    if max_length > max_long_edge:
        scale = max_long_edge / max_length
        new_width = max(1, round(width * scale)) # resize()要求宽高必须是整数，传小数会报错
        new_height = max(1, round(height * scale))
        # 使用 LANCZOS 缩放图片
        new_image = rgb.resize((new_width, new_height), Image.Resampling.LANCZOS) # resize()第一参数必须是元组
    else:
        new_image = rgb
    
    # 创建图片保存目录
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # 将图片保存为JPEG
    new_image.save(path, format='JPEG', quality=jpeg_quality)

    return new_image.size

# 构建统一的数据适配层，让ChartQA、DocVQA、Visual-CoT的原始数据转换为项目统一的数据接口
def adapt_chartqa_record(
        record: dict[str, Any], # 单挑原始数据字典 {"image": ..., "query": ..., "label": ...}
        idx: int, # 样本索引
        image_dir: Path, # 图片保存目录
        max_long_edge: int = 1280, # 最大允许长边
) -> RawSample:
    '''将单条ChartQA原始记录转换成标准样本'''
    # 获取 image、query、label
    image = record.get('image')
    question = record.get('query')
    label = record.get('label')
    # 检验idx是否合法
    if idx < 0:
        raise ValueError('样本索引必须大于等于0')
    # 检查图片、问题是否合法
    if not isinstance(image, Image.Image):
        raise ValueError('ChartQA图片缺失或者格式错误')
    if not isinstance(question, str) or not question.strip():
        raise ValueError('ChartQA问题必须是非空字符串')

    # 如果label是字符串 将其包装成列表
    if isinstance(label, str):
        label = [label]
    # 检查答案是否符合合法
    if not isinstance(label, list) or len(label) == 0:
        raise ValueError('ChartQA答案必须是非空字符串或非空字符串列表')

    # 遍历答案列表，检查每个答案是否合法去除首尾空白并添加新的答案
    seen = set()
    answer = []
        # 对答案进行去重,且保持原来的次序
    for item in label:
        if not isinstance(item, str) or not item.strip():
            raise ValueError('ChartQA问题的答案必须是非空的字符串')
        clean_item = item.strip()
        if clean_item not in seen:
            answer.append(clean_item)
            seen.add(clean_item)

    # 生成样本id，图片保存路径并调用save_standardized_image()标准化图片
    sample_id = f'chartqa_{idx:06d}' # 不足的位置补零，一共有6位，十进制
    image_path = Path(image_dir) / f'{sample_id}.jpg'
    image_size = save_standardized_image(image, image_path, max_long_edge)

    # 如果chartqa里面有human_or_machine就加进去
    metadata: dict[str, Any] = {}
    if 'human_or_machine' in record and record['human_or_machine'] is not None:
        metadata['human_or_machine'] = record['human_or_machine']

    # 构造RawSample对象，最后返回对象
    return RawSample(
        sample_id=sample_id,
        source='chartqa',
        task_type=TaskType.NUMERIC_REASONING,
        image_path=str(image_path),# 这里要传进来的对象得是字符串
        image_size=image_size,
        question=question.strip(),
        answer=answer[0],
        answer_aliases=answer[1:],
        metadata=metadata
    )

def adapt_docvqa_record(
        record: dict[str, Any],
        idx: int,
        image_dir: Path,
        max_long_edge: int = 1280,
) -> RawSample:
    """将单条 DocVQA 原始记录转换为标准样本。"""
    # 获取image、question、answers
    image = record.get('image')
    question = record.get('question')
    raw_answers = record.get('answers')

    # 校验样本索引是否合法
    if idx < 0:
        raise ValueError('样本索引必须大于等于0')
    # 校验图片、问题和答案是否合法
    if not isinstance(image, Image.Image):
        raise ValueError('DocVQA图片缺失或格式错误')
    if not isinstance(question, str) or not question.strip():
        raise ValueError('DocVQA的问题必须是字符串且非空白')
    if not isinstance(raw_answers, list):
        raise ValueError('DocVQA答案必须是列表')

    # 对答案部分进行加工(去重但保持原顺序不变，去空白)
    seen = set()
    answers = []
    for item in raw_answers:
        if not isinstance(item, str):
            raise ValueError('DocVQA答案列表中的元素必须是字符串')
        clean_item = item.strip()
        if clean_item and clean_item not in seen:
            seen.add(clean_item)
            answers.append(clean_item)

    # 当answers为空列表[]时
    if not answers:
        raise ValueError('DocVQA答案列表经过清洗后没有有效答案')

    # 生成样本id、保存标准化图片，最后返回RawSample
    sample_id = f'docvqa_{idx:06d}'
    image_path = Path(image_dir) / f'{sample_id}.jpg'
    image_size = save_standardized_image(image, image_path, max_long_edge)

    # 可选保留文档级溯源字段，便于后续按文档 ID 切分 Train/Val 防止同文档跨页泄漏
    metadata: dict[str, Any] = {}
    for key in ("docId", "doc_id", "ucsf_document_id", "ucsf_document_page_no", "page_no"):
        if key in record and record[key] is not None:
            metadata[key] = record[key]
    
    return RawSample(
        sample_id=sample_id,
        source='docvqa',
        task_type=TaskType.GROUNDED_QA,
        image_path=str(image_path),
        image_size=image_size,
        question=question.strip(),
        answer=answers[0],
        answer_aliases=answers[1:],
        metadata=metadata
    )

# 第一次正式使用项目中的视觉证据数据结构 EvidenceItem
# Visual-CoT 提供回答问题所依据的视觉区域坐标（Bounding Box，简称 BBox）
# 存在一个问题，原始数据集提供的是像素坐标，而项目统一使用 [0, 1000] 归一化整数坐标。
def adapt_visual_cot_record(
    record: dict[str, Any],
    idx: int,
    image_dir: Path,
    max_long_edge: int = 1280,
)-> RawSample:
    '''将单条Visual-CoT记录转换为带视觉证据的标准样本'''
    # 获取图片、问题、答案、和可选证据框
    image = record.get('image')
    question = record.get('question')
    answer = record.get('answer')
    bbox = record.get('bbox')

    # 校验样本索引、检验图片、问题、答案
    if idx < 0:
        raise ValueError('样本索引必须大于等于0')
    if not isinstance(image, Image.Image):
        raise ValueError('Visual-CoT图片缺失或者格式错误')
    if not isinstance(question, str) or not question.strip():
        raise ValueError('Visual-CoT问题必须是非空字符串')
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError('Visual-CoT答案必须是非空字符串')

    # 创建空的证据列表
    evidences = []
    # 如果存在证据框，使用原图宽高归一化坐标创建EvidenceItem对象并加入evidences
    if bbox is not None:
        if not isinstance(bbox, (list, tuple)):
            raise ValueError('Visual-CoT证据框必须是像素坐标列表或者元组')
        if any(isinstance(v, bool) for v in bbox): #any(...)：意思是“只要列表里存在【任意 1 个】满足条件的元素，就立刻返回 True（短路停止）
            raise ValueError('Visual-CoT证据框不能包含布尔值')
        orig_width, orig_height = image.size
        try:
            normalized_bbox = normalize_bbox(bbox, orig_width, orig_height)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('Visual-CoT证据框坐标无效') from exc
        evidence = EvidenceItem(bbox=normalized_bbox)
        evidences.append(evidence)

    #生成样本id、图片保存路径、保存标准化图片
    sample_id = f'visual_cot_{idx:06d}'
    image_path = Path(image_dir) / f'{sample_id}.jpg'
    image_size = save_standardized_image(image, image_path, max_long_edge)

    # 构造RawSample对象并返回
    return RawSample(
        sample_id=sample_id,
        source='visual_cot',
        task_type=TaskType.GROUNDED_QA,
        image_path=str(image_path),
        image_size=image_size,
        question=question.strip(),
        answer=answer.strip(),
        evidences=evidences
    )

def filter_eval_leakage(
        train_samples: Iterable[RawSample],
        eval_phashes: Iterable[str], # 因为评测集相对固定，可以提前计算好全部图片的pHash，后面重复使用
        threshold: int, # 汉明距离的阈值
        tracker: ProvenanceTracker
) -> list[RawSample]:
    """剔除与评测集图片近重复的训练样本，并记录血缘日志。"""
    # 校验threshold
    if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 0:
        raise ValueError('汉明距离阈值必须为非负整数')

    # 创建样本保留列表
    kept_samples = []
    eval_phashes = list(eval_phashes)
    # 将评测集哈希转为列表，因为在内部循环需要遍历多次
    # 可以保留样本iterable因为只需要在外层遍历一次
    for sample in train_samples:
        # 计算当前sample的pHash
        train_hash = compute_phash_hex(sample.image_path)

        # 默认决策为保留、默认原因为正常、初始化空指标字典
        decision: DecisionType = 'kept'
        reason_code = '正常'
        metrics: dict[str, Any] = {}

        # 遍历评测集内的每一个哈希，计算汉明距离与阈值相比较
        for eval_hash in eval_phashes:
            distance = hamming_distance_hex(train_hash, eval_hash)
            if distance <= threshold:
                decision = 'rejected'
                reason_code = '评测集近重复泄漏'
                metrics['hamming_distance'] = distance
                break

        # 如果最后的决策为保留，则将样本加入保留列表
        if decision == 'kept':
            kept_samples.append(sample)

        # 统一记录血缘日志
        tracker.log(
            sample_id=sample.sample_id,
            source=sample.source,
            stage='L1_防泄漏隔离',
            decision=decision,
            reason_code=reason_code,
            metrics=metrics
        )
    return kept_samples

# 将样本保存到磁盘
# 数据持久化（Persistence），即将内存中的数据保存到磁盘等持久存储介质中，
# 使程序结束后仍然可以重新使用这些数据。
# 将内存中的对象转换为可保存、可传输数据的过程就叫作序列化（Serialization）
def save_samples_jsonl(
        samples: Iterable[RawSample | CuratedSample],
        output_path: str | Path
) -> int: # 返回成功写入的样本数量 最后函数会产生两个结果：在磁盘上生成一个 JSONL 文件， 另一个就是成功写入的样本数量
    '''将样本逐条保存为JSONL文件，并返回写入条数'''
    # 将输出路径转换为Path对象,并创建父目录
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    # 使用写入模式打开文件，遍历每一个样本并转换为字典再传换成json字符串
    with path.open('w', encoding='utf-8') as file:
        for sample in samples:
            # 校验sample
            if not isinstance(sample, RawSample):
                raise TypeError('samples 中的元素必须是 RawSample 或 CuratedSample')
            data = sample.to_dict()# 把一个实例转换成了普通字典
            line = json.dumps(data, ensure_ascii=False, allow_nan=False)

            # 增添换行符
            file.write(line + '\n')
            count += 1

    return count

# 逆行过程：从samples.json->json字符串->python字典->Rawsample对象->list[RawSample]
def load_raw_samples_jsonl(
        input_path: str | Path,
) -> list[RawSample]:
    '''逐行读取JSONL文件,并还原为原始样本对象列表'''
    path = Path(input_path)
    # 创建空的样本列表
    samples: list[RawSample] = []

    # 只读模式打开文件
    with path.open('r', encoding='utf-8') as file:
        # 遍历文件同时获取行号
        for line_no, line in enumerate(file, start=1):
            # 跳过空行处理
            line = line.strip()
            if not line:
                continue
            # 将json字符串解析为字典
            try:
                data = json.loads(line)
                # 校验data是不是一个字典
                if not isinstance(data, dict):
                    raise ValueError('每行必须是一个json对象')

                # 获取图片的宽度和高度
                width, height = data.get('image_size')
                # 创建空的证据列表
                evidences = []

                # 遍历当前样本的所有证据,并将其转换成EvidenceItem最后加入证据列表
                raw_evidence = data.get('evidences',[]) # raw_evidence是个列表
                for item in raw_evidence: # item是字典
                    # evidence = EvidenceItem(**item)
                    raw_bbox = item.get('bbox')
                    bbox = tuple(raw_bbox) if raw_bbox is not None else None # 为了防止tuple(None)报错
                    evidence = EvidenceItem(text=item['text'], bbox=bbox)
                    evidences.append(evidence)

                # 将任务类型恢复为TaskType枚举
                task_type = TaskType(data.get('task_type'))

                # 构造RawSample对象
                sample = RawSample(
                    sample_id=data['sample_id'],
                    source=data['source'],
                    task_type=task_type,
                    image_path=data['image_path'],
                    image_size=(width, height),
                    question=data['question'],
                    answer=data['answer'],
                    answer_aliases=data.get('answer_aliases', []),
                    evidences=evidences,
                    metadata=data.get('metadata', {})
                )
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f'第{line_no}行样本解析失败') from exc
            samples.append(sample)

    return samples
                    


    
