from __future__ import annotations

from dataclasses import dataclass
import math
import re
from collections.abc import Callable, Iterable
from copy import deepcopy

from .schema import CuratedSample, DifficultyBucket, RawSample
from .provenance import DecisionType, ProvenanceTracker



@dataclass(frozen=True)
class MiningConfig:
    '''L2 难度挖掘与正确率分桶的配置参数'''
    num_rollouts_k: int = 8
    keep_min_pass_rate: float = 0.125 # 1/8
    keep_max_pass_rate: float = 0.75 # 6/8
    numeric_rel_tol: float = 0.01 # 默认数值相对容差

    def __post_init__(self) -> None:
        if type(self.num_rollouts_k) is not int or self.num_rollouts_k < 1:
            raise ValueError('采样次数必须是整数且大于等于1')
        if not (0.0 <= self.keep_min_pass_rate <= 1.0):
            raise ValueError('最低允许的通过率必须在0和1之间')
        if not (0.0 <= self.keep_max_pass_rate <= 1.0):
            raise ValueError('最大允许的通过率必须在0和1之间')
        if self.keep_min_pass_rate > self.keep_max_pass_rate:
            raise ValueError('最低允许的通过率不能比最大允许的通过率高')
        if not math.isfinite(self.numeric_rel_tol) or self.numeric_rel_tol < 0.0:
            raise ValueError('默认数值相对容差必须为非负有限数值')


def normalize_answer_text(text: str) -> str:
    '''标准化字符串'''
    # 统一转为小写
    text = text.lower()
    # 去除首尾空白，将连续的空白压缩为单个空格
    text = text.strip().split()
    text = " ".join(text)
    # 仅清除末尾的标点符号
    text = text.rstrip(" .。!！?？,，;；:：")
    return text

def parse_numeric_value(text: str) -> float | None:
    '''处理多模态问答中的数值解析问题,把能够表示数值的字符串转换为浮点数，再进行数学比较'''
    # 先除去首尾空白
    text = text.strip()
    # 查看末尾是不是百分号,即检查是不是百分位数
    is_percent = text.endswith('%')
    if is_percent:
        text = text[:-1].strip() # 把百分号去掉了且去除之后又去掉了首尾空白
    elif text.startswith(('-', '+')):
        sign = text[0]
        rest = text[1:]
        if rest.startswith(('$', '￥', '¥')):
            text = rest[1:].strip() # 把符号去掉了且去除之后又去掉了首尾空白
            text = sign + text
    elif text.startswith(('$', '￥', '¥')):
        text = text[1:].strip()


    # 查看是不是包含千分位和逗号
    if ',' in text:
        pattern = r'[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?'
        if not re.fullmatch(pattern, text): # 必须整串匹配
            return None
        text = text.replace(',', '')

    # 上面先清洗结构，下面转换为数值
    # 尝试转换浮点数
    try:
        if '_' in text: # float("1_2_3") 竟然合法且等于 123.0, 要先排除_情况
            return None
        value = float(text)
    except ValueError:
        return None

    # 如果数值不是有限数
    if not math.isfinite(value): # inf会输出为False
        return None

    # 如果原始输入为百分数，则转换成小数即除以100
    if is_percent:
        value = value / 100

    return value

def is_prediction_correct(
        prediction: str,
        ground_truth: str,
        aliases: list[str] | None = None, # 不传参数默认是None
        rel_tol: float = 0.01
        ) -> bool:
    '''自动判断模型的单次回答是否正确，使用相对误差进行判断'''
    # rel_tol 的合法性校验
    if not math.isfinite(rel_tol) or rel_tol < 0.0:
        raise ValueError('rel_tol是非负且有限值')

    pattern = r'<answer>(.*?)</answer>'
    # flags是附加的匹配规则，分别是 忽略大小写 和 点号真正通配所有字符
    match = re.search(pattern, prediction, flags=re.IGNORECASE | re.DOTALL) # 会返回两个结果prediction.group(0)是整个内容， prediction.group(1)则是正则表达式()里面的内容
    # 如果找到模型回答中的answer标签 就提取其中的内部文档
    if match:
        prediction = match.group(1)

    # 标准化模型回答，尝试将模型回答解析成数值
    normalize_prediction = normalize_answer_text(prediction)
    normalize_prediction_value = parse_numeric_value(normalize_prediction)

    # 创建候选答案的列表，并把别名加入进候选答案的列表
    candidates = [ground_truth]

    if aliases:
        candidates.extend(aliases) # .extend()是在原列表的基础上加入新的列表内容

    # 遍历候选答案列表，并将它们标准化
    for item in candidates:
        # 标准化候选答案
        item = normalize_answer_text(item)

        # 如果文本一模一样就返回ture
        if item and item == normalize_prediction: # 前面的item确保杜绝模型输出空标签和正好aliases里面也混入''的情况
            return True

        # 将候选答案解析成数值,如果任意一方无法解析成数值则继续检查下一个答案
        item_value = parse_numeric_value(item)
        if normalize_prediction_value is None or item_value is None:
            continue

        # 分析标准答案为0的情况
        if item_value == 0:
            if abs(normalize_prediction_value) <= 1e-9:
                return True
        # 否则相对误差不能超过rel_tol
        elif abs(normalize_prediction_value-item_value)/max(abs(item_value), 1e-9) <= rel_tol:
            return True
        
    return False

def score_sample_rollouts(
        sample: RawSample,
        predictions: list[str],
        config: MiningConfig,
) -> tuple[float, int]:
    '''统计单条样本已有的 K 次回答，计算正确率与正确次数'''

    # 获取配置中的采样次数，用来验证和实际回答数量是否相同
    k = config.num_rollouts_k
    if len(predictions) != k:
        raise ValueError(f'回答数量不匹配，期望{k}条，实际收到{len(predictions)}条')

    # 初始化正确次数为0
    correct_nums = 0

    # 遍历模型所有回答，调用is_prediction_correct()函数，如果回答正常就加1
    for prediction in predictions:
        result = is_prediction_correct(
            prediction=prediction,
            ground_truth=sample.answer,
            aliases=sample.answer_aliases,
            rel_tol=config.numeric_rel_tol
        )
        if result:
            correct_nums += 1

    return (correct_nums/k), correct_nums

# 定义内部辅助函数，具备评分和分桶逻辑
def _score_and_bucket_sample(
        sample: RawSample,
        predictions: list[str],
        config: MiningConfig
) -> tuple[CuratedSample, int]:
    '''计算单条样本的正确率，构造新样本并完成难度分桶'''
    pass_rate, correct_count = score_sample_rollouts(sample, predictions, config)

    # 创建独立的新样本，避免修改原始数据
    curated = CuratedSample(
        sample_id=sample.sample_id,
        source=sample.source,
        task_type=sample.task_type,
        image_path=sample.image_path,
        question=sample.question,
        answer=sample.answer,
        image_size=sample.image_size,
        answer_aliases=sample.answer_aliases.copy(),
        evidences=deepcopy(sample.evidences),
        metadata=deepcopy(sample.metadata),
        pass_at_8=pass_rate
    )
    # 调用完整精度的正确率进行难度分桶
    curated.assign_difficulty_bucket(
        keep_min=config.keep_min_pass_rate,
        keep_max=config.keep_max_pass_rate
    ) # 既把分桶结果写入curated对象自己的属性，同时把结果返回给调用者

    return curated, correct_count

def run_l2_difficulty_mining(
        samples: Iterable[RawSample],
        rollout_fn: Callable[[list[RawSample], int], list[list[str]]], # Callable[ [输入参数们], 返回值类型 ]
        config: MiningConfig,
        tracker: ProvenanceTracker
) -> list[CuratedSample]:

    # 依赖注入，将负责模型采样的函数作为依赖传进来
    # 1 批量采样、依赖注入与输入输出校验
    # 将可迭代对象转换成列表，便后续继续使用
    samples = list(samples)
    if not samples:
        return []

    # 调用外部传入的采样函数rollout_fn
    all_predictions = rollout_fn(samples, config.num_rollouts_k)
    # 检查回答组数和样本数量是否一致
    if len(all_predictions) != len(samples):
        raise ValueError(
            f'回答组数与样本数量不匹配，期望{len(samples)}组，'
            f'实际收到{len(all_predictions)}组'
        )

    # 2 逐条评分、构造新样本与难度分桶
    # 将原始样本转换为携带评分结果和难度信息的新样本
    keep_samples = []

    # 遍历每一条样本和对应的回答
    for sample, predictions in zip(samples, all_predictions):
        # 创建独立新样本，且获得正确率正确的次数
        curated, correct_count = _score_and_bucket_sample(sample, predictions, config)
        # 读难度分类
        bucket = curated.difficulty_bucket
        # 读正确率
        pass_rate = curated.pass_at_8

        if pass_rate is None or bucket is None:
            raise ValueError('样本尚未完成正确率计算和难度分桶')

        #初始化对样本的最终处理
        decision: DecisionType = 'rejected'
        # 如果样本属于中等难度则保留 ，并设置原因，加入keep_samples
        if bucket == DifficultyBucket.MEDIUM_HARD:
            decision = 'kept'
            reason_code = '中难黄金样本'
            keep_samples.append(curated)
        elif bucket == DifficultyBucket.EASY:
            # 因为前面decision默认值已经是rejected
            reason_code = '样本过于简单'
        else:
            reason_code = '样本过难或疑似脏标签'

        # 每条样本在L2阶段只记录一次最终决策（血缘日志）这里面的正确率会用round
        tracker.log(
            sample_id=curated.sample_id,
            source=curated.source,
            stage='L2_难度挖掘',
            decision=decision,
            reason_code=reason_code,
            metrics={
                'pass_at_k': round(pass_rate, 4),
                'correct_count': correct_count,
                'k': config.num_rollouts_k
            }
        )
    return keep_samples




    
