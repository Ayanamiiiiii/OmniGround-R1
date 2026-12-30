from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable
import random
from copy import deepcopy

from omniground.data.schema import(
    CuratedSample,
    RawSample,
    TaskType,
)
from omniground.data.provenance import(
    ProvenanceTracker,

)

@dataclass(frozen=True)
class BuildConfig:
    '''L4数据集配比与打包配置'''
    general_replay_ratio: float = 0.20 # 同用数据占比
    sft_max_size: int | None = None # sft样本的数量上限
    seed: int = 42

    # 检查配置参数的类型和取值范围
    def __post_init__(self) -> None:
        ratio = self.general_replay_ratio
        size = self.sft_max_size

        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise ValueError('通用回放占比必须是非布尔数值')

        if not (0.0 <= ratio < 1.0): # 不要用 if ratio < 0.0 or ratio >= 1.0: 这种情况会漏掉nan，因为nan和任何一个数比都是false
            raise ValueError('通用回放占比必须大于等于0小于1')

        if size is not None:
            if isinstance(size, bool) or not isinstance(size, int) or size < 1:
                raise ValueError("SFT 样本数量上限必须是正整数")

        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("随机种子必须是整数，不能是布尔值")


# 只检查响应cot_response是否为非空字符串，完整的标签
# 内部辅助函数
def _filter_curated_cot_samples(
        curated_samples: Iterable[CuratedSample],
        tracker: ProvenanceTracker
) -> list[CuratedSample]:
    '''筛选具有非空合成思维链的精选样本'''
    # 初始化空的候选样本
    candidate_samples: list[CuratedSample] = []
    stage = 'L4_配比打包'

    # 遍历所有精选样本，不符合非空字符串要求的记录拒绝日志
    for sample in curated_samples:
        # 读取当前样本的cot_response
        cot = sample.cot_response

        if not isinstance(cot, str) or not cot.strip():
            tracker.log(
                sample_id=sample.sample_id,
                source=sample.source,
                stage=stage,
                decision='rejected',
                reason_code='缺少合成思维链',
            )
            continue

        candidate_samples.append(sample)

    return candidate_samples

# 计算回放数量与随机抽样
def _sample_general_replay(
        general_replay_sample: Iterable[CuratedSample | RawSample], # 通用回放数据
        curated_count: int, # 已通过上一阶段筛选的精选样本数量
        config: BuildConfig,
        rng: random.Random, # 局部随机数生成器
        tracker: ProvenanceTracker
) -> list[CuratedSample | RawSample]:
    '''按目标回放比例进行无放回随机抽样'''
    # 将输入转换成新的列表，并读取目标回放占比
    general_replay_sample = list(general_replay_sample) # 目的是防止后面打乱顺序影响到原样本，先浅拷贝一份
    ratio = config.general_replay_ratio
    stage = 'L4_配比打包'

    if curated_count < 0:
        raise ValueError('精选样本数量不能为负')

    # 根据精选样本数量计算理论回放数量 ratio*curated_count/(1-ratio)
    target_count = round(ratio*curated_count/(1-ratio)) # # 四舍五入到最近整数，恰好居中时取偶数
    # 取理论数量与实际可用数量的最小值
    target_count = min(target_count, len(general_replay_sample))

    # 使用局部随机数生成器打乱列表
    rng.shuffle(general_replay_sample)

    # 遍历未被抽中的样本，写入拒绝日志
    for sample in general_replay_sample[target_count:]:
        tracker.log(
            sample_id=sample.sample_id,
            source=sample.source,
            stage=stage,
            decision='rejected',
            reason_code='配比截断降采样'
        )

    return general_replay_sample[:target_count]

# 通用回放样本格式转换,每次只转换一条样本
def _to_general_replay(sample: RawSample | CuratedSample) -> CuratedSample:
    '''将回放样本统一转换为独立的CuratedSample对象'''
    # 如果输入已经是CuratedSample了那就直接修改他的TaskType为general_replay
    if isinstance(sample, CuratedSample):
        replay = deepcopy(sample)
        replay.task_type = TaskType.GENERAL_REPLAY
        return replay

    # 否则转换为CuratedSample
    # 原始样本需要转换为精选样本的数据结构
    return CuratedSample(
        sample_id=sample.sample_id,
        source=sample.source,
        task_type=TaskType.GENERAL_REPLAY,
        image_path=sample.image_path,
        image_size=sample.image_size,
        question=sample.question,
        answer=sample.answer,
        answer_aliases=sample.answer_aliases.copy(), # 都是字符串内部元素无法原地修改浅拷贝即可
        evidences=sample.evidences.copy(), # EvidenceItem中frozen=True被锁死了所有属性用浅拷贝即可
        metadata=deepcopy(sample.metadata) # 里面嵌套着可变对象需要深拷贝
    )

# 合并、打乱、截断SFT数据集
def _finalize_sft_samples(
        curated_samples: list[CuratedSample], # 已筛选的有效精选样本
        replay_samples: list[CuratedSample], # 已完成格式转换的回放样本
        config: BuildConfig,
        rng: random.Random,
        tracker: ProvenanceTracker
) -> list[CuratedSample]:
    '''合并、打乱、截断SFT数据集，记录最终的处理结果'''
    # 合并精选样本列表与回放样本列表
    candidates = curated_samples + replay_samples # 列表之间用+相当于创建了一个新列表。样本对象共享索引，这和浅拷贝的作用相似
    # 打乱顺序
    rng.shuffle(candidates)

    stage = 'L4_配比打包'

    # 根据配置中的最大样本数量进行切片
    sft_samples = candidates[:config.sft_max_size] # 切片的结束位置为 None 时，表示一直取到列表末尾,所以即使sft_max_size为None，也不会出错
    # 遍历所有sft样本，如果索引小于最终保留数量就保留，否则拒绝
    for idx, sample in enumerate(candidates):
        is_kept = idx < len(sft_samples)

        tracker.log(
            sample_id=sample.sample_id,
            source=sample.source,
            stage=stage,
            decision='kept' if is_kept else 'rejected',
            reason_code='进入SFT训练集' if is_kept else '配比截断降采样'
        )
    return sft_samples

# SFT和RL题库隔离
def _build_rl_pool(
        sft_samples: list[CuratedSample], # 最终 SFT 训练集
        rl_candidate_samples: Iterable[CuratedSample | RawSample], # RL 候选题库
        tracker: ProvenanceTracker
) -> list[RawSample]:# 返回与最终SFT训练集没有ID重复的RL样本列表
    '''构建与最终SFT训练集无样本ID重叠的RL题库'''
    stage = 'L4_配比打包'

    # 提取最终SFT训练集全部样本ID并打造SFT的ID集合
    sft_ids = {sample.sample_id for sample in sft_samples}
    # 初始化空的RL题库列表
    rl_pool = []

    # 遍历RL候选样本
    for sample in rl_candidate_samples:
        # 判断当前样本的id在不在SFTid集合之中，据此来kept or rejeted
        is_overlap = sample.sample_id in sft_ids

        tracker.log(
            sample_id=sample.sample_id,
            source=sample.source,
            stage=stage,
            decision='rejected' if is_overlap else 'kept',
            reason_code='与SFT训练集重叠隔离' if is_overlap else '进入RL题库'
        )

        if not is_overlap:
            rl_pool.append(sample)

    return rl_pool

# 主函数进行流程编排
def build_sft_and_rl_datasets(
        curated_cot_samples: Iterable[CuratedSample], # 经过前面阶段处理的精选样本
        general_replay_samples: Iterable[CuratedSample | RawSample], # 可供抽样的通用图文数据
        rl_candidate_samples: Iterable[CuratedSample | RawSample], # 强化学习候选题库
        config: BuildConfig,
        tracker: ProvenanceTracker
) -> tuple[list[CuratedSample], list[RawSample]]:
    '''构建包含通用回放的SFT训练集和无ID重合的RL题库'''
    # 创建局部随机数生成器
    rng = random.Random(config.seed)

    # 调用精选样本过滤函数获得有效的精选样本列表
    filtered_curated_cot_samples = _filter_curated_cot_samples(
        curated_samples=curated_cot_samples,
        tracker=tracker
    )

    # 根据有效精选样本数量调用通用回放抽样函数从而获得回放样本列表
    selected_replay = _sample_general_replay(
        general_replay_sample=general_replay_samples,
        curated_count=len(filtered_curated_cot_samples),
        config=config,
        rng=rng,
        tracker=tracker
    )

    # 遍历抽中的回放样本把每一条样本都转换成CuratedSample
    replay = [_to_general_replay(sample) for sample in selected_replay]

    # 调用SFT最终处理函数合并、随机打乱、截断并重叠隔离
    sft_samples = _finalize_sft_samples(
        curated_samples=filtered_curated_cot_samples,
        replay_samples=replay,
        config=config,
        rng=rng,
        tracker=tracker
    )

    # 调用RL题库构建函数根据最终sft样本完成重叠和隔离
    rl_pool = _build_rl_pool(
        sft_samples=sft_samples,
        rl_candidate_samples=rl_candidate_samples,
        tracker=tracker
    )

    return sft_samples, rl_pool