from __future__ import annotations

import math 
import re
import json
from decimal import Decimal
from dataclasses import dataclass
from collections.abc import Callable, Iterable
from copy import deepcopy
import base64
import os
from pathlib import Path

from omniground.data.schema import (
    RawSample,
    CuratedSample,
    EvidenceItem,
    TaskType,
    validate_normalized_bbox
)
from omniground.data.pass_at_k import (
    is_prediction_correct
)
from omniground.data.provenance import (
    ProvenanceTracker
)

# 负责管理合成配置和估算预算
@dataclass(frozen=True)
class SynthesisConfig:
    '''L3视觉证据合成与程序化回检的参数配置'''
    model_name : str = 'qwen-vl-max' # 定义教师模型名称
    budget_cap_cny: float = 80.0 # 定义预算上限
    estimated_cost_per_call: float = 0.015 # 定义单次调用估算费用
    numeric_rel_tol: float = 0.01 # 定义答案数值容差
    require_bbox: bool = True # 定义是否要求证据框

    # 检查参数类型和范围
    def __post_init__(self) -> None:
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError('模型名称必须是非空字符串')
        if not isinstance(self.require_bbox, bool):
            raise ValueError('是否要求证据框必须要是布尔值')

        # 遍历三个数值字段
        values =  (self.budget_cap_cny, self.estimated_cost_per_call, self.numeric_rel_tol)
        for value in values:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError('预算、单次调用费用、容差都必须是有限数值，不能是bool值')

        if self.budget_cap_cny <= 0:
            raise ValueError('预算上限的值必须大于0')
        if self.estimated_cost_per_call <= 0:
            raise ValueError('单次费用必须大于零')
        if self.numeric_rel_tol < 0:
            raise ValueError('容差必须非负')

    # 计算属性, 能把函数当属性用
    @property
    def max_calls(self) -> int:
        '''计算当前预算允许的最大估算调用次数'''
        return int(Decimal(str(self.budget_cap_cny)) // Decimal(str(self.estimated_cost_per_call)))

# 用于获得合格的SFT训练样本 检查合成响应是否符合训练要求
def verify_synthesized_cot(
        response_text: str, # 教师模型返回的完整文本
        sample: RawSample, # 原始样本，包含标准答案
        config: SynthesisConfig # 合成回检配置
) -> tuple[bool, str, list[EvidenceItem]]: # (是否通过， 原因码， 视觉证据列表)
    '''对教师模型合成的响应进行程序化回检'''
    flags = re.IGNORECASE | re.DOTALL
    # 设置正则匹配参数寻找think标签
    # 防止上游API封装异常返回了None
    if not isinstance(response_text, str):
        return (False, '缺少思维链标签', [])
    think_match = re.search( # search 找到匹配内容会返回match对象， 没有找到就返回none
        r'<think>(.*?)</think>', response_text, flags=flags # 正则表达式里面的?目的是改为非贪婪模式 即尽量少匹配
    )
    # 如果没有找到think标签或者标签内部全为空白
    if think_match is None or not think_match.group(1).strip(): # 这两个条件的先后顺序不能调换，若think_match为None，则.group()会报错
        return (False, '缺少思维链标签', [])

    # 查找answer标签
    answer_match = re.search(
        r'<answer>(.*?)</answer>', response_text, flags=flags
    )
    if answer_match is None or not answer_match.group(1).strip():
        return (False, '缺少答案标签', [])
    
    # 提取think内部文本
    think_text = think_match.group(1)
    pattern = r'<evidence\s+bbox="\[([0-9,\s]+)\]">(.*?)</evidence>'
    # 统计所有证据开始和结束标记
    matches = re.findall(pattern, think_text, flags=flags) # 扫描整段字符串，找出所有不重叠的匹配项，最后返回一个列表
    markers = re.findall(r'</?evidence\b', think_text, flags=flags)
    if len(markers) != 2 * len(matches):
        return (False, '证据框坐标非法', [])

    # 初始化空的证据列表
    parsed_evidences: list[EvidenceItem] = []
    for bbox_text, text in matches:
        try:
            raw_bbox = [int(i) for i in bbox_text.split(',')] # 按逗号切分成 4 段列表
            bbox = validate_normalized_bbox(bbox=raw_bbox)
        except ValueError:
            return (False, '证据框坐标非法', [])

        evidence = EvidenceItem(text=text.strip(), bbox=bbox)

        parsed_evidences.append(evidence)

    # 检查是否满足要求一定要有证据框
    if config.require_bbox and not parsed_evidences:# 空列表为false 也可以用len(parsed_evidences) == 0
        return (False, '缺少视觉证据框', [])

    # 检查教师模型合成的答案是否与原始真值一致,直接复用pass_at_k.py中的判断预测是否准确的函数
    is_correct = is_prediction_correct(
        prediction=response_text,
        ground_truth=sample.answer,
        aliases=sample.answer_aliases,
        rel_tol=config.numeric_rel_tol
    )
    if not is_correct:
        return (False, '合成答案与真值矛盾', [])
    return (True, '正常', parsed_evidences)

# 多模态训练数据合成部分,构造视觉证据合成 Prompt 
'''一条合格的合成Prompt应该包含：
    必须存在<think> <answer> 视觉证据 坐标和他的面积 证据必须位于指定区域 答案要与真值匹配
'''
# 这里的函数只负责 构造提示词和提取已有证据框坐标 
# 加载图片 调用视觉模型API 检查模型回答 写入血缘日志 修改原始样本交给其他函数
def build_grounded_cot_prompt(sample: RawSample) -> str:
    '''构造要求教师模型提供可定位视觉证据的中文提示词'''
    # 创建一个字符串列表，并加入任务说明和当前样本的问题
    lines = [
        '请根据原图回答问题，并提供可核验的视觉依据。',
        '只能引用图片中真实存在的信息，禁止编造文字、数字或坐标',
        f'【问题】{sample.question}',
    ]

    # 遍历全部视觉证据，如果当前证据存在坐标，就加入参考区域提示
    for evidence in sample.evidences:
        if evidence.bbox is not None:
            lines.append(f'【参考区域】{list(evidence.bbox)},请对照原图核实')

    lines.extend([
        "【输出要求】",
        "至少引用一条视觉证据，不同区域的证据分别标注。",
        "以图片左上角为原点，横纵坐标分别按图宽和图高归一化到 [0, 1000]。",
        "坐标必须为整数，满足 0 <= x1 < x2 <= 1000 和 0 <= y1 < y2 <= 1000。",
        "严格按照以下格式输出，替换所有占位内容，不要添加 Markdown 代码块。",
        "<think>",
        '<evidence bbox="[x1, y1, x2, y2]">原图中的文字或事实</evidence>',
        "简要说明视觉证据如何支持答案。",
        "</think>",
        "<answer>最终答案</answer>",
    ])

    return '\n'.join(lines)# 字符串 ── split() ──→ 列表        列表 ── join()  ──→ 字符串
    # 胶水.join(字符串列表) —— “用前面的胶水字符串，把列表里所有字符串粘成 1 整段字符串”！

# 构造对抗图文矛盾负样本
def build_adversarial_prompt(sample: RawSample) -> str:
    '''构造图文矛盾对抗负样本的中文合成提示词'''
    # 定义教师模型需要返回的json结构
    template = {
        'misleading_question': '包含错误事实的陈述，这一说法与图片一致吗？',
        'cot_response': (
            '<think><evidence bbox="[x1, y1, x2, y2]">原图真实反证</evidence>'
            '指出陈述中的错误，并给出正确事实</think>'
            '<answer>不一致</answer>'
        )
    }
    
    lines = [
        '请根据原图构造一条图文矛盾核验样本。',
        f'【原始问题】{sample.question}',
    ]
    # 遍历全部视觉证据，如果当前证据存在坐标，就加入参考区域提示
    for evidence in sample.evidences:
        if evidence.bbox is not None:
            lines.append(f'【参考区域】{list(evidence.bbox)},请对照原图核实')

    lines.extend([ # list.extend() 只接收 1 个参数（一个列表）
        '故意修改其中一个数字、实体或属性，构造具有迷惑性的错误陈述。',
        '将错误陈述写入misleading_question，并询问该陈述是否与图片一致',
        '问题中禁止直接透露正确答案或暗示陈述有误。',
        '在cot_response中引用原图真实反证，指出错误并给出纠正',
        '证据框使用[0, 1000]归一化整数坐标。',
        '坐标满足0 <= x1 < x2 <= 1000和0 <= y1 < y2 <= 1000',
        '最终答案必须为不一致，所有坐标和证据内容必须来自原图',
        '仅返回一个合法JSON对象，替换模板占位内容，不要添加Markdown代码块。',
        json.dumps(template, ensure_ascii=False),

    ])
    return '\n'.join(lines)

# 包含依赖注入、预算熔断、异常隔离、拒绝日志、
# 构造新的CuratedSample、深拷贝、成功日志、Mock API集成测试、预算与漏斗守恒验收
# 对一整批样本做正向证据CoT合成
def synthesize_grounded_cot_batch(
        samples: Iterable[CuratedSample | RawSample], # 等待合成的样本集合
        api_fn: Callable[[str, str], str], # api_fn是一个可调用对象，接受两个字符串参数，最后返回一个字符串。 是外部传入的教师模型调用函数
        config: SynthesisConfig, # 合成参数与预算配置
        tracker: ProvenanceTracker # 记录样本处理结果
) -> list[CuratedSample]:
    """批量合成视觉证据响应，并执行预算控制与程序化回检。"""
    '''遍历L2筛选出的样本，
    首先先检查预算，超出预算就记录日志
    调用api_fn调用失败就记录日志
    调用verify_synthesized_cot回检，失败就记录日志
    都通过就构造新的CuratedSample，记录成功日志,返回合格样本
    '''
    # 初始化调用次数、获取最大调用次数、初始化合格样本列表、定义定义当前血缘记录阶段
    count = 0
    max_count = config.max_calls
    results: list[CuratedSample] = []
    stage = 'L3_合成回检'

    for sample in samples:
        # 检查调用次数是否达到上线
        if count >= max_count:
            tracker.log(
                sample_id=sample.sample_id,
                source=sample.source,
                stage=stage,
                decision='rejected',
                reason_code='超出预算熔断'
            )
            continue
        # 构造视觉提示词 先计数后调取api
        prompt = build_grounded_cot_prompt(sample)
        count += 1

        # 尝试调用教师模型
        try:
            # 获得响应文本
            response_text = api_fn(sample.image_path, prompt)
        except Exception: # 常规异常总父类
            tracker.log(
                sample_id=sample.sample_id,
                source=sample.source,
                stage=stage,
                decision='rejected',
                reason_code='API调用失败'
            )
            continue

        # 调用响应回检函数
        is_pass, reason, evidence  = verify_synthesized_cot(
            response_text=response_text,
            sample=sample,
            config=config
            )
        # 如果失败就记录
        if not is_pass:
            tracker.log(
                sample_id=sample.sample_id,
                source=sample.source,
                stage=stage,
                decision='rejected',
                reason_code=reason
            )
            continue

        # 构造一个新的CuratedSample对象存入是否通过valide、reason是什么、evidence内容
        # 原始输入对象不变,L3要保留L2阶段的信息
        metadata = deepcopy(sample.metadata)
        metadata['teacher_model'] = config.model_name

        curated = CuratedSample(
            sample_id=sample.sample_id,
            source=sample.source,
            task_type=sample.task_type,
            image_path=sample.image_path,
            image_size=sample.image_size,
            question=sample.question,
            answer=sample.answer,
            answer_aliases=sample.answer_aliases.copy(), # 结束外层列表容器共享引用, 浅拷贝共享内部对象
            evidences=evidence,
            metadata=metadata,
            cot_response=response_text,
        )
        # 保留已有的L2难度信息与样本属性
        if isinstance(sample, CuratedSample):
            curated.pass_at_8 = sample.pass_at_8
            curated.difficulty_bucket = sample.difficulty_bucket
            curated.is_adversarial = sample.is_adversarial

        # 计入日志
        tracker.log(
            sample_id=sample.sample_id,
            source=sample.source,
            decision='kept',
            stage=stage,
            reason_code='正常'
        )
        results.append(curated)

    return results

# 负责对抗图文矛盾负样本的合成,失败日志由上层调用者负责记录
def synthesize_adversarial_sample(
        sample: RawSample,
        api_fn: Callable[[str, str], str],
        config: SynthesisConfig
) -> CuratedSample | None:
    '''调用教师模型生成单条对抗图文核验样本'''

    # 构造对抗样本提示词
    prompt_text = build_adversarial_prompt(sample)

    # 尝试调用教师模型
    try:
        # 获取原始响应文本
        response_text = api_fn(sample.image_path, prompt_text)
    except Exception:
        return None

    # 如果响应不是字符串，返回None
    if not isinstance(response_text, str):
        return None
    # 尝试解析JSON获得python对象，失败了就返回None
    try:
        data = json.loads(response_text)
    except json.JSONDecodeError:
        return None

    if not isinstance(data, dict):
        return None

    # 提取诱导性问题，提取纠错响应
    misleading_question = data.get('misleading_question')
    cot_response = data.get('cot_response')

    # 如果他俩不是非空字符串就返回None
    if not isinstance(misleading_question, str) or not misleading_question.strip():
        return None
    if not isinstance(cot_response, str) or not cot_response.strip():
        return None

    # 深拷贝原始样本的metadata记录原始样本ID和教师模型名称
    metadata = deepcopy(sample.metadata)
    metadata['parent_sample_id'] = sample.sample_id
    metadata['teacher_model'] = config.model_name

    # 构造新的对抗样本
    curated = CuratedSample(
        sample_id=f'{sample.sample_id}_adv',
        source='adv_verify',
        task_type=TaskType.ADVERSARIAL_VERIFY,
        image_path=sample.image_path,
        image_size=sample.image_size,
        question=misleading_question.strip(),
        answer='不一致',
        is_adversarial=True,
        metadata=metadata
    )

    #使用新的对抗样本函数进行回检
    is_passed, _, evidences = verify_synthesized_cot(
        response_text=cot_response,
        sample=curated,
        config=config
    )

    # 如果回检失败返回None
    if not is_passed:
        return None

    # 将通过验证的响应写入新样本，解析出的证据写入新样本
    curated.cot_response = cot_response
    curated.evidences = evidences

    return curated

# 定义 API 适配器构造函数
def make_openai_compatible_api_fn(
    model_name: str = "qwen-vl-max",
) -> Callable[[str, str], str]:
    """创建兼容 OpenAI 接口的视觉模型调用函数。"""
    from openai import OpenAI # 延迟导入OpenAI SDK

    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError('模型名称必须是非空字符串')
    
    client = OpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ["OPENAI_BASE_URL"],
        max_retries=0,# 关闭自动重试
    )

    def api_fn(image_path: str, prompt: str) -> str:
        """读取标准化 JPEG 图片并请求视觉模型。"""
        # 读字节 -> 转纯文本(Base64) -> 贴身份标签(Data URL)
        # 以二进制只读‘rb’一次性把整张图片的原始字节读入内存
        image_bytes = Path(image_path).read_bytes() # 接受图片路径和提示词，读取本地图片二进制内容
        # base64二进制转文本”编码协议
        encoded = base64.b64encode(image_bytes).decode("ascii") # 将图片转换成 Base64 字符串
        image_url = f"data:image/jpeg;base64,{encoded}" # 构造图片 Data URL
        # 协议头 MIME 类型 编码方式 图片本体文本

        response = client.chat.completions.create(
            model=model_name,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": prompt},
                ],
            }],
        )

        text = response.choices[0].message.content if response.choices else None
        if not isinstance(text, str) or not text.strip():
            raise ValueError("视觉模型未返回有效的文本响应")

        return text

    return api_fn

    
        
    
