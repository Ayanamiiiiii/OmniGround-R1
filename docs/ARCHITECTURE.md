# OmniGround-R1: 完整工程架构设计文档

> **项目定位**：面向复杂高密图文场景（文档表单、数据图表、商品详情页、真实生活文字/标识）的**“视觉证据可溯源”推理与抗幻觉多模态后训练系统**。  
> **目标硬件**：1–2 × NVIDIA A100 (80GB, `sm_80`) + 100GB SSD + 50–100 元强视觉模型 API 预算。  
> **开发周期**：5–6 周（注重源码级掌握每个核心模块）。

---

## 零、第一性原理总准则（First-Principles Manifesto）

> **强制约束**：本项目的所有架构设计、代码实现、参数选择与代码审查（包括 Antigravity、Codex 及所有协作者）均必须**严格遵循第一性原理（First Principles），从底层逻辑出发**：

1. **回到问题本质与物理/数学边界，拒绝经验盲从**：
   - 不因“别人论文/开源脚本这么写”就照抄；每个设计决策都必须先问清最底层的因果链（例如：数据为什么脏、多模态 RL 为什么会视觉遗忘、显存/磁盘的精确字节账怎么算）。
2. **每个阈值、公式与数据结构都必须从数学定义域出发严格校验**：
   - 从数学不变量（Invariants）反推边界条件与防呆逻辑（如概率必须在 `[0, 1]` 且下界 $\le$ 上界、坐标满足 $0 \le x_1 < x_2 \le 1000$、拉普拉斯不能用无符号 `uint8`、GRPO 组内方差为 0 时梯度消失）。
3. **先拆穿黑盒、手工小数字验算，再工程化抽象**：
   - 核心模块（数据清洗、Reward 验证、DeepSpeed SFT Loss Mask、GDPO/DAPO/GSPO/PAPO Loss）必须先用最小数字/张量把每一步形状与梯度流推演清楚、通过本地纯 CPU 单元测试，再上 A100 跑实验。
4. **一切改进必须可归因、可消融、可证伪**：
   - 任何声称有效的清洗策略、Reward 分量或 RL 算法微创新，都必须设置严格对照组（Ablation Study）并用可复现指标证明真实因果收益。

---

## 一、系统总体架构（End-to-End Architecture）

```mermaid
flowchart TD
    subgraph S1["Stage 1: 自动化多模态数据闭环 (Data Flywheel)"]
        A1["多域开源图文采集<br/>(DocVQA / ChartQA / Visual-CoT / 中文真实图文)"] --> A2["L1 卫生与去重层<br/>(分辨率 / 模糊度 / pHash / SigLIP 语义去重)"]
        A2 --> A3["L2 难度感知挖掘层<br/>(vLLM Pass@8 筛选中难区间 [0.125, 0.75])"]
        A3 --> A4["L3 定向 API 合成层<br/>(BBox 证据锚点 CoT + 对抗图文矛盾负样本)"]
        A4 --> A5["L4 程序化回检与通用回放配比<br/>(20% 通用图文防灾难性遗忘 + Provenance 血缘日志)"]
    end

    subgraph S2["Stage 2: 冷启动监督微调 (Cold-Start SFT)"]
        B1["Qwen3-VL-4B-Instruct 基座"] --> B2["手写 DeepSpeed ZeRO-2 Trainer<br/>(BF16 + FlashAttn-2 + Response Loss Mask + ViT 分层学习率)"]
        A5 --> B2
        B2 --> B3["SFT Checkpoint (Exp 1b)"]
    end

    subgraph S3["Stage 3: 感知增强在线强化学习 (EasyR1 / verl)"]
        B3 --> C1["HybridEngine Rollout<br/>(vLLM 采样 G=8 组候选响应)"]
        C1 --> C2["三维程序化可验证奖励<br/>R_acc + R_evid(GIoU+OCR) + R_fmt"]
        C2 --> C3["GDPO 多奖励解耦组内归一化"]
        C3 --> C4["DAPO 动态采样 + Clip-Higher<br/>(对照实验: GSPO 序列级裁剪)"]
        C4 --> C5["PAPO 视觉扰动隐式感知 KL 正则<br/>+ Double Entropy 正则"]
        C5 --> C6["FSDP 反向传播与权重同步"]
        C6 --> C1
    end

    subgraph S4["Stage 4: 全方位权威评测与可溯源 Demo"]
        C6 --> D1["公开基准评测<br/>(HallusionBench / OCRBench / MME-RealWorld-CN / ChartQA / MMStar)"]
        C6 --> D2["幻觉与忠实度专项诊断<br/>(NRFR / Visual Sensitivity Drop / Evidence IoU@0.5)"]
        C6 --> D3["Gradio 视觉证据框高亮可交互 Demo"]
    end
```

---

## 二、代码仓库模块划分（Repository Structure）

```text
OmniGround-R1/
├── README.md                      # 公开项目主页（架构图、消融总表、复现指南）
├── pyproject.toml                 # 包管理、依赖与 pytest/ruff 配置
├── requirements.txt               # A100 (CUDA 12.x / sm_80) 精确依赖锁定
├── .gitignore                     # 严格隔离权重、数据、Checkpoints 与私有学习文档
├── docs/
│   └── ARCHITECTURE.md            # 本文档：完整工程架构、数学公式与验收标准
├── configs/
│   ├── data_pipeline.yaml         # 数据清洗阈值、去重参数、Pass@8 区间、API 配额
│   ├── sft_deepspeed_z2.yaml      # DeepSpeed ZeRO-2 冷启动 SFT 超参配置
│   ├── ds_zero2.json              # DeepSpeed ZeRO-2 原生 JSON 配置
│   └── rl_omniground.yaml         # EasyR1/verl FSDP+vLLM + DAPO/GDPO/PAPO 消融配置
├── scripts/
│   ├── check_env.py               # 一键硬件/CUDA/BF16/FlashAttn/SSD 空间体检脚本
│   ├── setup_env.sh               # A100 一键环境初始化脚本（含 HF 缓存重定向）
│   ├── run_data_pipeline.sh       # 端到端数据飞轮执行入口
│   ├── run_sft.sh                 # DeepSpeed ZeRO-2 启动入口
│   ├── run_rl.sh                  # EasyR1/verl 多组消融统一启动入口
│   └── run_eval.sh                # 公开基准 + NRFR / 视觉敏感度一键评测入口
├── src/
│   └── omniground/
│       ├── __init__.py
│       ├── data/                  # 【Week 1-2】数据闭环模块
│       │   ├── schema.py          # 统一数据结构与 BBox [0,1000] 坐标规范契约
│       │   ├── provenance.py      # 追加式样本级血缘追踪器与漏斗统计报告生成器
│       │   ├── filters.py         # L1 图像清晰度、长宽比、pHash 与 CLIP/SigLIP 语义去重
│       │   ├── pass_at_k.py       # L2 vLLM 离线 Pass@K 难度挖掘与分桶器
│       │   ├── synthesizer.py     # L3 API 定向合成（证据 CoT + 对抗图文矛盾负样本）
│       │   └── builder.py         # L4 程序化回检、通用回放混合与 Parquet 打包
│       ├── sft/                   # 【Week 2】手写透明化 DeepSpeed SFT 模块
│       │   ├── dataset.py         # 多模态动态分辨率 Collator 与 Response-Only Loss Mask
│       │   └── trainer.py         # 精简 DeepSpeed ZeRO-2 训练主循环（含 ViT 分层 LR）
│       ├── rl/                    # 【Week 3-4】多模态 RL 核心微创新模块
│       │   ├── rewards/
│       │   │   ├── parser.py      # 严格 <think>/<evidence bbox>/<answer> 解析器
│       │   │   ├── accuracy.py    # R_acc：数值容差 / 标准化文本 / 对抗二分类验证器
│       │   │   ├── evidence.py    # R_evid：BBox GIoU/IoU + OCR 文本忠实度验证器
│       │   │   └── composite.py   # 三维奖励聚合接口（返回分离分量供 GDPO 使用）
│       │   ├── losses/
│       │   │   ├── advantages.py  # Vanilla GRPO vs. GDPO 多奖励解耦优势计算
│       │   │   ├── policy_loss.py # GRPO / DAPO(Clip-Higher+DynSample) / GSPO(Seq-level)
│       │   │   └── papo.py        # 图像扰动算子 + 隐式感知 KL 正则 + Double Entropy
│       │   └── easyr1_adapter.py  # 将自研 Reward/Loss 无缝挂载到 EasyR1/verl 的适配层
│       └── eval/                  # 【Week 5-6】评测与专项诊断模块
│           ├── metrics.py         # Acc / IoU@0.5 / Evidence Faithfulness / NRFR
│           ├── visual_sensitivity.py # 遮挡敏感度（Visual Sensitivity Drop）诊断脚本
│           └── badcase_analyzer.py   # 失败样本自动归类与可视化 HTML 报告生成器
├── data/
│   └── samples/                   # 仅存放 5–10 条脱敏极简 Debug 样例（< 2MB）
└── tests/                         # 全量纯 CPU 单元测试（零 GPU 费用验证核心逻辑）
    ├── test_data_schema.py
    ├── test_provenance.py
    ├── test_filters.py
    ├── test_rewards.py
    ├── test_gdpo_dapo_gspo.py
    └── test_papo_loss.py
```

---

## 三、统一数据 Schema 与输出格式契约

### 1. 模型输出格式契约（Grounded Reasoning Format）

所有冷启动 SFT 与在线 RL 阶段统一强制以下结构化输出（坐标采用与 **Qwen2.5-VL / Qwen3-VL 原生一致的 `[0, 1000]` 归一化整数坐标 `[x1, y1, x2, y2]`**，彻底消除不同分辨率图片间的像素尺度歧义）：

```xml
<think>
首先定位图表右上角 2025 年营收柱状图，提取数值证据：<evidence bbox="[620, 185, 780, 410]">2025 Q4 Revenue: 42.8M</evidence>。
再对比左侧 2024 年同期数据：<evidence bbox="[210, 260, 370, 410]">2024 Q4 Revenue: 32.0M</evidence>。
计算同比增长率：(42.8 - 32.0) / 32.0 = 33.75%。
</think>
<answer>33.75%</answer>
```

- **对抗图文核验任务（Adversarial Verification）**：
  - 当题目给出一段包含诱导性错误陈述的文案时，模型必须在 `<evidence bbox="...">` 中引用原图中的**真实反证**，并在 `<answer>` 中输出 `不一致`（或具体纠错值），杜绝顺着文案胡说。

### 2. 核心数据 Schema（对应 `src/omniground/data/schema.py`）

| 字段名 | 类型 | 说明 |
| :--- | :--- | :--- |
| `sample_id` | `str` | 全局唯一 ID（如 `chartqa_001245`） |
| `source` | `str` | 数据源标识（`docvqa` / `chartqa` / `visual_cot` / `cn_realworld` / `adv_verify` / `replay_general`） |
| `task_type` | `Literal` | `grounded_qa` / `numeric_reasoning` / `adversarial_verify` / `general_replay` |
| `image_path` | `str` | 相对路径或 Parquet 内嵌压缩 JPEG 字节 |
| `image_size` | `tuple[int, int]` | 原图 `(width, height)`，用于绝对像素 $\leftrightarrow$ `[0, 1000]` 互转 |
| `question` | `str` | 用户问题（含统一系统指令约束） |
| `answer` | `str` | 标准化 Ground-Truth 答案（支持多同义词列表 `answer_aliases`） |
| `evidences` | `list[EvidenceItem]` | 视觉证据列表，每项含 `bbox: [x1, y1, x2, y2]`（`[0, 1000]` 整数）与 `text: str`（可选 OCR/事实文本） |
| `cot_response` | `Optional[str]` | 冷启动 SFT 阶段合成并校验通过的完整 `<think>...<answer>` 响应 |
| `pass_at_8` | `Optional[float]` | 基座模型 Pass@8 正确率（`0.0 ~ 1.0`），用于难度分桶 |
| `difficulty_bucket` | `Optional[str]` | `easy` (`>0.75`) / `medium_hard` (`[0.125, 0.75]`) / `impossible_or_noisy` (`0.0`) |

### 3. 血缘追踪日志 Schema（`provenance.jsonl`）

每条样本在清洗流水线任何一级被拒绝、降采样或修改时，**不静默丢弃**，而是追加写入一条 JSONL 记录：

```json
{
  "sample_id": "docvqa_008912",
  "source": "docvqa",
  "stage": "L1_blur_filter",
  "decision": "rejected",
  "reason_code": "LOW_LAPLACIAN_VARIANCE",
  "metrics": {"laplacian_var": 18.4, "threshold": 50.0},
  "timestamp": "2026-12-15T10:12:03Z"
}
```

---

## 四、三维可验证 Reward 与 GDPO 解耦公式

### 1. 三个正交的程序化可验证奖励（零外部 RM 成本，防 RM 自身被 Hack）

给定模型采样输出 $y$，先经 `parser.py` 解析出 `(think_text, pred_evidences, pred_answer)`：

1. **格式奖励 $R_{\text{fmt}}(y) \in [0, 1]$**：
   - 同时具备唯一、合法嵌套的 `<think>...</think>` 与 `<answer>...</answer>` 得 `+0.5`；
   - 至少包含 1 个语法合法的 `<evidence bbox="[x1, y1, x2, y2]">...</evidence>` 且坐标满足 $0 \le x_1 < x_2 \le 1000,\ 0 \le y_1 < y_2 \le 1000$ 得 `+0.5`（否则按违规比例扣分）。

2. **答案准确奖励 $R_{\text{acc}}(y, y^*) \in [0, 1]$**：
   - **数值题**：提取规范化浮点数，若相对误差 $\frac{|\hat{v} - v^*|}{\max(|v^*|, 10^{-6})} \le 0.01$（1% 容差）得 `1.0`，否则 `0.0`；
   - **对抗核验二分类**：标准化匹配“一致/不一致/Yes/No”，完全匹配得 `1.0`；
   - **开放文本 / OCR 问答**：采用 **ANLS（Average Normalized Levenshtein Similarity）**，高于阈值 `0.5` 返回连续分值，低于阈值截断为 `0.0`。

3. **视觉证据忠实度奖励 $R_{\text{evid}}(y, E^*) \in [-0.2, 1.0]$**：
   - 对预测证据集合 $\hat{E} = \{(\hat{b}_i, \hat{t}_i)\}$ 与真实证据集合 $E^* = \{(b^*_j, t^*_j)\}$ 做最大权二分匹配（或贪心匹配）：
     - 若存在真值框 $b^*_j$，计算空间定位分 $s_{\text{box}} = \max(0, \text{GIoU}(\hat{b}_i, b^*_j))$（或平滑 IoU）；
     - 若存在真值文本 $t^*_j$，计算引用原文忠实分 $s_{\text{txt}} = \text{ANLS}(\hat{t}_i, t^*_j)$；
     - 单条证据匹配得分：$s_{ij} = \alpha s_{\text{box}} + (1-\alpha) s_{\text{txt}}$（缺失其中一项时退化为另一项全权重）。
   - **防幻觉堆砌惩罚**：若预测证据数量 $|\hat{E}| > 2 |E^*| + 2$（试图乱写一堆框碰运气），施加线性惩罚（最低至 `-0.2`）。

### 2. GDPO 多奖励解耦组内归一化（借鉴 NVIDIA GDPO, `arXiv:2601.05242`）

对同一 Prompt $q$ 采样 $G$ 个响应 $\{y_1, \dots, y_G\}$：
- **Vanilla GRPO 的缺陷**：先计算总分 $r_i = \sum_k w_k r_i^{(k)}$，再统一算 $A_i = \frac{r_i - \mu(r)}{\sigma(r) + \varepsilon}$。当某个维度方差极大（如 $R_{\text{acc}} \in \{0,1\}$）而另一维度细粒度变化较小时，细粒度证据信号会被彻底淹没（Advantage Collapse）。
- **GDPO 改进公式（我们的实现）**：
  1. 对每个奖励维度 $k \in \{\text{acc}, \text{evid}, \text{fmt}\}$ **独立做组内归一化**：
     $$\tilde{A}_i^{(k)} = \frac{r_i^{(k)} - \text{mean}_{j=1..G}(r_j^{(k)})}{\text{std}_{j=1..G}(r_j^{(k)}) + \varepsilon}$$
     *(注：若某维度组内方差为 0，即全同，则该维度 $\tilde{A}_i^{(k)} = 0$，不引入除零噪声)*
  2. 按权重 $w_k$（默认 $w_{\text{acc}}=0.55,\ w_{\text{evid}}=0.30,\ w_{\text{fmt}}=0.15$）线性聚合后，再做一次全局 Batch 级标准化保持梯度尺度稳定：
     $$A_i^{\text{GDPO}} = \text{BatchNorm}\left(\sum_{k} w_k \tilde{A}_i^{(k)}\right)$$

---

## 五、Policy Loss 底层改动点（DAPO + GSPO + PAPO）

我们在 `src/omniground/rl/losses/` 中以高度可读、独立可测的 PyTorch 函数实现所有核心 Loss，并通过 `easyr1_adapter.py` 挂载到 `EasyR1/verl` 的 Actor 更新循环中：

### 1. DAPO：Dynamic Sampling + Clip-Higher（`arXiv:2503.14476`）
- **Dynamic Sampling**：在 Rollout 后、Advantage 计算前，过滤掉组内 $R_{\text{acc}}$ 全为 `1.0` 或全为 `0.0`（$\sigma(R_{\text{acc}}) < 10^{-6}$）的无效 Prompt 组，持续补采直至凑满有效 Batch Size，避免空转梯度。
- **Clip-Higher 非对称裁剪 + Token-level Loss 聚合**：
  $$\mathcal{L}_{\text{DAPO}}(\theta) = -\frac{1}{\sum_{i=1}^{G} |y_i|} \sum_{i=1}^{G} \sum_{t=1}^{|y_i|} \min\!\Big(\rho_{i,t}(\theta) A_i,\ \text{clip}\big(\rho_{i,t}(\theta), 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}\big) A_i\Big)$$
  其中 $\epsilon_{\text{low}} = 0.20$，$\epsilon_{\text{high}} = 0.28$（放宽正优势低概率 Token 的上升空间，防止熵过早坍缩）。

### 2. GSPO：序列级重要性比值对照实现（`arXiv:2507.18071`）
- 将 Token-level 比值 $\rho_{i,t}$ 替换为**长度归一化的序列级重要性比值** $\rho_i^{\text{seq}}$：
  $$\rho_i^{\text{seq}}(\theta) = \exp\!\left(\frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \Big(\log \pi_\theta(y_{i,t}|x, y_{i,<t}) - \log \pi_{\text{old}}(y_{i,t}|x, y_{i,<t})\Big)\right)$$
- 在序列维度做 PPO 裁剪（$\epsilon_{\text{seq}} \approx 3\times 10^{-4} \sim 4\times 10^{-4}$ 级别，注意 GSPO 裁剪阈值远小于 Token-level！），作为 Exp 3 对照实验验证长 CoT 方差稳定性。

### 3. PAPO：视觉扰动隐式感知 KL 正则 + Double Entropy（`arXiv:2507.06448`）
- **视觉扰动算子 $\mathcal{T}(I) \rightarrow \tilde{I}$**：对输入图像 $I$ 施加可配置的视觉退化（随机遮蔽 60% 图像 Patch + 高斯模糊，破坏细节文字与目标但保留大致尺寸，避免 ViT 维度变化）。
- **隐式感知损失（Implicit Perception Loss）**：
  复用已采样的 Rollout 序列 $y_i$，仅对正优势（或高准确率）样本额外做一次输入 $\tilde{I}$ 的 Teacher-Forcing 前向计算得到 $\log \pi_\theta(y_{i,t}|\tilde{I}, q, y_{i,<t})$，计算原图与扰动图策略分布的 KL 散度（最大化两者差异 = 最小化负 KL，并用 `clamp` 上界 $\tau_{\text{kl}}$ 防梯度爆炸）：
  $$\mathcal{L}_{\text{perc}}(\theta) = -\lambda_{\text{perc}} \cdot \frac{1}{N^+} \sum_{i: A_i > 0} \min\!\Big(\tau_{\text{kl}},\ \mathbb{D}_{\text{KL}}\big(\pi_\theta(\cdot|I, q) \,\|\, \pi_\theta(\cdot|\tilde{I}, q)\big)\Big)$$
- **Double Entropy 正则（防止靠熵崩塌 Hack 感知 Loss）**：
  同时监控原图策略熵 $\mathcal{H}(\pi_\theta(\cdot|I, q))$ 与扰动图策略熵 $\mathcal{H}(\pi_\theta(\cdot|\tilde{I}, q))$，对偏离目标熵下界施加温和正则惩罚 $\mathcal{L}_{\text{double\_ent}}$。
- **最终联合目标**：
  $$\mathcal{L}_{\text{OmniGround}}(\theta) = \mathcal{L}_{\text{DAPO+GDPO}}(\theta) + \beta \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) + \mathcal{L}_{\text{perc}}(\theta) + \lambda_{\text{ent}} \mathcal{L}_{\text{double\_ent}}(\theta)$$

---

## 六、分阶段工程验收标准（Acceptance Gates）

每个里程碑必须通过**硬性可验证验收标准**后，方可进入下一阶段：

| 阶段 | 核心交付物 | 硬性验收标准（Pass/Fail Gate） |
| :--- | :--- | :--- |
| **Gate 0 (Day 1–2)** | 仓库骨架 + `check_env.py` + 数据 Schema/血缘模块 | 1. 本地 `pytest tests/` 全绿；<br>2. `.gitignore` 严格排除 `AGENTS.md`/`learning/`/`01–03.md`/权重数据；<br>3. A100 上 `python scripts/check_env.py` 显示 `sm_80` + BF16 + FlashAttn-2 + vLLM + 可用 SSD ≥ 80GB 全绿。 |
| **Gate 1 (Week 1)** | 4 级数据清洗 + Pass@8 难例挖掘 + Exp 0 基线评测 | 1. 产出 `provenance_report.json`（清晰展示每一级过滤比例）；<br>2. 锁定中难样本池 ≥ 6,000 条；<br>3. 完成 Exp 0（`Qwen3-VL-4B` Zero-shot）在 HallusionBench / OCRBench / MME-RealWorld-CN / ChartQA / MMStar 的基线分数入表。 |
| **Gate 2 (Week 2)** | API 证据 CoT 与对抗负样本合成 + 手写 DeepSpeed ZeRO-2 SFT | 1. API 费用严格 ≤ 100 元，回检合格率 ≥ 80%，产出 3k 证据 CoT + 1.5k 对抗负样本；<br>2. 手写 DeepSpeed SFT 跑通 Loss 平滑下降且 Response-Only Mask 单测 100% 通过；<br>3. Exp 1b（精选 3k + 20% 通用回放）击败 Exp 1a（15k 原始数据），且 `MMStar` 退化 < 1.0%。 |
| **Gate 3 (Week 3)** | 三维程序化 Reward + `EasyR1` Vanilla GRPO (Exp 2) | 1. Reward 解析与 GIoU/OCR 计算 100% 过本地边界单测；<br>2. `EasyR1` 在 A100 上稳定跑通 ≥ 200 Steps 无 OOM；<br>3. 记录并定量观测到 Exp 2 的 **NRFR / Visual Sensitivity Drop** 基线痛点。 |
| **Gate 4 (Week 4)** | 手写 DAPO / GSPO / GDPO / PAPO 核心 Loss 并通过梯度单测 | 1. 所有 Loss 模块在本地 CPU Mock Tensor 上完成**数值正确性 + 梯度非 NaN + 视觉输入梯度非零**单测；<br>2. 成功挂载进 `EasyR1`，跑通 10-step 冒烟训练无报错。 |
| **Gate 5 (Week 5)** | Exp 3 / 4 / 5 完整消融 + 100 条 Badcase 深度归因 | 1. Exp 5（完整版）在核心基准全面优于 Exp 0 / 1b / 2，且 **HallusionBench 幻觉率与 NRFR 显著下降、Evidence IoU@0.5 显著提升**；<br>2. 产出 WandB 对比图（Reward / Entropy / KL / Response Length）与 Badcase 分类报告。 |
| **Gate 6 (Week 6)** | 公开 README + Gradio 可视化 Demo + 简历/面试复盘 | 1. 仓库代码整洁无私有文件泄漏；<br>2. Gradio Demo 可输入图片并实时绘制预测 `<evidence bbox>` 高亮框与 `<think>/<answer>`；<br>3. 完成面试高频深挖题自测。 |
