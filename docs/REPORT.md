# 电力领域 LLM 微调实验报告

**项目**：finetune-electric — Qwen2.5-7B-Instruct 的 LoRA SFT + GRPO 两阶段微调
**日期**：2026-12-03
**代码**：github.com/liutiegen/finetune-electric（commit `a5efa57`）
**产物**：`oss://bucket-finetune-electric/output/`
**环境**：ACK `c8e961b19862545eb8a23501ac78cbc31`（cn-shanghai-n），单节点
`ecs.gn7t-c16g1.4xlarge`，NVIDIA RTX 3090 24 GB

---

## 1. 结论摘要

| 指标 | baseline | SFT 后 | SFT+GRPO 后 |
|---|---|---|---|
| C-Eval 注册电气工程师（主指标，339 题） | 0.6047 | **0.6342** | 0.6313 |
| CMMLU 电气工程（172 题） | 0.8605 | 0.8605 | 0.8605 |
| MMLU electrical engineering（145 题） | 0.7172 | 0.7034 | 0.7034 |
| macro（三任务均值） | 0.7275 | **0.7327** | 0.7317 |
| micro（656 题合计） | 0.6966 | **0.7088** | 0.7073 |

主指标 **+2.65 pp**（SFT 单独 +2.95 pp），**但统计上不显著**（配对 McNemar 精确检验
p=0.188）。方向一致、幅度小，属于"值得继续验证"，而不是"已证明提升"。
656 题规模下，2~3 pp 的变化基本落在抽样噪声内。

**GRPO 未在 SFT 之上带来增益**（0.6342 → 0.6313，−0.29 pp）。
原因已从训练日志定位到根因（见 5.2），不是超参问题，而是提示词池对当前策略已饱和。

---

## 2. 任务设计

### 2.1 为什么选这套评测

电力领域没有权威统一基准。ElecBench（IEEE PESGM 2025）仅开源每类 72 题，且为开放式
问答、需 LLM-as-judge 打分——裁判模型的方差大于要测量的效应。因此选用**有确定答案的
多选题**：判分是字符串比对，无裁判模型，完全可复现。

| 任务 | 来源 | 划分 | 题数 |
|---|---|---|---|
| `ceval_electrical_engineer` | C-Eval `electrical_engineer` | test | 339 |
| `cmmlu_electrical_engineering` | CMMLU `electrical_engineering` | test | 172 |
| `mmlu_electrical_engineering` | MMLU `electrical_engineering` | test | 145 |

合计 **656 题**，5-shot，greedy 解码，固定 seed=1234。

### 2.2 数据隔离（可信度的前提）

- **评测集**：上表三个学科的 **test** split，任何训练脚本都不读取。
- **训练集**：同族但**不同学科**——注册计量师(219)、大学物理(278)、
  MMLU 概念物理(235)、高中物理(326) 的 test split，共 1058 题；
  另加中文火电领域指令语料 1323 条。
- **自动校验**：构建时对训练/评测全部题目做标点无关归一化后取哈希交集，
  断言 **0 重叠**，写入 `sft/build_stats.json`；不通过则构建失败。

被评测的两个学科（`electrical_engineer` / `electrical_engineering`）从未进入训练数据。

### 2.3 训练数据构成

| 来源 | 条数 |
|---|---|
| 注册计量师（C-Eval test） | 219 |
| 大学物理（C-Eval test） | 278 |
| 高中物理（C-Eval test） | 326 |
| MMLU 概念物理（test） | 235 |
| 中文火电指令语料 | 1323 |
| **SFT 合计** | **2381** |
| GRPO 提示词（C-Eval 四科） | 570 |

---

## 3. 方法

### 3.1 模型与 LoRA

- 基座：`Qwen/Qwen2.5-7B-Instruct`，7,655,986,688 参数
- LoRA：r=16，alpha=32，dropout=0.05，覆盖全部 7 个投影层
  （`q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`）
- 可训练参数：**40,370,176（0.527%）**
- 注入前用 `named_modules()` 断言目标层真实存在——peft 接受空目标列表且不报错，
  那会得到行为与基座完全一致的"微调"模型

### 3.2 SFT

- `SFTTrainer`，1 epoch / 149 步，batch 2 × grad_accum 8，lr 1e-4（cosine，3% warmup）
- bf16 + gradient checkpointing，max_length 1024
- **`assistant_only_loss=True`**：损失只覆盖助手回答的字母，不覆盖题干，
  实测监督位点 **3/95**。若退回全序列损失，模型会学着复述长题干而不是作答，
  在这类"长题干 + 单字母答案"数据上是灾难性的
- 结果：train_loss 1.7635，mean_token_accuracy 0.667，训练 726 s（含 staging 共 951 s）

### 3.3 GRPO

- 从 SFT 合并权重继续；r=16，lr 1e-5，num_generations=4，max_completion_length=320
- 两个可验证奖励相加：**格式奖励**（输出为独立字母 A–D）+ **准确率奖励**（字母等于标准答案）
- 200 步，训练 372 s（含合并保存共 658 s）
- 不需要奖励模型：答案可校验——这是选 GRPO 而非 PPO 的直接原因，也省掉一个 7B 价值网络

### 3.4 评测一致性

baseline 与训练后评测**只有 MODEL_PATH 不同**，代码、提示词模板、few-shot 数、
解码参数完全一致。提示词渲染器（`common/bench.py`）由训练与评测共用，确保模型训练时
见到的字符串形状就是被打分的形状。这是"差值归因于权重"而非"两套脚本差异"的唯一保证。

---

## 4. 结果

### 4.1 逐任务

| 任务 | n | baseline | SFT | SFT+GRPO | Δ(baseline→GRPO) |
|---|---|---|---|---|---|
| C-Eval 电气工程师 | 339 | 0.6047 | 0.6342 | 0.6313 | **+2.65 pp** |
| CMMLU 电气工程 | 172 | 0.8605 | 0.8605 | 0.8605 | 0.00 pp |
| MMLU EE | 145 | 0.7172 | 0.7034 | 0.7034 | −1.38 pp |

### 4.2 显著性检验

先做双比例 z 检验（独立样本假设），再做 **McNemar 配对检验**——同一批题前后各跑一次，
配对口径更有力，是更合适的统计量。两者结论一致：

| 对比 | 新增答对 | 新增答错 | 净变化 | McNemar 精确 p |
|---|---|---|---|---|
| baseline → SFT（主指标 339 题） | 26 | 16 | **+10** | 0.164 |
| baseline → SFT+GRPO（主指标 339 题） | 23 | 14 | **+9** | 0.188 |
| baseline → SFT（656 题） | 37 | 29 | +8 | 0.389 |
| baseline → SFT+GRPO（656 题） | 34 | 27 | +7 | 0.443 |

CMMLU 前后完全无变化（各 6 题进出，净 0），MMLU 净 −2 题。
**结论：净提升约 9~10 题 / 339 题，方向稳定为正，但 p≈0.17~0.19，未达显著。**
要测到这个效应量的显著性，评测集需再扩大约 3~4 倍。

### 4.3 耗时与成本

| 阶段 | 耗时 |
|---|---|
| baseline 评测 | 209.6 s |
| SFT 训练 | 951.4 s（纯训练 726 s） |
| SFT 评测 | 207.0 s |
| GRPO 训练 | 657.7 s（纯训练 372 s） |
| GRPO 评测 | 201.6 s |
| 汇总对比 | 0.2 s |
| **合计** | **2228.5 s ≈ 37 分钟** |

gn7t-c16g1.4xlarge 约 11.7 元/小时 → 本轮 GPU 成本约 **7.3 元**。

### 4.4 产物清单

| 内容 | 路径 | 大小 |
|---|---|---|
| SFT 合并权重 | `output/sft_lora/merged_model/` | 15.23 GB（4 分片） |
| GRPO 合并权重 | `output/grpo_lora/merged_model/` | 15.23 GB（4 分片） |
| SFT adapter | `output/sft_lora/adapter/` | 161.5 MB |
| GRPO adapter | `output/grpo_lora/adapter/` | 161.5 MB |
| 三次评测结果 + 逐题预测 | `output/{baseline,sft_finetuned,grpo_finetuned}/` | — |
| 汇总对比 | `output/comparison.json` | — |
| 镜像 | ACR `repo-finetune-electric:elec-v1` | 10.34 GB，digest `02bee213…52d` |

---

## 5. 分析与失败模式

### 5.1 为什么 CMMLU 一动不动

baseline 已达 0.8605（148/172）。4 选 1 多选题上 0.86 已接近该题库可测上限
（剩余错题多为需精确计算的题目）。这是天花板效应，不是训练无效。

### 5.2 GRPO 为什么没起作用（已定位到根因）

从 200 步训练日志最后 39 个记录步统计：

| 指标 | 值 | 含义 |
|---|---|---|
| `frac_reward_zero_std` | 均值 0.872，**74%（29/39）的步等于 1.0** | 组内 4 个采样奖励完全相同 |
| `grad_norm` | **仅 10/39 步非零** | 74% 的步没有任何梯度 |
| `reward_format` | 恒为 1.0 | 格式早已学会 |
| `reward_accuracy` | 均值 0.772 | 多数题本来就会 |
| 生成长度 | 恒为 2 token（就是"B"这么长） | 无推理过程 |
| entropy | 0.0184 → 0.0030 | 策略几乎确定性 |

**根因**：SFT 之后模型对这 570 道提示词在 `num_generations=4` 下几乎全对，组内优势恒为
零，GRPO 无从学习。这不是超参问题——增加步数只会让策略更确定。
换句话说：GRPO 花了 11 分钟 GPU 时间，梯度只在 26% 的步上流动。

**正确修法**（下一步）：换成当前策略"有时对有时错"的题，即正确率落在 30%~70% 的难度带，
例如多步潮流计算、短路电流计算、继电保护整定这类需要数值推理的题；
或在采样阶段直接过滤全对提示词，并加大 `num_generations` 到 8。

### 5.3 提升来自哪里

SFT 数据里 1058 道物理/计量题与评测的电气工程题**学科相邻但不同**，
且逐题哈希交集为 0，CMMLU/MMLU 用完全不同的题目也未见显著退化，因此不是记忆泄漏。
更可能是模型学会了"只输出字母"的窄分布回答格式。

但需注意：baseline 在三个任务上 **unparsed 全为 0**，即格式本来就 100% 正确。
所以提升不是"格式修好了"，而是确实多答对了 9~10 道知识题。

---

## 6. 工程实现中的坑（均已修复并写入代码注释）

1. **`SFTConfig` 在 trl 1.19 没有 `warmup_ratio`**，传入直接 TypeError，且在第一步训练之前就崩。
   应传 `warmup_steps=0.03`（float 表示比例）。为此把探测 pod 改成**真实构造
   `SFTConfig`/`GRPOConfig`**，让这类签名漂移在 CPU 阶段暴露，而不是等 GPU 节点开始计费。
2. **`--nodepool-info` 必须传 JSON**。`name=x type=ess` 会被当成一个长名字，
   报错却是 `InvalidParameter.NodePoolName`，指向完全错误的原因。
3. **`$( )` 里的 `die` 杀不掉父进程**：`POOL=$(mk_pool ...)` 失败后父进程继续执行并打印
   "STAGE PASSED"。已改为函数 `return 1` + 主进程判空。
4. **ConfigMap 挂载是软链**，`Path(__file__).resolve()` 拿不到源码根（`parents[1]` 指向
   `..data/`），导致 `ModuleNotFoundError`。已改为优先使用固定容器路径。
5. **缩容到 0 ≠ 实例释放**：ESS 节点带删除保护，且集群删除后 SNAT 条目仍在，
   使 vSwitch 无法删除。teardown 已补齐这两步。
6. **teardown 非幂等 + `set -u` 下未定义变量**：在最后一步崩掉，让"已成功释放"看起来像失败。

---

## 7. 复现方式

```bash
bash scripts/stage0_check.sh     # 环境/资源/预检，只读
bash scripts/stage2_build.sh     # ACR 云端构建镜像（需先 push 代码）
bash scripts/stage3a_cluster.sh  # 建集群 + 节点池（初始 0 节点，不计费）
bash scripts/stage3b_run.sh      # 建卷 → CPU 探测 → 扩 GPU → 跑流水线
bash scripts/teardown.sh         # 释放全部资源，幂等可重跑
```

资源已全部释放：集群删除、节点池归零、资源组内 ECS 数量 = 0、自建 vSwitch 已删。
仅保留 OSS 产物与 ACR 镜像。

---

## 8. 下一步建议

1. **把评测集扩到 2000+ 题**。339 题的分辨率不足以判断 2~3 pp 的效应；可合并
   C-Eval/CMMLU/MMLU 中所有电力相关学科，或引入 ElecBench 的 72 题作定性补充。
2. **重做 GRPO 提示词池**。筛出 SFT 模型正确率 30%~70% 的题（数值计算类），
   或在采样前过滤全对样本，确保组内方差非零。这是当前最大的浪费点。
3. **验证更多 SFT epoch**。目前 1 epoch 149 步即结束，loss 仍在下降；
   但继续训练有过拟合小众题库的风险，需留验证集观察。
4. 若要以结论形式对外汇报，建议以 **+5 pp 以上**为目标重新设计数据
   （更多电力专业真题、计算类题目），而不是在现有数据上调参。