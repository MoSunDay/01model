# LLM-Zero2Hero 课程总览与全局学习地图

> **面向对象**：仅掌握基础 Python 的零基础小白，通过 **6 大递进式训练阶段（24 节实战精讲课）+ 1 篇 ORLM 工业级推理框架篇**，不依赖黑盒封装，从第 1 行张量运算一步步亲手训练、排雷、对齐、量化并部署出属于自己的小大模型。
> **📚 怕遇到英文黑话？先花 3 分钟扫一遍**：[全课程黑话大白话词典（L1 → L6 ORLM 一次性去魅手册）](qa/00_jargon_glossary.md)

---

## 一、全课程全景思维导图（Mermaid）

```mermaid
flowchart LR
    ROOT["LLM-Zero2Hero\n小白亲手训出大模型"]

    ROOT --> L0["L0 启蒙与训练心跳\n(#01-#04)"]
    L0 --> L0A["破除三大迷思 + 环境自检"]
    L0 --> L0B["4步心跳: Forward/Loss/Backward/Step"]
    L0 --> L0C["手写 Mini-Autograd 拓扑反传"]
    L0 --> L0D["Warmup + Cosine + AdamW 动态"]

    ROOT --> L1["L1 文本与手搓 GPT\n(#05-#08)"]
    L1 --> L1A["字符级 & BPE 分词器"]
    L1 --> L1B["Causal Attention + RoPE + 掩码"]
    L1 --> L1C["现代纯函数 GPT (RMSNorm/SwiGLU)"]
    L1 --> L1D["三连崩排雷: NaN/梯度消失/偷看未来"]

    ROOT --> L2["L2 评测先行与预训练\n(#09-#12)"]
    L2 --> L2A["Eval-First 裁判 + 故障注入 + 最差尾部"]
    L2 --> L2B["清洗/去重/Packing 赛马实验"]
    L2 --> L2C["单卡 Pre-training + AMP + 断点续训"]
    L2 --> L2D["迷你 Scaling Laws 单变量消融"]

    ROOT --> L3["L3 SFT 与 LoRA 微调\n(#13-#16)"]
    L3 --> L3A["对话模板 + Prompt=-100 Loss Masking"]
    L3 --> L3B["全参 SFT + 硬灌知识诱发幻觉实验"]
    L3 --> L3C["零黑盒手写 LoRA (B零初值 + Merge)"]
    L3 --> L3D["控制 Token + FSM 语法掩码工具调用"]

    ROOT --> L4["L4 RL 对齐与反事实\n(#17-#20)"]
    L4 --> L4A["手写 DPO: 偏好对 + 冻结 Ref + β"]
    L4 --> L4B["GRPO/RLVR: 组采样 + 可验证规则裁判"]
    L4 --> L4C["撤KL复现 Reward Hacking + 双门禁"]
    L4 --> L4D["反事实翻转 + 无关零漂移戳破假聪明"]

    ROOT --> L5["L5 系统算账与部署\n(#21-#24)"]
    L5 --> L5A["显存四件套公式 + Checkpointing"]
    L5 --> L5B["safetensors + FP16/INT8混合头量化"]
    L5 --> L5C["手写 KV-Cache 增量解码 + 采样控制台"]
    L5 --> L5D["端到端毕业实战 + 一键离线复现"]

    ROOT --> L6["L6 生产推理框架: ORLM\n(Zig + CUDA 引擎)"]
    L6 --> L6A["mmap 安全加载 + FP8 Block-128 GEMV"]
    L6 --> L6B["PagedAttention (16 tok/页) + CUDA Graph"]
    L6 --> L6C["Adaptive MTP 无损投机 + Continuous Batching"]
    L6 --> L6D["三级 cache_salt 前缀复用 + OpenAI SSE"]
```

---

## 二、7 份分阶段课件索引与输入输出依赖（训练 L0–L5 + 推理框架 ORLM）

| 序号 | 课件文件 | 覆盖课次 | 核心产出（喂给下一课的资产） | 必做排雷实验 |
|---|---|---|---|---|
| 01 | [01_L0_heartbeat_and_autograd.md](01_L0_heartbeat_and_autograd.md) | `#01 – #04` | 环境自检、纯函数 4 步训练循环、Mini-Autograd 引擎、LR/AdamW 调度器 | 超大学习率震荡 vs Warmup 稳起步 |
| 02 | [02_L1_tokenizer_and_minigpt.md](02_L1_tokenizer_and_minigpt.md) | `#05 – #08` | BPE 词表与编解码器、RoPE 因果注意力、1M~15M 极简纯函数 GPT | **三连崩**：NaN 爆炸 / 梯度消失 / 掩码泄漏 |
| 03 | [03_L2_eval_data_and_pretraining.md](03_L2_eval_data_and_pretraining.md) | `#09 – #12` | Eval-First 裁判套件、98%+ 利用率 Packing 语料、预训练底座 Checkpoint | 故障注入验证评测器 + 洗数据 vs 调超参赛马 |
| 04 | [04_L3_sft_lora_and_tools.md](04_L3_sft_lora_and_tools.md) | `#13 – #16` | `-100` Loss Masking 管线、SFT/LoRA 指令模型、100% 合法约束工具链 | **幻觉警示**：硬灌未知事实导致自信编造 |
| 05 | [05_L4_rl_alignment_and_counterfactual.md](05_L4_rl_alignment_and_counterfactual.md) | `#17 – #20` | DPO 偏好模型、GRPO/RLVR 自探索推理模型、双门禁筛选器与反事实基准 | **Reward Hacking**：撤 KL 刷分崩坏 + 戳破纯 SFT 捷径 |
| 06 | [06_L5_systems_quant_and_deployment.md](06_L5_systems_quant_and_deployment.md) | `#21 – #24` | 显存账本工具、`safetensors` + 混合精度量化包、KV-Cache 流式终端与毕业闭环 | 1 字节篡改拦截 + KV-Cache 逐 Token 误差校验 |
| 07 | [07_L6_orlm_inference_engine.md](07_L6_orlm_inference_engine.md) | 推理框架篇 | 训练产物交接至 **[`ORLM`](https://github.com/MoSunDay/orlm)（Zig + CUDA）**：PagedAttention / FP8 GEMV / CUDA Graph / Adaptive MTP / Continuous Batching 及 [`DynaReason v2`](https://github.com/MoSunDay/dynareason) 动态权重热重载 | `orlm verify` 逐 Token 对拍 + `orlm_patrol.py` 12 门禁压测 |

---

## 三、24 节深度精讲课件完整索引（`lessons/`）

每份精讲课件均包含独立 Mermaid 思维导图、小白直觉与手算推演、零黑盒纯函数（`0 class`）可解析 Python 代码骨架、常见踩坑排雷表与自测题，且严格控制 `<= 400` 行；各课配套答疑学习笔记独立存放在 [docs/qa/](qa/README.md) 子目录并已在每堂课顶部双向引用：

| 课次 | 阶段 | 精讲课件文档 | 课堂 Q&A 笔记 | 核心主题 |
|---|---|---|---|---|
| 01 | L0 | [01_env_and_three_myths.md](lessons/01_env_and_three_myths.md) | [01_qa.md](qa/01_qa.md) | 零门槛环境自检、破除三大迷思与 Loss/PyTorch 入门答疑 |
| 02 | L0 | [02_four_step_heartbeat.md](lessons/02_four_step_heartbeat.md) | [02_qa.md](qa/02_qa.md) | 纯张量手写训练四步心跳与矩阵/线性代数本质答疑 |
| 03 | L0 | [03_mini_autograd.md](lessons/03_mini_autograd.md) | [03_qa.md](qa/03_qa.md) | 手写 Mini-Autograd 与中心差分数值梯度校验 |
| 04 | L0 | [04_lr_schedule_and_adamw.md](lessons/04_lr_schedule_and_adamw.md) | [04_qa.md](qa/04_qa.md) | Warmup、Cosine 衰减、AdamW 与 Batch 对比 |
| 05 | L1 | [05_bpe_tokenizer.md](lessons/05_bpe_tokenizer.md) | [05_qa.md](qa/05_qa.md) | 字符级分词器与 Byte-Level BPE 分词器 |
| 06 | L1 | [06_causal_attention_and_rope.md](lessons/06_causal_attention_and_rope.md) | [06_qa.md](qa/06_qa.md) | 因果自注意力、多头注意力与 RoPE 位置编码 |
| 07 | L1 | [07_assemble_mini_gpt.md](lessons/07_assemble_mini_gpt.md) | [07_qa.md](qa/07_qa.md) | 拼装极简纯函数 GPT（RMSNorm / QK-Norm / SwiGLU） |
| 08 | L1 | [08_crash_debug_lab1.md](lessons/08_crash_debug_lab1.md) | [08_qa.md](qa/08_qa.md) | 排雷实验 1：NaN 爆炸、梯度消失与掩码泄漏修复 |
| 09 | L2 | [09_eval_first_harness.md](lessons/09_eval_first_harness.md) | [09_qa.md](qa/09_qa.md) | Eval-First 冻结离线评测与故障注入裁判套件 |
| 10 | L2 | [10_data_pipeline_and_packing.md](lessons/10_data_pipeline_and_packing.md) | [10_qa.md](qa/10_qa.md) | 清洗、近重复去重、Packing 打包与洗数据赛马 |
| 11 | L2 | [11_pretraining_loop.md](lessons/11_pretraining_loop.md) | [11_qa.md](qa/11_qa.md) | 首次完整预训练（AMP / 梯度累积 / 断点续训一致） |
| 12 | L2 | [12_scaling_laws_ablation.md](lessons/12_scaling_laws_ablation.md) | [12_qa.md](qa/12_qa.md) | 迷你 Scaling Laws 与受控单变量消融实操 |
| 13 | L3 | [13_sft_loss_masking.md](lessons/13_sft_loss_masking.md) | [13_qa.md](qa/13_qa.md) | 对话模板与 `-100` Loss Masking 对照实验 |
| 14 | L3 | [14_sft_and_hallucination_lab.md](lessons/14_sft_and_hallucination_lab.md) | [14_qa.md](qa/14_qa.md) | 全参 SFT 与「硬灌未知知识诱发幻觉」警示实验 |
| 15 | L3 | [15_lora_from_scratch.md](lessons/15_lora_from_scratch.md) | [15_qa.md](qa/15_qa.md) | 零黑盒手写 LoRA（B 零初值、无损 Merge 与秩消融） |
| 16 | L3 | [16_tool_use_constrained_decoding.md](lessons/16_tool_use_constrained_decoding.md) | [16_qa.md](qa/16_qa.md) | 控制 Token、安全 AST 沙箱与 FSM 语法掩码解码 |
| 17 | L4 | [17_dpo_from_scratch.md](lessons/17_dpo_from_scratch.md) | [17_qa.md](qa/17_qa.md) | 零黑盒手写偏好对齐 DPO（离线 Ref 与防同降锚点） |
| 18 | L4 | [18_grpo_rlvr_reasoning.md](lessons/18_grpo_rlvr_reasoning.md) | [18_qa.md](qa/18_qa.md) | 可验证奖励强化学习 GRPO / RLVR（去 Critic + k3 KL） |
| 19 | L4 | [19_reward_hacking_lab2.md](lessons/19_reward_hacking_lab2.md) | [19_qa.md](qa/19_qa.md) | 排雷实验 2：撤 KL 复现 Reward Hacking 与双门禁修复 |
| 20 | L4 | [20_counterfactual_anti_shortcut.md](lessons/20_counterfactual_anti_shortcut.md) | [20_qa.md](qa/20_qa.md) | 反事实翻转与无关微扰三元组实验（戳破统计捷径） |
| 21 | L5 | [21_gpu_memory_and_checkpointing.md](lessons/21_gpu_memory_and_checkpointing.md) | [21_qa.md](qa/21_qa.md) | 显存四件套精确算账与 Activation Checkpointing |
| 22 | L5 | [22_safetensors_and_quantization.md](lessons/22_safetensors_and_quantization.md) | [22_qa.md](qa/22_qa.md) | 安全导出 `safetensors` 与混合精度输出头量化 |
| 23 | L5 | [23_kv_cache_and_sampling_cli.md](lessons/23_kv_cache_and_sampling_cli.md) | [23_qa.md](qa/23_qa.md) | 手写 KV-Cache 增量解码、采样链与中文流式终端 |
| 24 | L5 | [24_capstone_and_reproduce.md](lessons/24_capstone_and_reproduce.md) | [24_qa.md](qa/24_qa.md) | 7 步毕业实战闭环、门禁成绩单与一键全离线复现 |

---

## 四、全课程统一的 5 条教学与工程铁律

1. **五层杠杆顺序（先重后轻）**：`评测标尺 > 数据质量与配比 > 目标函数设计 > 架构归纳偏置 > 超参数`。
2. **零黑盒纯函数式实现**：全部示例代码禁用深层 OOP 继承与隐藏内部状态（**0 `class`**，参数一律用显式 `dict[str, Tensor]`，每份源码文件 `<= 400` 行），让小白肉眼看清每个矩阵乘法的形状与每一路梯度的去向。
3. **张量形状显式注释规范**：全课程统一符号约定——`B`（Batch Size）、`T`（序列长度）、`V`（词表大小）、`D`（隐藏维度 `d_model`）、`H`（注意力头数）、`Dh`（单头维度 `D // H`）、`F`（FFN 中间维度 `d_ff`）。
4. **先证伪，再放大**：每一课先在小样本/小模型（CPU 秒级或单卡分钟级）跑通数值校验与故障注入，确认逻辑无误后再放大步数与规模。
5. **与高阶开源项目衔接（`01model → ORLM → DynaReason v2`）**：
   - 学完 **L3/L4** 理解“静态权重硬背易变规则必踩坑”后，可进阶阅读 **[`MoSunDay/dynareason`](https://github.com/MoSunDay/dynareason)**（DynaReason v2：冻结 `< 1B` 推理底座 + Hybrid Ontology-MoE 单次前向编译 `.dkw`/`.dkwp v2` 动态权重 + ORLM `nginx reload` 零中断热重载）；
   - 学完 **L4/L5** 理解 RLVR 与 KV-Cache 后，可进阶 **[`MoSunDay/orlm`](https://github.com/MoSunDay/orlm)**（`sm_70`/`sm_75` 原生 Zig+CUDA 生产推理引擎）与 `XianArena`（复杂多智能体博弈）。
