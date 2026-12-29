# LLM-Zero2Hero 课程总览与全局学习地图

> **面向对象**：仅掌握基础 Python 的零基础小白，通过 **6 大递进式训练阶段（24 节实战精讲课）+ 1 篇 ORLM 工业级推理框架篇 + 最新 `ORLM` / `DynaReason` 动态权重实战演进日志**，不依赖黑盒封装，从第 1 行张量运算一步步亲手训练、排雷、对齐、量化并部署出属于自己的小大模型，并直通生产级推理优化与零梯度动态权重前沿。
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
    L6 --> L6A["FP8/INT4-G128 WMMA + TP=2 + 4K ViT"]
    L6 --> L6B["PagedRadixCache + FP4 KV + Batch64"]
    L6 --> L6C["Tree-MTP/DFlash-2 + Batched MTP (20x+)"]
    L6 --> L6D["ORLM-Full 全局 Loop + 纯维 Stop-Probe"]

    ROOT --> L7["L7 延伸前沿: 动态权重\n(DynaReason v1 → v2)"]
    L7 --> L7A["冻结底座 (opt=0) + Hybrid Ontology-MoE"]
    L7 --> L7B[".dkw/.dkwp v2 单次前向编译 + nginx reload"]
    L7 --> L7C["零外部权重自研 350M-530M Core-v3 (DiLoCo+GRPO)"]
    L7 --> L7D["高分 PC AnyRes 坐标 99% + 450M+Loop"]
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
| 07 | [07_L6_orlm_inference_engine.md](07_L6_orlm_inference_engine.md) | 推理框架篇 | 训练产物交接至 **[`ORLM`](https://github.com/MoSunDay/orlm)（Zig + CUDA）**：W4A16/FP8 WMMA、TP=2、Tree-MTP/DFlash-2、Batch64、4K ViT、ORLM-Full + Stop-Probe 及 [`DynaReason v2`](https://github.com/MoSunDay/dynareason) 动态权重热重载（详见[第五节](#五最新实战演进日志orlm-与动态权重dynareason迭代全景)） | `orlm verify` 逐 Token 对拍 + `orlm_patrol.py` 12 门禁压测 |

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
   - 学完 **L3/L4** 理解“静态权重硬背易变规则必踩坑”后，可进阶阅读 **[`MoSunDay/dynareason`](https://github.com/MoSunDay/dynareason)**（DynaReason v1→v2：冻结推理底座 + Hybrid Ontology-MoE 零梯度编译 `.dkw`/`.dkwp v2` + ORLM `nginx reload` 零中断热重载 + 零外部权重自研 `< 1B` `Core-v3`）；
   - 学完 **L4/L5** 理解 RLVR 与 KV-Cache 后，可进阶 **[`MoSunDay/orlm`](https://github.com/MoSunDay/orlm)**（`sm_70`/`sm_75` 原生 Zig+CUDA 生产推理引擎、ORLM-Full 全局 Loop、纯维动力学 Stop-Probe 与 ORLM-20x 四支柱加速）与 `XianArena`（复杂多智能体博弈）。

---

## 五、最新实战演进日志：`ORLM` 与动态权重（`DynaReason`）迭代全景

> 本节同步记录 `01model` 毕业之后的真实工程延续——围绕 **「老卡推理榨干 + 外挂深度推理（[`ORLM`](https://github.com/MoSunDay/orlm)）」** 与 **「推理与知识物理彻底解耦（[`DynaReason`](https://github.com/MoSunDay/dynareason)）」** 两条主线累计推进 **9 个专项、214/218 实测闭环 TODO**。所有指标均来自实机（`3× Tesla V100-32GB` / `RTX 2080 Ti 22GB`）可复现 JSON 账本，零估算、零 cherry-pick。

### 5.1 `ORLM` 推理与外挂深度推理迭代账本（[`MoSunDay/orlm`](https://github.com/MoSunDay/orlm)）

| 演进波次（状态） | 核心工程与算法突破 | 实机关键指标（Volta `sm_70` V100-32GB） | 衔接 `01model` 课次 |
|---|---|---|---|
| **Wave 1 · 原生引擎基座** (`23/23` DONE) | 纯 Zig 0.14 + CUDA 实现 `Qwen4-35B-A3B-FP8`（HC / 128 分片 PLE 预热 / QSA Top-512 / 256-MoE / 2-GPU PP）与 `Qwen3.8-27B-FP8`；FP8 SMEM-LUT GEMV、Canonical MTP-5 + INT4 草稿头、Adaptive MTP、76 图 CUDA Graph、Continuous Batching、三级 `cache_salt` 与多模型 Host-RAM 快切 | `Qwen4` 4K/32K 达 **`237.35 / 228.47 tok/s`**；核发射 `797→6 (-99.1%)`；Adaptive MTP 中文 **`+43.3%`**；`c=4` 聚合 **`209.1 tok/s` (`p95 -35.4%`)**；8.3K 多轮命中 **`99.65%`**（Prefill `13.7×`） | `#21–#23`、`L6` |
| **Wave 2 · 无用思考抑制与 `ORLM-Full` 全局 Loop** (`34/34` DONE) | 历经 **Round 1 → Round 5**：从 `think_suppressor` + `[20..24)` 局部 Loop FT，演进至 `[32..64)` **8 层 Prompt-Bias 真全局 Loop**（Dual Parity `delta_cos=0.999575`）+ 100% 纯 On-Policy GRPO-v5 + 手术无偏 Clean-KV 裁判 | 500 题公开基准 `88.40%→88.60%`（思考 `-22.8%`, `Rep6 -64.8%`）；`eval_r2_100` **`84.0% (+4.0pp)`**（Hard-50 `+6.0pp`, `0` 退化）；R5 **`Hard-Frontier-90` `37.8%→54.4% (+16.7pp)`**（Math-30 `+30pp`、净省 `16.5%–39.8%` tok、误触发压至 `1.5%`） | `#09`、`#18–#19` |
| **Wave 3 · 双卡 TP=2 + Volta TC + MTP-8** (`17/17` DONE) | 打破 PP=2 串行空闲，实现 **TP=2 + MoE-TP** 与 CUDA-Graph 安全双卡 AllReduce（3 传输自适配）；自研 `wmma m8n32k16` GEMV、2-Bucket MoE v2 (`841 GB/s`)、Split-K=32 HC v2、`float4` GDN、融合 `lm_head` (`1,055 GB/s`)、在线 EMA MTP-8 与零气泡异步流水线 | AllReduce 24 KB `5000/5000` 零误码（`10.90 µs` Graph p50）、10K 步长稳 `0` 错；GPU-2 单卡 `Qwen3.8` Quicksort-256 **`76.53→94.17 tok/s (+23.0%)`**；Global Loop TP=2 与 PP 逐字节一致 | `#21–#23` |
| **Wave 4 · 原生 4K/1080p ViT + OpenRusty 网关** (`20/20` DONE) | 加载全 333 个 `model.visual.*` 权重，自研 Volta **O(N) Online-Softmax WMMA FlashAttention**（避免 4K `32,640` patches 34.1 GB OOM）+ `smart_resize` + 3D M-RoPE + `mm_hash` 防污染多模态 `cache_salt`；OpenRusty 网关突破 `128 MiB` 零拷贝 Salt 亲和并交付 4 大 WASM 插件 | PyTorch 对齐 **512×384 `cos=0.999991` / 1080p `0.999946` / 4K `0.999855`**；4K Turn-2 视觉 KV **100% 命中（0 ms ViT）**、同分辨率异图零串扰；通过“鹈鹕骑车”4K 视觉自调试端到端闭环 | `#06`、`#23` |
| **Wave 5 · Meta Muse Glimmer 1.5 (30B INT4) + DFlash-2** (`18/18` DONE) | Bit-Exact 保留官方 `fractional_q4`（`gs=256`, `max_abs=0.0`），手写 Volta `mma.sync.m8n8k4` 算子（`667.7–718.7 GB/s`）、52 层 SWA/Global 主干（`cos≈1.0`）与 **DFlash-2 16-token 并行扩散草稿（MTP-15）** + 128K KV + ATEM 工具协议 | **单卡 V100** 仅占 `16.4–18.9 GiB`，实测均速 **`128–156 tok/s`**、峰值 **`304.35 tok/s (8.02×)`**；`eval_r2_100` 单卡 **`84/100 @ 127.83 tok/s`**（反超单卡 Qwen3.8，半卡追平双卡 Qwen4） | `#16`、`#22`、`L6` |
| **Wave 6 · 纯维动力学 Stop-Probe 外挂神经网络** (`11/11` DONE) | 淘汰关键词正则，打造 **`433K` 参数 / `1.03 MiB` / `0.63 MB` VRAM** 纯维动力学外挂网络（速度/曲率/路径直度/谱维 `D_var`/16 槽 Gram 有效维 `D_eff` + `4.6 KB` 全局 Context → GRU 双头 `p_stop`/`p_stall`，单步 `~12 µs` 融进 CUDA Graph）+ 5 域 HF 数据集（792 训/150 评/180 真图，0 泄漏） | `val Stop-AUROC = 0.8869`（全 6 域 `>=0.86`），Parity `4.37e-5`；5 域 150 题 **`78.00% (+0.67pp)`** 思考 `-16.34%`（压减为旧规则 `3.2×`）；`eval_r2_100` **`80.0% (+2pp)`**、思考 **`-53.05%`**、延迟 **`-38.19%`**、`unclosed=0` | `#09`、`#18–#20` |
| **Wave 7 · `ORLM-20x` 四支柱复合跃升 & 128K Agentic** (`21/23` 进行中) | **四支柱全栈融合**：① **Pillar A** `INT4-G128` W4A16 WMMA（`805.6 GB/s` = 99.9% HBM2 极限，**`Qwen4-35B` 单卡 V100 装入**）；② **Pillar B** `EAGLE-3/DFlash-2` 树状投机 `M=32`（单卡 Q38 `138 tok/s` / Q4 `279 tok/s`）；③ **Pillar C** `MAX_BATCH=64` + Batched MTP-2/3（`Qwen4 TP=2 c=64 737 tok/s`）+ `PagedRadixCache`（`8.5×–28.7×`）+ Muse Salt（`6.70×`）+ `FP4 KV`（`1.90×`）；④ **Pillar D** 全家族 Stop-Probe v2 + 0-FLOPs 难度路由 + Split-Graph Layer-Skip；**128K 专项**：Muse 80-SM Split-KV（120K `73.18×`）+ 32 层 `[20..52)` 8-Global 双跨度 `ORLM-Full v2` | 3×V100 同模型 Q38-INT4 `c=48` **`20.05×`**（`682 tok/s`）、Q4-INT4 `c=64` 稳态 **`1,264 raw / 2,652 useful tok/s`（`35.7×–93.7×`）**；8 轮 OpenCoder 暖轮 **`15.6×–24.0×`**；**340 题跨模态门禁 `65.88%→72.06% (+6.18pp, uncl 44→0)`**；Muse 4K–128K Agentic OS+Coding 纯 `ORLM-Full v2` **`76.25%→98.75% (+22.50pp)`**；*进行中：128K 长度无关无上限 Stop-Probe v2 与双模型全栈消融* | `#18–#24`、`L6` |

---

### 5.2 动态权重体系迭代账本：`DynaReason v1 → v2 → Core-v3`（[`MoSunDay/dynareason`](https://github.com/MoSunDay/dynareason)）

> **第一性原理公式**：`π(y | x, Ontology_v) = f_{θ_core}(x; W_onto = H_φ(Ontology_v))`，部署与知识更新期永久保持 **`optimizer_steps == 0`**（底座权重 `core_sha256` 逐字节锁定）。

| 演进阶段（状态） | 底座与动态权重架构突破 | 实机关键指标（SHA-256 证据账本锚定） | 衔接 `01model` 课次 |
|---|---|---|---|
| **v1 · 原理验证与游戏对战落地** (`29/29` DONE) | 提出 **三层权重解耦**：Tier-0 `5.157M` 冻结循环底座（`T=2..8` 推理缩放）+ Tier-1 `V3-Hybrid`（`min-AND` 稀疏动态 FFN + `HyperLoRA` + `SkillOp` 算子）+ Tier-2 Delta-Rule 战局快权重；程序化反事实世界元训练 + Meta-RL 自博弈；沉淀 **8 大失效模式（FM-1..FM-8）**与双路径新模型 Playbook | 未见反事实翻转 **`94.4%–99.3%`**、无关漂移 **`0.000%`**；大版本 `v2.2→v3.0`（32 宠/86 宠技）**`52.99 ms` 零训练热扩展达 `97.92%`**（静态基线 `12.50%`）；零改动迁移 `Snake-Arena` 与非游戏 `NetOps Defense`（**`20/20 = 100%`**、Rust `candle` `P99 = 7.99 ms`）；`int8_mixed_head` 误差降 `16.6×` 至 `0.0148` | `#14–#15`、`#20`、`#22` |
| **v2 Phase I · Hybrid Ontology-MoE + ORLM `nginx reload`** (`16/16` DONE) | 落地残差式 **Hybrid Ontology-MoE**（Dynamic Key Router 动态增删专家不改底座 + 规则 `E_rule` / 稀疏 `min-AND` 事实 `E_fact` + Null/Abstain 零漂移门控）与 `.dkw`/`.dkwp v2`（`59.63×` 压缩、增量重编 `13.71 ms`）；在 ORLM 实现 `/v1/dynareason/{validate,reload,rollback}` 零中断热重载与 `O(1)` 16 代环形回滚；冻结 `Qwen3.5-4B` 仅训 `0.374%` 超编译器 `H_φ` | 未见反事实翻转 **`98.75% (79/80)`**、4 套通用基准漂移 **`0.000%`**；接入真实 OpenCoder Ontology（170 实体 / 948 关系）模块翻转 **`96.67%`**、软删与回滚 **`100%`**；16 并发 × 200 次 `nginx reload` 压测：**0 5xx / 0 SSE 断流**、切换回滚 **`P99 = 0.001 ms`**、CoW 复用 **`93.73%–98.44%`** | `#14`、`#20`、`L6` |
| **v2 Phase II · 自研 `<1B` `Core-v2`（873M）** (`8/8` DONE) | 抛弃大底座百科冗余，从头设计 `873.44M` 聚焦中英/逻辑/终端/多模态底座（40,960 词表，0% 泄题去百科语料）+ `0.440%` 原生 Ontology-MoE，完成 12 场景终端 Agentic + 多模态 + 实时热更 E2E 闭环 | 单卡 RTX 2080 Ti **`396.68 tok/s` / `3,981 MiB`（`<= 4 GB`）**；终端格式 **`96.88%`**、视觉 **`94.64%`**、未见翻转 **`98.44%`**、4 套漂移 **`0.000%`**、ORLM CUDA 误差 **`0.0`** | `#05`、`#10–#12`、`#16` |
| **v2 Phase A–D · 零外部权重自研 `Core-v3-Fast`（350M）** (`12/12` DONE) | 升级 **无卡片序列级多 Token 纯权重 `H_φ`**（挂 `.dkw/.dkwp` 直接生成规则/参数/`<kb_cite>`）；100% 随机初始化（**0 外部权重**）+ 32K 紧凑词表（缩减 `7.6×`）+ **3×V100 零 NCCL 通讯 DiLoCo（`H=500`, `2.965×` 加速）** + 3 路隔离沙盒长程 Bash & 会话中途热更 GRPO | 单卡 2080 Ti **`561–629 tok/s` / `0.92–0.98 GB`（32K KV）**；未见 3–15 轮 Bash **`96.0%`**（`0` 宿主机越界、JSON `99.3%`）；会话中途热更与回滚 **`24/24 (100%)`**、无卡片精确解码 **`57/57 (100%)`**、CF 翻转 **`98.75%–100%`**、漂移 **`0.000%`** | `#11`、`#16`、`#18–#20` |
| **v2 Phase E · 全模态极速版 `Core-v3-Fast-MM`（~430M）** (`3/3` DONE) | 在纯自研 `350M` 文本底座插装高分 PC 屏幕 AnyRes ViT + **`GUI-Actor v2.1` 4-Expert 聚焦微瞄指针头** + 3 路几何 Point-in-BBox/IoU GRPO，实现 16px 级密集 UI 图标精准坐标定位与多模态热重载上线 | 500 题 PC 屏幕坐标 **`99.0%`**（16px 小图标 **`100%`**、`106.3 ms`）；高分 OCR **`98.0%`**；3–15 轮 Bash **`25/25 (100%)`**；Ontology 热更 **`24/24 (100%)`**；ORLM **`544.69 tok/s` / `2.527 GB`**（200 次多模态 `nginx reload` `0` 5xx） | `#06`、`#18`、`#23` |
| **v2 Phase F · 主力版 `Core-v3-Main`（450M+Loop → ~530M MM）** (`2/4` 进行中) | 接入线上难例回流引擎（`144/144` 零泄漏实沙盒/几何重验）与 `20B–25B` 三分片语料，从零训成 **24 层（18 GDN + 6 Full-Attn）+ 隐空间递归 Loop（`layers 8..16, K=1..3`）+ 4 层原生 Ontology-MoE** 主力文本底座（`448.37M`, `0` 外部权重） | 未见 3–15 轮 Bash 跃升至 **`25/25 (100.0%, +4.0%)`**、12 题多缺陷深流水线 Bash **`12/12 (100%)`**、中英逻辑 **`+9.38%`**、Ontology 热更与无卡片解码全 **`100%`**、ORLM **`422 tok/s` / `1.061 GB`**；*进行中：`~530M` 全模态主力版灰度切流与 128K 长上下文扩展* | `#10–#12`、`#18–#20` |

---

### 5.3 从 `01model` 到前沿实践的 5 条核心实证启发

1. **Roofline 算账决定真实加速上限（衔接 `#21–#23`、`L6`）**：在 2017 年的老 V100 上，单靠写“更快的代码”走不远；只有沿着 **W4A16 压显存带宽（99.9% HBM2 极限）× 树状投机/Batched MTP 拉高算术强度 × Radix Prefix/FP4 KV 省重算 × Stop-Probe/Layer-Skip 砍无效 Token** 四支柱乘法叠加，才能把真实端到端吞吐推上 **`20×–93×`**。
2. **用极小外挂神经网络治大模型的“思考病”（衔接 `#18–#19`）**：相比容易误杀或失效的关键词正则，一个仅 **`433K` 参数**的纯维动力学 Stop-Probe + Prompt-Bias 全局 Loop 就能在隐藏状态流形上精准识别“已收敛 / 死循环 / 偏航”，实现 **思考 Token 大幅下降且准确率反升**（340 题 `+6.18 pp`、`unclosed 44→0`；Muse 128K Agentic `+22.50 pp`）。
3. **易变知识不要硬焊进静态权重（衔接 `#14`、`#20`）**：当规则、拓扑或业务状态高频变化时，冻结推理底座（`optimizer_steps == 0`）+ 单次前向零梯度编译 `.dkw/.dkwp v2` + ORLM `nginx reload` 热重载（`P99 = 0.001 ms`、`O(1)` 回滚），从架构根源终结“微调遗忘”与“静态捷径幻觉”。
4. **外挂知识后，`< 500M` 纯自研极小底座也能真干活（衔接 `#11`、`#16`、`#18`）**：剥离百科背诵包袱后，用 **零 NCCL DiLoCo + 隔离沙盒/几何 GRPO** 从零随机初始化训出的 `350M–450M` 底座，在单张消费级旧卡（`1–2.5 GB` 显存、`422–629 tok/s`）上即可同时达成 **100% 多轮 Bash 排障、99% 高分 PC 屏幕坐标定位与 100% 运行时热更遵从**。
5. **工程铁律跨三仓一以贯之**：从 `01model` 到 `ORLM` 再到 `DynaReason`，始终坚守 **Eval-First 零泄漏、PyTorch↔CUDA 逐层 Dual Parity、纯函数 `0 class`、文件控行与一票否决硬门禁**——这正是小白手搓实验能够平滑演进为生产级系统的底层护城河。
