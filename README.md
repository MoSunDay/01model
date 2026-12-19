# LLM-Zero2Hero (`01model`)

> **从第 1 行张量乘法到亲手训练、对齐、量化并部署自己的微型大模型（L0 → L5，全 24 课零黑盒纯函数实战）**

本项目是一套专为初学者打造的**零黑盒（Zero-Blackbox）**大模型训练端到端实战课程与可运行代码库：
- **全库纯函数式实现（`0 class`）**：禁用深层 OOP 封装与隐藏状态，全部模型权重、优化器状态与 KV-Cache 均以显式字典/元组传递，单文件严格 `<= 400` 行，肉眼看懂每一路梯度与张量形状；
- **32 份深度图文课件**：涵盖全景导图、6 份训练阶段总览、24 份逐课精讲与 **1 份 `ORLM`（Zig + CUDA）工业级推理框架联合实战篇**（每课含 Mermaid 思维导图、手算例、纯函数源码骨架、排雷表与自测题），见 [docs/README.md](docs/README.md)；
- **24 个可离线复现的实证模块与单元测试**：覆盖 Mini-Autograd、Byte-BPE、RoPE + QK-Norm + SwiGLU Mini-GPT、三连崩排雷、Eval-First 裁判、Packing 赛马、断点续训、Scaling Laws、SFT `-100` Masking、幻觉警示、手写 LoRA、AST 安全沙箱 + FSM 约束解码、DPO、GRPO/RLVR、Reward Hacking 双门禁、反事实防捷径、显存四件套与 Activation Checkpointing、`safetensors` 混合精度头量化与手写 KV-Cache。

---

## 一、仓库目录结构

```text
.
├── README.md                          # 本项目总入口
├── pyproject.toml / requirements.txt  # 依赖与 pytest 配置
├── docs/                              # 完整教学课件（含 Mermaid 思维导图 + ORLM 推理框架篇 + 独立 Q&A 笔记）
│   ├── README.md                      # 全课程学习地图与 24 课索引
│   ├── 01_L0_*.md ... 06_L5_*.md      # 6 份训练阶段总览课件
│   ├── 07_L6_orlm_inference_engine.md # L6 工业级推理框架篇：对接 ORLM (Zig + CUDA)
│   ├── lessons/01_*.md ... 24_*.md    # 24 份逐课深度精讲文档（顶部均引用对应 Q&A）
│   └── qa/                            # 独立 Q&A 笔记与黑话去魅词典
│       ├── 00_jargon_glossary.md      # L1 -> L6 ORLM 全课程黑话大白话词典（新手必看）
│       └── 01_qa.md ... 24_qa.md      # 每堂课独立的课堂答疑笔记（见 docs/qa/README.md）
├── zero2hero/                         # 24 个零黑盒纯函数可运行模块（0 class）
│   ├── l0_env_check.py ... l0_lr_adamw.py
│   ├── l1_tokenizer.py ... l1_crash_lab1.py
│   ├── l2_eval_first.py ... l2_scaling_ablation.py
│   ├── l3_sft_masking.py ... l3_tool_constrained.py
│   ├── l4_dpo.py ... l4_counterfactual.py
│   └── l5_memory_and_ckpt.py ... l5_capstone_gate.py
├── tests/                             # 6 套纯函数 pytest 验收套件（24/24 全覆盖）
│   └── test_l0.py ... test_l5.py
├── scripts/
│   └── run_zero2hero_capstone.sh      # 一键全离线复现 L0 -> L5 全链路与 11 门禁终审
└── out/                               # 真实 GPU 实测产出的 24 份 JSON 成绩单证据
```

---

## 二、快速开始（一键离线复现）

```bash
pip install -r requirements.txt

# 1. 运行全套 24 项单元测试（支持 CUDA GPU 或 CPU）
PYTHONPATH=. pytest -v tests/

# 2. 一键顺序跑通 L0 -> L5 全部 24 课实证并生成 11 门禁毕业成绩单
bash scripts/run_zero2hero_capstone.sh

# 3. 单独体验任意一课（例如第 18 课 GRPO/RLVR 或第 23 课 KV-Cache 增量解码）
PYTHONPATH=. python3 -m zero2hero.l4_grpo_rlvr --seed 42
PYTHONPATH=. python3 -m zero2hero.l5_kv_runtime --seed 42
```

---

## 三、六大递进阶段速览

| 阶段 | 覆盖课次 | 阶段总览课件 | 对应代码与测试 | 核心验收目标 |
|---|---|---|---|---|
| **L0** | `#01 – #04` | [01_L0_heartbeat_and_autograd.md](docs/01_L0_heartbeat_and_autograd.md) | `l0_*.py` / [test_l0.py](tests/test_l0.py) | 手推梯度 `< 1e-6`、Mini-Autograd 数值校验 `< 1e-5`、AdamW 数值对齐 |
| **L1** | `#05 – #08` | [02_L1_tokenizer_and_minigpt.md](docs/02_L1_tokenizer_and_minigpt.md) | `l1_*.py` / [test_l1.py](tests/test_l1.py) | Byte-BPE 100% 无损、RoPE+因果不变性、Mini-GPT 过拟合、三连崩修复 |
| **L2** | `#09 – #12` | [03_L2_eval_data_and_pretraining.md](docs/03_L2_eval_data_and_pretraining.md) | `l2_*.py` / [test_l2.py](tests/test_l2.py) | 0% 泄漏扫描、100% Packing 利用率、断点续训 `< 1e-5`、Scaling 曲线 |
| **L3** | `#13 – #16` | [04_L3_sft_lora_and_tools.md](docs/04_L3_sft_lora_and_tools.md) | `l3_*.py` / [test_l3.py](tests/test_l3.py) | `-100` Masking 提效、幻觉 vs 拒答对照、LoRA 无损合并、FSM 100% 合法 |
| **L4** | `#17 – #20` | [05_L4_rl_alignment_and_counterfactual.md](docs/05_L4_rl_alignment_and_counterfactual.md) | `l4_*.py` / [test_l4.py](tests/test_l4.py) | DPO `+15%+`、GRPO 未见 `Pass@1 +10%+`、Reward Hacking 双门禁、CF 翻转 `+20%+` |
| **L5** | `#21 – #24` | [06_L5_systems_quant_and_deployment.md](docs/06_L5_systems_quant_and_deployment.md) | `l5_*.py` / [test_l5.py](tests/test_l5.py) | Checkpointing 实测省显存、1 字节篡改拒载、KV-Cache `< 1e-4`、11 门禁全绿 |
| **L6 (ORLM)** | 生产推理 | [07_L6_orlm_inference_engine.md](docs/07_L6_orlm_inference_engine.md) | [`MoSunDay/orlm`](https://github.com/MoSunDay/orlm) (`Zig + CUDA`) | PagedAttention / FP8 GEMV / CUDA Graph (-99.1%) / Adaptive MTP / Continuous Batching / 三级 `cache_salt` |

---

## 四、实测毕业成绩单（NVIDIA V100 一键复现结果：`PASS 11/11`）

运行 `bash scripts/run_zero2hero_capstone.sh` 产生的真实端到端门禁证据（完整明细见 [out/l5_24_capstone_scorecard.json](out/l5_24_capstone_scorecard.json)）：

| 门禁指标 | 实测值 | 门槛 | 结论 |
|---|---:|---:|---|
| Byte-BPE 无损往返率 | `100.0%` | `>= 100%` | PASS |
| Eval-First 8-gram 泄漏率 | `0.0%` | `<= 0%` | PASS |
| 断点续训最大 Loss 偏差 | `0.0` | `< 1e-5` | PASS |
| FSM 约束工具语法合法率 | `100.0%` | `>= 100%` | PASS |
| GRPO / RLVR 未见 `Pass@1` 超 SFT | `+25.0%` | `>= +10%` | PASS |
| 反事实翻转遵从率超纯 SFT | `+96.09%` | `>= +20%` | PASS |
| 无关微扰翻转率 | `0.0%` | `< 1%` | PASS |
| `safetensors` 1 字节篡改拦截 | `True` | `== True` | PASS |
| 混合精度头量化 `max_logit_err` | `0.0342` | `< 0.05` | PASS |
| KV-Cache 32 步贪心对拍误差 | `6.26e-7` | `< 1e-4` | PASS |
| KV-Cache 解码加速比 | `2.132×` | `>= 2.0×` | PASS |

完整 24 课逐节导航与 Mermaid 全景图请直达：[docs/README.md](docs/README.md)。

---

## 五、毕业进阶生态（`01model → ORLM → DynaReason v2`）

完成本仓库 24 课训练与 11 门禁毕业实战后，可按以下两座同源开源仓库无缝进阶到生产推理与动态知识体系（三仓统一遵循纯函数 / 0 `class` / 文件控行与硬门禁实测工程规范）：
- **[`MoSunDay/orlm`](https://github.com/MoSunDay/orlm)**（L6 生产推理框架）：纯 Zig 0.14 + CUDA（`sm_70`/`sm_75`）推理引擎，承接第 22–23 课的 `safetensors` 与 KV-Cache，提供 FP8 融合算子、PagedAttention、CUDA Graph、Adaptive MTP、三级 `cache_salt` 与多模态 ViT；
- **[`MoSunDay/dynareason`](https://github.com/MoSunDay/dynareason)**（DynaReason v2 动态外挂权重体系）：承接第 14 课幻觉实验与第 20 课反事实对齐，采用「冻结 `< 1B` 推理底座 + Hybrid Ontology-MoE 动态专家（`.dkw`/`.dkwp v2`，`optimizer_steps == 0`）+ ORLM `nginx reload` 零中断热重载与 `O(1)` 回滚」，详见 [毕业第 24 课第五节](docs/lessons/24_capstone_and_reproduce.md)。
