# 第 12 课 · 小规模 Scaling Laws 与受控消融实操（画自己的缩放曲线）

> **所属阶段**：L2 · 评测先行与数据工程（本阶段收官课）
> **课堂学习笔记（Q&A）**：[12_qa.md](../qa/12_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 用具体数字彻底分清 **种子、数据、步数、超参** 四者关系；② 算明白 **Chinchilla 训练最优（`D ≈ 20N`）** 与 **小模型推理最优超训（`D = 100N~2000N`）** 的算力账；③ 看懂 V100 实跑的缩放矩阵与单变量零件消融表，从此告别拍脑袋改模型。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Scaling Laws（缩放定律）** | 模型参数量 `N`、喂进来的词元数 `D` 与验证 Loss 之间遵循平滑规律，可在小模型上提前算清放大收益 |
| **Token Budget（词元算力预算）** | 全程一共让模型读过多少 Token（`步数 × 有效 Batch × 序列长度`），公平 PK 必须对齐预算 |
| **Controlled Ablation（单变量消融）** | 锁死种子、数据、步数与验证集，每次**只拆或只改 1 个零件**，科学验证该改动是真有效还是运气 |
| **WSD 调度** | Warmup-Stable-Decay：热身后学习率一直横着稳跑，想在哪步停训就拉一段短尾巴快速退火，省去重跑 Cosine |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C12["第12课: Scaling Laws 与受控消融"]

    C12 --> ROLE["先分清四大实验角色"]
    ROLE --> RL1["数据=教材 / 步数=刷题数 / 超参=战术 / 种子=运气"]
    ROLE --> RL2["恒等式: 总词元 D = 步数 * 有效Batch * 长度T"]

    C12 --> LAW["两条必须区分的黄金法则"]
    LAW --> L1["训练算力最优 (Chinchilla): 固定电费时 D ≈ 20 * N"]
    LAW --> L2["推理成本最优 (Llama3/Qwen小模型): 故意超训至 100N-2000N"]

    C12 --> V100["V100 双实战检验"]
    V100 --> V1["缩放网格: 88K/293K/891K × 35/90步 PPL从10.21->3.32"]
    V100 --> V2["单变量拆零件: 完整现代版 3.37 吊打无RoPE 4.50"]

    C12 --> SCI["科学家消融防伪纪律"]
    SCI --> S1["Cosine 周期必须等于各自真实总步数, 严禁中途截停对比"]
    SCI --> S2["差距 < 1% 必跑 >= 3 个独立种子防掷骰子噪声"]
```

---

## 二、先彻底分清：种子、数据、步数与超参之间是什么关系？

用 **“培养高考学霸”** 一眼分清（记牢：**参数 Params** 是模型自己学出的几百万个 `W`，**超参 Hyperparams** 是人类开训前手动拧死的旋钮）：

| 概念 | 类比角色 | 联动关系与避坑点 |
|---|---|---|
| **数据（Data）** | **教材与真题库** | 决定天花板上限；先洗净数据收益比调超参大 10 倍 |
| **步数（Steps）** | **刷题更新次数** | `总吃进词元 D = Steps × 有效Batch × 序列长度 T`；数据少步数太大会死背过拟合 |
| **超参（Hyperparams）** | **学习战术与脑容量** | `LR / Batch / 层数 L / 宽度 D`；Cosine 衰减曲线必须跟 `Steps` 绑死联动 |
| **种子（Seed）** | **掷骰子起始编号** | 控制初始权重与洗牌顺序；单变量消融锁死同 Seed，微弱涨点换 3 个 Seed 复验 |

---

## 三、算一笔明白账：Chinchilla 训练最优 vs 推理最优超训

接上第 11 课算出的总计算量 **$C \approx 6 \times N \times D$**。假设你手里只有 **100 元电费（固定总 FLOPs $C$）**：
* **极端 A（头大吃不饱）**：造 50M 大脑只够喂 10M Token $\rightarrow$ 严重欠训练；
* **极端 B（脑小硬塞饭）**：造 0.1M 核桃脑喂 500M Token $\rightarrow$ 后 400M 早就撞上容量墙白烧电费！

两条截然不同的黄金花钱法：
1. **法则 ① · 训练电费最省（Chinchilla 定律：$D \approx 20 N$）**：
   只看一次性训练性价比，每 1 个参数大约配 **20 个 Token**（如 `5M` 配 `100M` Token，`7B` 配 `140B` Token）。
2. **法则 ② · 长期推理最省（现代小模型“故意超训”：$D = 100N \sim 2000N$！）**：
   为什么 Llama-3 8B 喂了 **15T Token**（`D/N ≈ 1875`）、Qwen3 0.6B 喂了 **36T Token**？
   **算账立懂**：如果模型训好后要部署到手机或 **`ORLM`** 集群每天被调用 10 亿次，**长期推理花的钱是训练电费的 100 倍！** 大厂宁可多烧一次性训练电费，也要把小身材模型压榨到极致，换上线后省显存、吐字飞快！

---

## 四、直击 V100 实跑两张战绩表（实测报告 `out/l2_12_scaling_report.json`）

### 1. 参数量 `N` × 数据步数 `D` 缩放矩阵（验证集 PPL，越低越强）
| 模型规模 | 参数量 `N` | 少数据（35 步 / 17.9K tok）PPL | 多数据（90 步 / 46.1K tok）PPL |
|---|---:|---:|---:|
| **`S1_tiny`** | `88K` | `10.21` | `3.52` |
| **`S2_mid`** | `293K` | `4.73` | `3.55` |
| **`S3_large`** | `891K` | `3.83` | **`3.32` 🏆** |

### 2. 单变量“拆零件”消融实锤（同一 293K 模型、同数据、同种子、同 70 步，每次只拔 1 个零件！）
| 实验组 | 改动项 | 验证集 Loss | 验证集 PPL | 科学结论 |
|---|---|---:|---:|---|
| **完整现代基线** | 一个不拆（RoPE + SwiGLU + QK-Norm） | **`1.2160`** | **`3.3738` 🏆** | 全场最优！ |
| 消融 A | 仅拔掉 `QK-Norm` | `1.2332` | `3.4323` | 稳定性与收敛略降 |
| 消融 B | 仅把 `SwiGLU` 换回老式 `GELU` | `1.2633` | `3.5371` | 门控表达力真有效 |
| 消融 C | 仅拔掉 `RoPE` 旋转位置编码 | `1.5036` | **`4.4976` 💥** | 失去位置感知瞬间掉队！ |

---

## 五、等算力计划与消融审计纯函数代码（`zero2hero/l2_scaling_ablation.py` 核心骨架，0 `class`）

```python
def count_non_embedding_params(params):
    """统计参与稠密矩阵乘的有效参数量 N（扣除 tok_emb 查表层）。"""
    return sum(int(v.numel()) for k, v in params.items() if k != "tok_emb")


def plan_isoflops_experiments(model_specs, flops_budgets, tokens_per_step):
    """锁定总算力预算 C，自动反算各档模型的精确训练步数与 D/N 比例。"""
    plan = []
    for c_budget in flops_budgets:
        for spec in model_specs:
            n_eff = int(spec["n_non_emb"])
            target_tokens = int(round(float(c_budget) / (6.0 * float(n_eff))))
            steps = max(20, int(round(float(target_tokens) / float(tokens_per_step))))
            actual_tokens = steps * int(tokens_per_step)
            plan.append({
                "flops_budget": float(c_budget),
                "model_name": spec["name"],
                "steps": steps,
                "actual_tokens": actual_tokens,
                "tokens_per_param": round(float(actual_tokens) / float(n_eff), 2),
                "warmup_steps": max(5, int(0.05 * steps)),
            })
    return plan


def check_ablation_hygiene(run_a, run_b):
    """单变量受控消融审计：强制锁死数据集指纹、词表指纹、评测器与随机种子。"""
    diffs = [
        "mismatch:%s" % k
        for k in ("val_dataset_sha256", "tokenizer_sha256", "eval_harness_version", "seed")
        if run_a.get(k) != run_b.get(k)
    ]
    return {
        "valid_controlled_comparison": len(diffs) == 0,
        "violations": diffs,
        "bpb_delta": round(float(run_b["val_bpb"]) - float(run_a["val_bpb"]), 6),
    }
```

---

## 六、科研级伪消融避坑表 & 本课自测题

| 常见伪消融错误 | 为什么结论不可信 | 正确受控写法 |
|---|---|---|
| 拿 10,000 步 Cosine 中途第 2,000 步的 Loss 去比独立 2,000 步模型 | 第 2,000 步学习率还停在山顶没退火，Loss 虚高一大截 | 独立跑完各自的 Cosine `total_steps`，或用 WSD 调度 |
| 改架构时顺手把学习率也调大了 | 分不清涨点来自架构还是学习率 | 每次只动 1 个变量 |
| 跑 1 个 Seed 涨了 `0.3%` 就欢呼大胜 | 换个随机种子波动都有 `±0.5%` | 细微增益必跑 `>= 3` 个 Seed 看全胜率 |

1. **算账题**：`mini` 模型（`N ≈ 4.82M`）吃进 `100M` Token，大约需要多少 FLOPs？在 `10 TFLOPs` 有效吞吐显卡上要跑几分钟？
   - *参考要点*：$6 \times 4.82\times 10^6 \times 10^8 \approx 2.89 \times 10^{15}$ FLOPs $\rightarrow$ 约 **`289 秒`（不到 5 分钟）**！
2. **决策题**：为什么端侧 1B 小模型往往故意喂 `2T` Token（`D/N = 2000`），远超 Chinchilla 的 `20`？
   - *参考要点*：端侧受限于内存与推理延迟，宁可多花一次性训练电费把小模型榨干，换长期极低的推理成本。
