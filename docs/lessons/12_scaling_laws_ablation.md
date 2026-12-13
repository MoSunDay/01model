# 第 12 课 · 小规模 Scaling Laws 与受控消融实操（画自己的缩放曲线）

> **所属阶段**：L2 · 评测先行与数据工程（本阶段收官课）
> **课堂学习笔记（Q&A）**：[12_qa.md](../qa/12_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 会用精确的 $C \approx 6 N D$ 公式给任意大模型算训练计算账；② 彻底懂 **Chinchilla 训练最优（$D \approx 20N$）** 与 **小模型推理最优过训练（$D \gg 20N$）** 的区别；③ 掌握「等算力 IsoFLOPs 消融」与「单变量科学实验纪律」，从此告别拍脑袋改模型。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Scaling Laws（缩放定律）** | 模型参数量 `N`、训练词元数 `D` 与验证 Loss 之间遵循平滑幂律下降，可在小模型上提前预测放大收益 |
| **Token Budget（词元算力预算）** | 训练全程一共让模型“读过”多少个 Token（`步数 × 有效 Batch × 序列长度`），受控对比必须对齐预算 |
| **Controlled Ablation（单变量消融）** | 固定种子、数据、步数与超参，每次**只改 1 个零件**（如开/关 RoPE），科学证明该改动是真有效还是碰巧 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C12["第12课: Scaling Laws 与受控消融"]

    C12 --> FLOP["算力账本: C ≈ 6 * N * D"]
    FLOP --> F1["前向矩阵乘: 每参数每Token约 2 FLOPs (乘+加)"]
    FLOP --> F2["反向梯度: 对激活2N + 对权重2N = 4N FLOPs"]
    FLOP --> F3["合计 6ND (N仅算非Embedding稠密层参数)"]

    C12 --> LAW["两条必须区分的黄金法则"]
    LAW --> L1["训练算力最优 (Chinchilla): 固定C时 D ≈ 20 * N"]
    LAW --> L2["推理成本最优 (Llama3/Qwen小模型): 故意超训至 100N-1000N"]
    LAW --> L3["幂律公式: L(N,D) = E + A/N^alpha + B/D^beta"]

    C12 --> ISO["等算力 IsoFLOPs 受控实验"]
    ISO --> IS1["锁死总FLOPs C, 扫描 0.5M / 2M / 6M 三档模型"]
    ISO --> IS2["大模型步数少(欠训) vs 小模型容量小(撞墙)"]
    ISO --> IS3["验证集 Loss 呈现经典 U 型谷底 = 计算最优甜点"]

    C12 --> SCI["科学家单变量消融纪律"]
    SCI --> S1["每次只改1个变量, 锁死 seed / 验证集SHA / 总步数"]
    SCI --> S2["关键坑: Cosine衰减曲线必须对齐各自真实 total_steps!"]
    SCI --> S3["差距小于1%时必跑 >=3 seeds 看均值±标准差"]
```

---

## 二、为什么是 `6ND`？（30 秒推导，终身不忘）

对一个权重矩阵 $W \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$（参数量 $N_W = D_{\text{in}} D_{\text{out}}$），喂入 1 个 Token 向量 $x \in \mathbb{R}^{D_{\text{in}}}$：
1. **前向传播（`y = x @ W`）**：每个权重元素做 1 次乘法 + 1 次加法 = **$2 N_W$ FLOPs**；
2. **反向传播（需要算两件事）**：
   - 算传给上一层的梯度 `dx = dy @ W.T` = **$2 N_W$ FLOPs**；
   - 算权重自身梯度 `dW = x.T @ dy` = **$2 N_W$ FLOPs**；
3. **单 Token 总算力**：$2 + 2 + 2 = \mathbf{6 N_{\text{non-emb}}}$ FLOPs！吃进 $D$ 个 Token 总算力就是 **$C \approx 6 N D$**。
   - *注*：`tok_emb` 查表本质是内存索引拷贝，不参与稠密矩阵乘，所以统计有效算力参数 $N$ 时通常扣除 Embedding（仅在 `lm_head` 计算 `h @ tok_emb.T` 时贡献 `2 * V * D`）。

---

## 三、Chinchilla 训练最优 vs 推理最优（新手最易混淆！）

假设你手里只有 **100 元电费（固定总 FLOPs $C$）**，有两种极端错误的花法：
- **错误 A（盲目堆大模型）**：把模型拉大到 50M，结果电费只够喂 10M Token（严重欠训练，连常用词都没看齐）；
- **错误 B（死抠超小模型）**：模型只有 0.1M，喂了 500M Token，后 400M Token 早已撞上容量天花板白烧电费；
- **Chinchilla 结论（只看训练成本最低）**：参数量 $N$ 和训练 Token 数 $D$ 必须同比例放大，甜点大约在 **$D \approx 20 N$**（比如 5M 模型配约 100M Token）；
- **现代小模型真实策略（看长期推理成本）**：如果你打算把一个 5M/1B 模型部署给一百万用户每天调用十亿次，**推理便宜比训练省电重要 100 倍**！此时应**主动超训（Over-training）**——给小模型喂 $100N \sim 1000N$ 的高质量 Token，把它榨干到极致！

---

## 四、核心实现细节：等算力 IsoFLOPs 受控消融框架（`zero2hero/l2_scaling_ablation.py`，0 `class`）

```python
import math


def count_non_embedding_params(params):
    """统计参与稠密矩阵乘的有效参数量 N（扣除 tok_emb 查表层）。"""
    return sum(int(v.numel()) for k, v in params.items() if k != "tok_emb")


def estimate_train_flops(n_non_emb, total_tokens, vocab_size=0, d_model=0):
    """估算预训练总浮点计算量 C ≈ 6 * (N_non_emb + V*D_lmhead/3) * D。"""
    lm_head_eff = int(vocab_size) * int(d_model)
    return float(6 * (int(n_non_emb) + lm_head_eff) * int(total_tokens))


def plan_isoflops_experiments(model_specs, flops_budgets, tokens_per_step):
    """为每个总算力预算 C 自动反算各档模型的精确训练步数与 D/N 比例。"""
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
                "n_non_emb": n_eff,
                "steps": steps,
                "actual_tokens": actual_tokens,
                "tokens_per_param": round(float(actual_tokens) / float(n_eff), 2),
                "warmup_steps": max(5, int(0.05 * steps)),
            })
    return plan


def check_ablation_hygiene(run_a, run_b):
    """单变量受控消融审计：确保两轮实验的数据集/评测器/种子严格一致。"""
    diffs = []
    for lock_key in ("val_dataset_sha256", "tokenizer_sha256", "eval_harness_version", "seed"):
        if run_a.get(lock_key) != run_b.get(lock_key):
            diffs.append("mismatch:%s" % lock_key)
    return {
        "valid_controlled_comparison": len(diffs) == 0,
        "violations": diffs,
        "bpb_delta": round(float(run_b["val_bpb"]) - float(run_a["val_bpb"]), 6),
        "worst_bucket_delta": round(float(run_b["worst_bucket_acc"]) - float(run_a["worst_bucket_acc"]), 4),
    }
```

---

## 五、科研级消融避坑表（90% 初学者会犯的伪对照！）

| 伪消融错误 | 为什么结论完全不可信 | 正确受控写法 |
|---|---|---|
| 比较 200 步与 1000 步模型，但都把 Cosine 衰减周期设成 `1000` | 200 步模型停在学习率最高点没退火，Loss 虚高一大截！ | **每次独立实验的 Cosine `total_steps` 必须严格等于它自己真实要跑的总步数**（或使用 WSD：Warmup-Stable-Decay 调度） |
| 改架构的同时顺手把学习率也调大了 | 根本分不清涨点来自新架构还是大学习率 | 每次只动 1 个变量；换模型宽度 `D` 时记录清晰的 LR 缩放规则 |
| 跑 1 个 Seed 涨了 `0.3%` 就宣称新方法大胜 | 随机初始化波动都可能有 `±0.5%` | 细微增益必须跑 **`>= 3` 个独立 Seed**，同时报告均值 ± 标准差与最差 Seed 底线 |
| 不同组换了不同的验证集或清洗版本 | 苹果比橘子，Loss 完全不可横向比较 | 所有对照实验强制锁死同一 `val_dataset_sha256`（由 `check_ablation_hygiene` 自动验明） |

---

## 六、本课自测题
1. **估算题**：你用 `mini` 模型（`N_non_emb ≈ 4.82M`）吃进 `100M` Token，大约需要多少 FLOPs？如果在有效吞吐 `10 TFLOPs` 的 GPU 上跑，大约要多少秒？
   - *参考要点*：$C \approx 6 \times 4.82\times 10^6 \times 10^8 \approx 2.89 \times 10^{15}$ FLOPs；在 `10 TFLOPs`（$10^{13}$ FLOPs/s）下约 **`289 秒`（不到 5 分钟）**！
2. **决策题**：为什么手机端 1B 小模型往往会喂 2T Token（`D/N = 2000`），远远偏离 Chinchilla 的 `D/N = 20`？
   - *参考要点*：Chinchilla 优化的是“一次性训练算力最低”；端侧小模型受限于手机内存和推理速度，需要尽量压小参数量 `N`，因此值得多花训练电费去超训把小模型潜力压榨到极限。
3. **排错题**：为什么在画不同步数的缩放曲线时，如果直接截取同一次 10,000 步 Cosine 训练中途第 2,000 步的验证 Loss，会系统性低估 2,000 步模型的真实上限？
   - *参考要点*：第 2,000 步时学习率还停在近峰值，远未退火沉入谷底；独立 2,000 步训练在第 1,500~2,000 步充分退火后验证 Loss 会明显更低。
