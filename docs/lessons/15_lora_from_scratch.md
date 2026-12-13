# 第 15 课 · 零黑盒手写 LoRA 低秩适配器微调（显存账本 + 秩 `r` 消融）

> **所属阶段**：L3 · 监督微调（SFT）与高效微调（LoRA）
> **课堂学习笔记（Q&A）**：[15_qa.md](../qa/15_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 彻底算清 LoRA 到底省掉了哪一块显存（为什么说它砍掉了最贵的 AdamW 动量墙）；② 用纯函数手写 `init_gpt_lora / linear_lora / merge_gpt_lora`，吃透「`A` 随机、`B` 全零」的对称破缺设计；③ 掌握秩 `r=4/8/16`、缩放 `α/r` 与 LoRA 学习率放大 3~5× 的实战规律。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **LoRA（低秩适配器）** | Low-Rank Adaptation：把几百亿底座权重彻底冻住，只外挂两个极瘦小矩阵 `A × B` 做微调，省掉 80%+ 静态显存 |
| **Rank `r`（秩）** | 两个瘦矩阵中间的窄腰宽度（常见 `r = 4 / 8 / 16`）：`r` 越小参数越省，越大拟合能力越强 |
| **`B = 0` 零初始化** | 初始化时把矩阵 `B` 全填 `0`，保证训练第 0 步增量 `A @ B == 0`，完美继承原底座零破坏 |
| **Alpha (`α`) & Lossless Merge** | `α / r` 控制适配器缩放幅度；训完可直接把 `(α/r) * A @ B` 加回原权重 `W` 实现**无损合并**，上线推理 0 额外开销 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C15["第15课: 零黑盒手写 LoRA"]

    C15 --> WHY["LoRA 为什么能省 70%+ 训练显存"]
    WHY --> W1["主权重 W0 冻结: requires_grad=False (FP16 仅 2P Bytes)"]
    WHY --> W2["砍掉主权重梯度 (2P-4P) + AdamW m/v (8P) 两大显存怪兽"]
    WHY --> W3["低秩假设: 任务微调的权重增量 ΔW 本质集中在极低维子空间"]

    C15 --> MATH["核心数学与初始化细节"]
    MATH --> M1["行向量前向: y = x @ W0 + (alpha/r) * ((x @ A) @ B)"]
    MATH --> M2["A: [D_in, r] 高斯随机; B: [r, D_out] 全零初始化"]
    MATH --> M3["严禁 A/B 同时全0 (梯度死锁永远不更新!)"]
    MATH --> M4["严禁前向先乘 A@B: 先算 (x@A)@B 避免大矩阵开销"]

    C15 --> ENG["工程最佳实践与无损合并"]
    ENG --> E1["覆盖层: Attention(QKV/O) + FFN(Gate/Up/Down) 全挂最稳"]
    ENG --> E2["超参: 默认 r=8, alpha=16, LR 比全参 SFT 高 3x-5x"]
    ENG --> E3["上线前 Merge: W_merged = W0 + (alpha/r)*(A@B) -> 0推理延迟"]
    ENG --> E4["多租户热切换: 1份冻结底座 + N份KB级LoRA插件"]
```

---

## 二、算一笔明白账：LoRA 究竟省了哪一块显存？

以一个 `1B`（$10^9$ 参数）模型为例，对比全参微调 vs LoRA（假设可训练低秩参数仅占 `2%`，即 `20M`）：

| 静态显存项 | 全参 AMP 微调 | LoRA 微调（冻结基座 FP16） | 省了多少 |
|---|---:|---:|---|
| 冻结基座权重 | 6.0 GB（FP32 主副本 + FP16） | **2.0 GB**（只存只读 FP16） | -66% |
| 可训练参数 + 梯度 | 4.0 GB | **0.16 GB**（仅 `20M`） | **-96%** |
| AdamW 状态（`m` + `v` FP32） | **8.0 GB** | **0.16 GB** | **-98%** |
| **静态总显存合计** | **~18.0 GB** | **~2.32 GB** | **直降 87%！** |

> **关键认知**：LoRA 省掉的几乎全部是**主权重的梯度与 AdamW 优化器状态**；它**不会**直接减少前向激活值显存（长序列激活依然要靠 L5 的 Activation Checkpointing 来省）。

---

## 三、初始化陷阱解析：为什么必须「`A` 随机、`B` 全零」？

假设 $y = x W_0 + s \cdot (x A) B$，求梯度可得：
$$\frac{\partial L}{\partial B} = s (x A)^\top \frac{\partial L}{\partial y}, \quad \frac{\partial L}{\partial A} = s x^\top \Big(\frac{\partial L}{\partial y} B^\top\Big)$$
看这三条初始化情况的区别：
1. **A 随机、B 全零（标准 LoRA）**：
   - 第 0 步：$\Delta W = A \cdot 0 = 0$，模型起步输出与冻结预训练底座 **100% 逐位一致**，绝不破坏已有能力；
   - 第 1 步反传：`dB` 非零（因为 `x @ A` 非零！）→ `B` 立刻被更新为非零 → 第 2 步起 `dA` 也非零，两者顺利协同学习！
2. **A 和 B 都全零（致命死锁）**：`dB = 0` 且 `dA = 0`，参数永远纹丝不动！
3. **A 和 B 都随机**：第 0 步就往预训练权重里注入随机噪声，起步 Loss 飙升。

---

## 四、完整纯函数手写 LoRA 实现（`zero2hero/l3_lora.py`，0 `class`）

```python
import math
import torch

from zero2hero.l2_eval_harness import params_sha256

LORA_TARGET_SUFFIXES = ("w_qkv", "w_o", "w_gate", "w_up", "w_down")


def init_gpt_lora(frozen_params, rank=8, alpha=16.0, seed=42):
    """为冻结 GPT 的所有目标 2D 线性权重创建纯函数 LoRA 适配器字典。"""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    adapters = {}
    trainable_numel = 0
    frozen_numel = sum(int(v.numel()) for v in frozen_params.values())

    for name, w in frozen_params.items():
        if w.ndim != 2 or not name.endswith(LORA_TARGET_SUFFIXES):
            continue
        d_in, d_out = int(w.shape[0]), int(w.shape[1])
        a = (torch.randn((d_in, rank), generator=g) * (1.0 / math.sqrt(d_in))).to(w.device, dtype=torch.float32)
        b = torch.zeros((rank, d_out), device=w.device, dtype=torch.float32)
        adapters[name + ".lora_A"] = a.requires_grad_(True)
        adapters[name + ".lora_B"] = b.requires_grad_(True)
        trainable_numel += int(a.numel() + b.numel())

    return {
        "adapters": adapters,
        "rank": int(rank),
        "alpha": float(alpha),
        "trainable_params": trainable_numel,
        "frozen_params": frozen_numel,
        "trainable_ratio_pct": round(100.0 * trainable_numel / max(frozen_numel, 1), 3),
    }


def linear_with_lora(x, w_frozen, weight_name, lora_bundle):
    """零黑盒 LoRA 线性层前向：严格先算 (x @ A) 再 @ B，不展开大矩阵。"""
    base_out = x @ w_frozen
    adp = lora_bundle["adapters"]
    ka = weight_name + ".lora_A"
    if ka not in adp:
        return base_out
    a = adp[ka].to(dtype=x.dtype)
    b = adp[weight_name + ".lora_B"].to(dtype=x.dtype)
    scale = float(lora_bundle["alpha"]) / float(lora_bundle["rank"])
    return base_out + ((x @ a) @ b) * scale


def merge_lora_into_base(frozen_params, lora_bundle):
    """部署前无损合并：W_merged = W0 + (alpha / r) * (A @ B)，推理零额外开销。"""
    scale = float(lora_bundle["alpha"]) / float(lora_bundle["rank"])
    adp = lora_bundle["adapters"]
    merged = {}
    for name, w in frozen_params.items():
        ka = name + ".lora_A"
        if ka in adp:
            delta = (adp[ka].detach().to(torch.float32) @ adp[name + ".lora_B"].detach().to(torch.float32)) * scale
            merged[name] = (w.detach().to(torch.float32) + delta).to(w.dtype).contiguous()
        else:
            merged[name] = w.detach().clone()
    return merged


def verify_lora_invariants(x_sample, frozen_params, lora_bundle, forward_lora_fn, forward_base_fn):
    """三大黄金校验：冻结SHA不变 + 合并前后前向等价 (<1e-5)。"""
    sha_before = params_sha256(frozen_params)
    with torch.no_grad():
        y_lora = forward_lora_fn(x_sample, frozen_params, lora_bundle)
        merged = merge_lora_into_base(frozen_params, lora_bundle)
        y_merged = forward_base_fn(x_sample, merged)
    sha_after = params_sha256(frozen_params)
    merge_err = float((y_lora - y_merged).abs().max().item())
    assert sha_before == sha_after, "Frozen base weights were mutated!"
    assert merge_err < 1e-5, "LoRA merge mismatch: %g" % merge_err
    return {"frozen_sha_unchanged": True, "merge_max_abs_err": round(merge_err, 8)}
```

---

## 五、秩 `r` 消融与常见踩坑排雷表

| 实验 / 坑点 | 现象或实证规律 | 最佳实践 |
|---|---|---|
| 秩 `r = 4 / 8 / 16` 对比 | 简单格式/风格微调 `r = 4~8` 已逼近全参；复杂推理/代码任务 `r = 16~32` 明显更稳 | 从 `r = 8, alpha = 16` 起步，若训练集 Loss 下不去再翻倍 `r` |
| 沿用全参 SFT 的极小 LR（如 `5e-5`） | LoRA 训得很慢、收敛明显落后全参 | LoRA 参数少且从 0 增量起跑，LR 应比全参高 **3×~5×**（如 `3e-4 ~ 1e-3`） |
| 只给 `Q, V` 加 LoRA，漏了 FFN | 复杂任务上限比全参低一截 | 现代共识：**Attention + SwiGLU FFN 全线性层都挂 LoRA**，只多 1% 参数却稳得多 |
| 忘记给冻结基座设 `requires_grad_(False)` | 显存一点没省下来，基座还被意外改写 | 初始化前强制 `{k: v.detach().requires_grad_(False) ...}` 并用 `params_sha256` 审计 |

---

## 六、本课自测题
1. **复杂度题**：若 `B=8, T=256, D_in=D_out=1024, r=8`，先算 `(x @ A) @ B` 与先算 `x @ (A @ B)` 哪种更快？为什么？
   - *参考要点*：先算 `(x @ A) @ B` 把中间维度压到 `r=8`，总乘加次数约 `2 * 2048 * 1024 * 8 ≈ 3.3e7`；若先算 `A @ B` 再乘 `x`，仅 `x @ W_delta` 就要 `2048 * 1024 * 1024 ≈ 2.1e9`（慢 **64 倍**！）。
2. **多任务架构题**：为什么一台服务器上同时服务 50 个不同客户的微调小模型，用 LoRA 比存 50 份全参模型省几十倍磁盘与显存？
   - *参考要点*：内存中只需常驻 **1 份共享只读冻结基座 `W_0`**，为 50 个客户各挂一份极小的 `(A_i, B_i)`（几百 KB～几 MB）即可按请求动态切换——这与进阶项目 DynaReason 的 `Tier-0 冻结核心 + Tier-1 HyperLoRA` 思想一脉相承！
3. **验证题**：为什么 `merge_lora_into_base` 之后，推理延迟和原始基座模型完全一模一样？
   - *参考要点*：合并后的 `W_merged` 与 `W_0` 形状完全相同，推理时不再多算 `(x @ A) @ B` 旁路，实现零额外计算开销。
