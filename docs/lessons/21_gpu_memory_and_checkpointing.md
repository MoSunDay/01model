# 第 21 课 · 系统课：显存四件套精确算账 + Activation Checkpointing 实测

> **所属阶段**：L5 · 系统算账、量化导出与毕业实战部署
> **课堂学习笔记（Q&A）**：[21_qa.md](../qa/21_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 掌握大模型训练「显存四件套」与推理 `KV-Cache` 精确算账公式，跑代码前 10 秒预判会不会 OOM；② 看透 LoRA 省 80%+ 静态显存、FlashAttention 消除 $O(T^2)$ 激活爆炸的底层账本；③ 亲手实现纯函数显存估算器与 **Activation Checkpointing（~30% 重算换 70% 激活显存）** 实测工具。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **OOM（爆显存）** | Out Of Memory：显卡显存塞不下「权重 + 梯度 + 优化器状态 + 前向激活值」四件套，程序崩溃 |
| **静态显存 `16~18P`** | 混合精度全参训练时，每 1 个参数需 FP32 主权(4B)+半精度副本(2B)+梯度(2~4B)+AdamW `m/v`(8B) ≈ 16~18 字节 |
| **FlashAttention（SDPA）** | 把注意力在 GPU 超快片上缓存分块算完即丢，避免把巨型 `T×T` 矩阵存进显存，把 $O(T^2)$ 激活压成 $O(T)$ |
| **Activation Checkpointing** | 前向只保留每层入口张量、算完中间激活即扔，反向回到该层时临时重跑一遍——多花 ~30% 时间省 60%~80% 激活显存 |
| **KV-Cache & GQA** | 推理时缓存历史 K/V 占 `2·L·B·T·H_kv·Dh·bytes`；GQA 减少 K/V 头数让长文本并发显存成倍缩小 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C21["第21课: 显存算账与 Checkpointing"]

    C21 --> TR["训练显存四件套"]
    TR --> TR1["1. 模型权重: FP32主权 4P + 半精度副本 2P = 6P"]
    TR --> TR2["2. 梯度缓冲: 2P ~ 4P (zero_grad 建议 set_to_none=True)"]
    TR --> TR3["3. AdamW 状态: FP32 动量 m + 二阶矩 v = 8P (静态最大头)"]
    TR --> TR4["4. 前向激活: 朴素注意力 O(L*B*H*T^2) vs FlashAttn O(L*B*T*D)"]

    C21 --> INF["推理显存两件套"]
    INF --> IF1["只读权重: P * dtype_bytes (无梯度无优化器)"]
    INF --> IF2["动态 KV-Cache: 2 * L * B * T * n_kv_heads * head_dim * bytes"]

    C21 --> CKPT["Activation Checkpointing 原理"]
    CKPT --> CK1["前向只保留每层入口张量 x, 中间激活算完即丢"]
    CKPT --> CK2["反向传播回到该层时临时重跑一遍前向恢复激活"]
    CKPT --> CK3["代价 +30% 耗时 -> 换取 60%~80% 激活显存削减, 梯度完全等价"]

    C21 --> OOM["爆显存 (OOM) 排雷优先级"]
    OOM --> O1["缩 Micro-Batch + 梯度累积 -> 开 FlashAttn -> 开 Checkpointing -> LoRA"]
```

---

## 二、手算一笔明白账：为什么 1B 模型全参训练要 ~18 GB 静态显存？

设模型参数量为 $P$（例如 $P = 10^9 = 1\text{B}$），采用工业标配 **混合精度 AMP（BF16/FP16 计算）+ FP32 AdamW**：

| 显存组成部分 | 字节公式（每参数） | 1B 全参微调 | 1B LoRA（2% 可训） | 关键说明 |
|---|---|---:|---:|---|
| 权重（FP32 主权 + 半精度副本） | `4P + 2P = 6P` | `6.0 GB` | `2.08 GB` | LoRA 冻结底座只留 2B 半精度 |
| 梯度（FP32/半精度） | `2P ~ 4P` | `2.0~4.0 GB` | `0.08 GB` | 只给可训参数存梯度 |
| AdamW 状态（FP32 `m` + `v`） | `4P + 4P = 8P` | **`8.0 GB`** | **`0.16 GB`** | **全参静态最大头！** |
| **静态显存小计** | **`16P ~ 18P`** | **`16~18 GB`** | **`~2.3 GB`** | LoRA 立省 **~87%** 静态显存！ |

再加上动态大头——**前向激活值**（随着 Batch $B$ 和序列长度 $T$ 迅速增长）：
- **未开 FlashAttention**：每层必须显式存下 $T \times T$ 注意力分数和 Softmax 概率，额外吃掉 `2 * L * B * H * T^2 * 2` Bytes；当 $T$ 从 `512` 翻到 `4096` 时，这部分暴涨 **64 倍**！
- **开启 FlashAttention（PyTorch SDPA）**：注意力矩阵在 GPU 高速 SRAM 分块算完即丢，显存回落至线性 `O(L * B * T * D)`；
- **推理阶段 KV-Cache 速算**：每层缓存历史 Key 与 Value，公式为：
  $$\text{KV-Cache (Bytes)} = 2 \times L \times B \times T \times (H_{\text{kv}} \cdot D_h) \times \text{bytes}$$
  例：`L=24, B=4, T=4096, H_kv*D_h=2048, FP16(2B)` → `2 * 24 * 4 * 4096 * 2048 * 2 ≈ 3.22 GB`（这就是现代大模型采用 GQA 减少 $H_{\text{kv}}$ 的直接原因！）。

---

## 三、完整纯函数「显存估算器 + Activation Checkpointing 实测」（`zero2hero/l5_memory_and_ckpt.py`，0 `class`）

```python
import time
import torch
from torch.utils.checkpoint import checkpoint

_GB = float(1024 ** 3)


def estimate_training_vram_gb(
    num_params,
    n_layers,
    d_model,
    n_heads,
    batch_size,
    seq_len,
    trainable_ratio=1.0,
    use_flash_attn=True,
    use_ckpt=False,
    amp_bytes=2,
):
    """纯函数显存四件套估算器：训练开跑前 1 秒算清静态与激活显存明细（单位 GB）。"""
    p = float(num_params)
    tr = max(0.0, min(1.0, float(trainable_ratio)))
    # 静态三件套：冻结权重仅存 amp_bytes；可训权重需 FP32 主权(4) + 半精度副本(2) + 梯度(4) + AdamW m/v(8)
    frozen_w_b = p * (1.0 - tr) * amp_bytes
    train_w_b = p * tr * (4 + amp_bytes)
    grads_b = p * tr * 4.0
    optim_b = p * tr * 8.0

    # 动态激活值：按每层约需缓存 12 个 [B, T, D] 中间张量估算（Norm/QKV/MLP/SwiGLU 门控）
    per_layer_linear_b = 12.0 * batch_size * seq_len * d_model * amp_bytes
    attn_quad_b = 0.0 if use_flash_attn else (4.0 * batch_size * n_heads * seq_len * seq_len * amp_bytes)
    per_layer_b = per_layer_linear_b + attn_quad_b

    if use_ckpt:
        # Checkpointing 仅保留每层入口 x（L * B * T * D），外加反向重算时 1 层的瞬时工作区
        act_b = (n_layers * batch_size * seq_len * d_model * amp_bytes) + per_layer_b
    else:
        act_b = n_layers * per_layer_b

    total_b = frozen_w_b + train_w_b + grads_b + optim_b + act_b
    return {
        "weights_gb": (frozen_w_b + train_w_b) / _GB,
        "grads_gb": grads_b / _GB,
        "optim_gb": optim_b / _GB,
        "activations_gb": act_b / _GB,
        "total_gb": total_b / _GB,
    }


def estimate_kv_cache_gb(n_layers, n_kv_heads, head_dim, batch_size, seq_len, dtype_bytes=2):
    """推理期 KV-Cache 精确显存公式（GB）。"""
    total_bytes = 2.0 * n_layers * batch_size * seq_len * n_kv_heads * head_dim * dtype_bytes
    return total_bytes / _GB


def forward_blocks_with_ckpt(x, block_params_list, block_fn, use_ckpt=False):
    """纯函数逐层前向执行器：开启 use_ckpt=True 时用时间换显存，务必 use_reentrant=False。"""
    h = x
    for bp in block_params_list:
        if use_ckpt and torch.is_grad_enabled():
            h = checkpoint(lambda inp, p=bp: block_fn(inp, p), h, use_reentrant=False)
        else:
            h = block_fn(h, bp)
    return h


def benchmark_step_memory_and_time(step_fn):
    """实测单步训练的真实峰值显存与耗时（无 GPU 环境自动回退为纯计时模式）。"""
    has_cuda = torch.cuda.is_available()
    if has_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    loss_val = float(step_fn())
    if has_cuda:
        torch.cuda.synchronize()
        peak_alloc_mb = torch.cuda.max_memory_allocated() / float(1024 ** 2)
        peak_reserved_mb = torch.cuda.max_memory_reserved() / float(1024 ** 2)
    else:
        peak_alloc_mb, peak_reserved_mb = 0.0, 0.0
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "loss": loss_val,
        "elapsed_ms": elapsed_ms,
        "peak_alloc_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_reserved_mb,
    }
```

---

## 四、实测预期对照表（`L=12, D=768, H=12, B=8, T=1024`, BF16）

| 配置方案 | 静态三件套 | 激活显存 | 总峰值显存 | 单步耗时倍率 | 与标准反向梯度误差 |
|---|---:|---:|---:|---:|---:|
| 1. 常规前向（无 FlashAttn / 无 Ckpt） | `1.5 GB` | `~6.8 GB` | `~8.3 GB` | `1.00×` | 基准 `0.0` |
| 2. 开启 FlashAttention（SDPA） | `1.5 GB` | `~1.8 GB` | `~3.3 GB` | **`0.72×`（更快！）** | `< 1e-4` |
| 3. FlashAttn + **Activation Checkpointing** | `1.5 GB` | **`~0.3 GB`** | **`~1.8 GB`** | `0.95×`（比方案 2 慢 ~32%） | **`< 1e-6`（数学等价）** |

> **关键认知**：Activation Checkpointing **不会损失一丁点训练精度**，它算出的梯度与常规反向在数学上严格一致；只是前向少存激活、反向时多做一次重算，用约 `+30%` 的算力时间换回 **60%~80% 的激活显存**！

---

## 五、常见踩坑与排雷表

| 常见坑 | 表现症状 | 根因与修复方案 |
|---|---|---|
| `checkpoint(..., use_reentrant=True)` | 浅层权重梯度静默变成 `None` 或报 RNG 警告 | 旧版重入模式在首层输入 `requires_grad=False` 时丢梯度；一律显式写 `use_reentrant=False` |
| 缩 `batch_size` 后不配梯度累积 | 显存降下来了，但 Loss 剧烈震荡训不稳 | 保持 `effective_batch = micro_batch * grad_accum` 不变，只缩单步 `micro_batch` |
| `optimizer.zero_grad()` 不写 `set_to_none=True` | 反向传播峰值平白多占一整份 `4P` 梯度显存 | 改为 `zero_grad(set_to_none=True)`，让旧梯度缓冲立刻释放还给显存分配器 |
| 静态显存已爆却盲目开 Checkpointing | 开了 Ckpt 显存几乎没降，照样 OOM | Checkpointing **只压缩激活值**，不压缩静态权重与 AdamW 状态；静态超标请上 LoRA / 8-bit 优化器 / ZeRO |

---

## 六、本课自测题

1. **速算题**：一个 7B 模型全参用 BF16 AMP + FP32 AdamW 训练，不算激活值，光静态三件套至少需要多少 GB 显存？能否塞进单张 24 GB 消费级显卡？
   - *参考要点*：静态约 `16~18 Bytes/参数 × 7B ≈ 112 ~ 126 GB`，远超 24 GB 单卡；单卡 24 GB 微调 7B 必须靠 **QLoRA（4-bit 底座 ~4 GB + LoRA 微量优化器）+ Checkpointing**。
2. **原理题**：如果单步训练总时间原本是 `1 份前向 + 2 份反向 = 3 份`，开启全层 Activation Checkpointing 后为什么耗时大约只增加 `~33%` 而不是翻倍？
   - *参考要点*：反向传播只需重跑一遍前向（`+1 份`），总耗时变为 `1(前向) + 1(重算) + 2(反向) = 4 份`，相对 `3 份`恰好增加 `1/3 ≈ 33%`。
3. **推理题**：部署服务并发从 `B=1` 涨到 `B=32` 时，为什么模型权重显存纹丝不动，显存却突然 OOM？
   - *参考要点*：权重显存与并发 `B` 无关，但 **KV-Cache 显存与 `B × T` 严格成正比**；32 路长上下文并发时 KV-Cache 往往迅速反超模型本体大小！
