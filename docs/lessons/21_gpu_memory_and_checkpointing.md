# 第 21 课 · 系统课：显存四件套精确算账 + Activation Checkpointing 实测

> **所属阶段**：L5 · 系统算账、量化导出与毕业实战部署
> **课堂学习笔记（Q&A）**：[21_qa.md](../qa/21_qa.md)（含「FP16/BF16 吃数归零为何必须留 FP32 主权重」「`set_to_none=True` 与 `use_reentrant=False` 底层原理」手算）
> **学完你能带走**：① 用「1 个参数一鱼四吃 = 18 字节」的口算表，开跑代码前 10 秒算出 1B / 7B 训练与并发推理到底要多少 GB 显存；② 手算透 **FlashAttention 压平 $T^2$ 爆炸** 与 **Activation Checkpointing（144 张草稿纸砍到 24 张）** 的省显存原理；③ 跑通纯函数 `l5_memory_and_ckpt.py`，看 V100 实测峰值激活显存直降 **`69.37%`** 且梯度误差严格 **`0.0`**。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **OOM（爆显存）** | Out Of Memory：显卡显存装不下「权重 + 梯度 + 优化器账本 + 前向激活草稿纸」四件套，程序直接崩 |
| **静态显存 `18P`** | 混合精度全参训练时，每 1 个参数都要占 `FP32 主权(4B) + 半精度副本(2B) + 梯度(4B) + AdamW m/v(8B) = 18 字节` |
| **FlashAttention（SDPA）** | 把注意力拆成小块在 GPU 超快片上缓存算完即丢，不把巨型 `T×T` 大表存显存，彻底干掉长度平方爆炸 |
| **Activation Checkpointing** | 前向只留每层“入口考卷”，中间草稿算完就撕；反向退到哪层再临时重算那一层——多花 ~33% 时间省 ~70% 激活显存 |
| **KV-Cache & GQA** | 推理缓存历史 Key/Value 占 `2·L·B·T·(H_kv·Dh)·bytes`；GQA 减少 K/V 头数让多路并发显存成倍缩小 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C21["第21课: 显存算账与 Checkpointing"]

    C21 --> TR["训练显存四件套 (1参数吃18字节)"]
    TR --> TR1["1. 权重: FP32主权 4B + 半精度副本 2B = 6B"]
    TR --> TR2["2. 梯度: FP32 梯度缓冲 = 4B"]
    TR --> TR3["3. AdamW: 动量 m 4B + 方差 v 4B = 8B (最大头)"]
    TR --> TR4["4. 动态激活: 朴素 T^2 爆炸 vs FlashAttn 线性"]

    C21 --> CKPT["Activation Checkpointing (时间换显存)"]
    CKPT --> CK1["常规 12层存 144张草稿 -> Ckpt 只留 12入口+12瞬时=24张"]
    CKPT --> CK2["时间从 3份(1前+2反) 变 4份(1前+1重+2反): 约 +33%"]
    CKPT --> CK3["数学严格等价: V100 实测梯度误差 0.0, 省显存 69.37%"]

    C21 --> INF["推理显存两件套"]
    INF --> IF1["只读权重: 2B/参数 (无梯度无优化器)"]
    INF --> IF2["动态 KV-Cache: 并发 B 与长度 T 一翻倍就暴涨"]
```

---

## 二、掰开算透：四笔救命显存账

### 1. 静态显存账：为什么 1 个参数要「一鱼四吃」占掉 `18 字节`？

明明 1B（10 亿）模型用 FP16 加载只要 `2 GB`，为什么一开全参训练瞬间爆掉 16 GB 显卡？因为混合精度（AMP）+ FP32 AdamW 下，**每一个可训参数**都要在显存里同时养 4 份数据：

| 显存组成部分 | 每 1 个参数占几字节 | 1B 全参（按 GiB `÷ 1024³`） | 7B 全参（GiB） | 1B LoRA（仅 2% 可训） | 大白话作用 |
|---|---:|---:|---:|---:|---|
| 1. 权重（FP32原件 + 半精度副本） | `4 + 2 = 6 B` | `5.59 GiB` | `39.12 GiB` | `1.94 GiB` | FP16 跑得快，FP32 防 `1.0+0.0001=1.0` 吃数（手算见 [21_qa.md](../qa/21_qa.md)） |
| 2. 梯度（FP32 梯度） | `4 B` | `3.73 GiB` | `26.08 GiB` | `0.07 GiB` | 装反向传播算出的每个参数修改意见 |
| 3. AdamW 账本（`m` + `v`） | `4 + 4 = 8 B` | **`7.45 GiB`** | **`52.15 GiB`** | **`0.15 GiB`** | **全参静态最大头**：每参数存 2 个 FP32 历史数 |
| **静态三件套合计** | **`18 B`** | **`16.76 GiB`** | **`117.35 GiB`** | **`2.16 GiB`** | **LoRA 静态直接省掉 `87%`！** |

> **一句话秒算 LoRA 为什么省显存**：98% 底座参数冻结，只留 `2 字节` 半精度只读（不要 FP32 原件、不要梯度、不要 AdamW 账本）；只有 `2%` 新参数吃满 `18 字节` → 平均每参数从 `18 B` 暴跌到 `0.98×2 + 0.02×18 = 2.32 B`！

### 2. 动态激活账：为什么序列长度 `×8`，朴素注意力显存直接 `×64`？

训练反向传播算链式法则，需要前向每层的中间输出（激活值）。如果不开启 FlashAttention，每层每个头都必须把一张 `T × T` 注意力大表写进显存：
- 以 `L=24 层, B=4, H=16 头, FP16(2B)` 为例，存分数 + Softmax 概率两张表：
  - `T = 512`：`512 × 512 = 26.2 万` 格 → 约 **`1.5 GiB`**；
  - `T = 4096`（长度 `×8`）：`4096 × 4096 = 1677.7 万` 格（**`×64 倍`**）→ 光注意力草稿就炸到 **`96 GiB`**！
- **FlashAttention（PyTorch SDPA）**：把 `4096 × 4096` 切成小块在 GPU 超快片上缓存（SRAM）里算完就扔，**根本不往显存写那张巨表**，显存立刻跌回和 `T` 成正比！

### 3. Activation Checkpointing 手算：凭什么少存 `70%~83%` 激活、时间只慢 `~33%`？

拿一个 **12 层** 模型打比方，假设每层前向会产生 **`12 张`** 中间草稿纸（Norm / Q / K / V / SwiGLU 门控等）：
- **常规前向**：12 层全部留着等反向 → 峰值要塞 **`12 × 12 = 144 张`** 草稿纸；
- **开启 Checkpointing**：每层**只存 1 张入口考卷**（12 层共 `12 张`），中间草稿算完当场撕掉；反向退到第 `k` 层时，拿入口考卷把**单单这一层**重新算一遍（瞬时占 `12 张`）→ 峰值总共只要 **`12 + 12 = 24 张`**（激活显存立砍 **`83%`**！）。
- **时间账为什么只多 `+33%` 而不是翻倍？** 常规 1 步 = `1 份前向 + 2 份反向 = 3 份`；开启重算 = `1 份前向 + 1 份重算 + 2 份反向 = 4 份`，只多 `1/3 ≈ 33%`！而且算出的梯度跟常规反向**数学完全一模一样**。

### 4. 推理 KV-Cache 手算：为什么单人聊天很省，并发一多就 OOM？

推理不用存梯度和优化器，显存只剩「权重 + KV-Cache」，其中 KV-Cache 公式严丝合缝：
$$\text{KV-Cache (Bytes)} = 2\text{ (K和V)} \times L \times B \times T \times (H_{\text{kv}} \cdot D_h) \times \text{bytes}$$
代入 `L=24 层, B=4 并发, T=4096 长度, H_kv·D_h=2048, FP16(2B)`：
- `2 × 24 × 4 × 4096 × 2048 × 2 = 3,221,225,472 Bytes` = **`3.00 GiB`**（正好验证下面代码结果！）；
- 如果上线后并发从 `B=4` 涨到 `B=32`，KV-Cache 立刻 `×8` 飙到 **`24.00 GiB`**——模型权重纹丝不动，显存却瞬间 OOM！

---

## 三、完整纯函数「显存估算器 + Checkpointing 实测」（`zero2hero/l5_memory_and_ckpt.py`，0 `class`）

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
    """纯函数显存四件套估算器：训练开跑前 1 秒算清静态与激活显存明细（单位 GiB）。"""
    p = float(num_params)
    tr = max(0.0, min(1.0, float(trainable_ratio)))
    # 冻结参数只留 amp_bytes；可训参数吃满 FP32主权(4) + 半精度副本(2) + 梯度(4) + AdamW m/v(8) = 18B
    frozen_w_b = p * (1.0 - tr) * amp_bytes
    train_w_b = p * tr * (4 + amp_bytes)
    grads_b = p * tr * 4.0
    optim_b = p * tr * 8.0

    # 动态激活：每层按约 12 个 [B, T, D] 中间张量估算；不开 FlashAttn 则叠加 O(T^2) 注意力矩阵
    per_layer_linear_b = 12.0 * batch_size * seq_len * d_model * amp_bytes
    attn_quad_b = 0.0 if use_flash_attn else (4.0 * batch_size * n_heads * seq_len * seq_len * amp_bytes)
    per_layer_b = per_layer_linear_b + attn_quad_b

    if use_ckpt:
        # Checkpointing 只留每层 1 张入口张量 + 反向重算单层的瞬时工作区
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
    """推理期 KV-Cache 精确显存公式（GiB）。"""
    total_bytes = 2.0 * n_layers * batch_size * seq_len * n_kv_heads * head_dim * dtype_bytes
    return total_bytes / _GB


def forward_blocks_with_ckpt(x, block_params_list, block_fn, use_ckpt=False):
    """纯函数逐层前向执行器：开启 use_ckpt=True 时务必显式传 use_reentrant=False。"""
    h = x
    for bp in block_params_list:
        if use_ckpt and torch.is_grad_enabled():
            h = checkpoint(lambda inp, p=bp: block_fn(inp, p), h, use_reentrant=False)
        else:
            h = block_fn(h, bp)
    return h


def benchmark_step_memory_and_time(step_fn):
    """实测单步训练的真实峰值显存与耗时（无 GPU 自动回退为纯计时模式）。"""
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

## 四、实操对照：V100 真实算账与实测体检单（`out/l5_21_memory_ckpt_report.json`）

运行 `python3 -m zero2hero.l5_memory_and_ckpt --seed 42 --out out/l5_21_memory_ckpt_report.json`，第一张表是 1B 模型估算账本，第二张表是单卡 V100 上 `6.624M` 模型**真刀真枪开/关 Checkpointing 的实测对比**：

| 1B 模型训练估算方案 | 权重 | 梯度 | AdamW | 激活值 | 总显存（GiB） | 24GB 显卡能跑吗？ |
|---|---:|---:|---:|---:|---:|---|
| 1. `est_1b_full_amp`（全参 + 无 Ckpt） | `5.59` | `3.73` | `7.45` | `9.00` | **`25.76 GiB`** | **OOM 爆显存！** |
| 2. **`est_1b_lora_ckpt`（LoRA 2% + Ckpt）** | `1.94` | `0.07` | `0.15` | **`1.13`** | **`3.29 GiB`** | **立省 `87%`，笔记本 6GB 显卡也能跑！** |

| V100 实测项（`6.624M` 参数模型） | 峰值增量显存 | 显存节省比例 | 与常规反向的 Loss 误差 | 最大梯度绝对误差 |
|---|---:|---:|---:|---:|
| 常规前向反向（关闭 Ckpt） | `281.30 MB` | 基准 | `0.0` | `0.0` |
| **开启 Activation Checkpointing** | **`86.16 MB`** | **`69.37%`** | **`0.0`（完全一致！）** | **`0.0`（逐比特一致！）** |

> **小注**：在微小的 6.6M 模型单步基准中，首次触发 `checkpoint` 调度图会有额外 Python/CUDA 预热耗时；到百兆/十亿级大算子占主导的真实训练里，稳态耗时增量就是前面算过的理论值 **`~+33%`**。

---

## 五、常见踩坑与排雷表

| 常见坑 | 表现症状 | 根因与修复方案 |
|---|---|---|
| `checkpoint(..., use_reentrant=True)` | 浅层参数梯度静默变 `None` 或报随机状态警告 | 旧版重入模式在首层输入无需梯度时会断链路；一律写 `use_reentrant=False`（底层原因见 [21_qa.md](../qa/21_qa.md)） |
| 缩 `batch_size` 后忘配梯度累积 | 显存降了，但 Loss 狂抖学不好 | 保持 `effective_batch = micro_batch × grad_accum` 不变，只缩单步 `micro_batch` |
| `optimizer.zero_grad()` 不加 `set_to_none=True` | 峰值显存平白多占一整份 `4P` 梯度缓冲 | 改为 `zero_grad(set_to_none=True)`，反向前把旧梯度直接释放回分配器（详解见 [21_qa.md](../qa/21_qa.md)） |
| 静态显存已超 24GB 却指望 Checkpointing 救命 | 开了 Ckpt 依然当场 OOM | Checkpointing **只压激活值**，压不动静态权重与 AdamW；静态超标请上 LoRA / 8-bit 优化器 / ZeRO |

---

## 六、本课自测题

1. **口算题**：一个 7B 模型全参用 BF16 AMP + FP32 AdamW 训练，不算激活值，单是静态三件套至少占多少 GB？能塞进单张 24 GB 显卡吗？
   - *参考要点*：`7B × 18 Bytes = 126 GB`（约 `117.35 GiB`），远超 24 GB！单卡 24 GB 微调 7B 必须靠 **LoRA / QLoRA（把静态压到 `4~15 GB`）+ Checkpointing**。
2. **算术题**：为什么开启全层 Checkpointing 后，大模型单步耗时大约只增加 `+33%` 而不是 `+100%`？
   - *参考要点*：原来 1 步是 `1 份前向 + 2 份反向 = 3 份`；重算只多跑 1 遍前向，总计 `1 + 1 + 2 = 4 份`，增量就是 `1/3 ≈ 33%`。
3. **推理题**：并发请求从 `B=4` 涨到 `B=32` 时，模型权重一字节都没变大，为什么显卡突然 OOM？
   - *参考要点*：**KV-Cache 显存与并发数 `B` 严格成正比**！如前算例，`B=4` 时 KV-Cache 是 `3.0 GiB`，`B=32` 立刻暴涨 8 倍到 `24.0 GiB` 撑爆显存。
