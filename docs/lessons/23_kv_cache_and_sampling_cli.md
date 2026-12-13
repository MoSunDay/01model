# 第 23 课 · 极简推理运行时：手写 KV-Cache 增量解码与采样控制台

> **所属阶段**：L5 · 系统算账、量化导出与毕业实战部署
> **课堂学习笔记（Q&A）**：[23_qa.md](../qa/23_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 彻底看懂大模型推理两大阶段 **Prefill（首字延迟 TTFT）vs Decode（逐字吞吐 TPOT）**；② 零黑盒手写纯函数 **KV-Cache 增量注意力**（精准绕开 `RoPE pos_offset` 偏移陷阱 + 支持多轮续写掩码 + `< 1e-4` 无 Cache 黄金对拍）；③ 写出精确顺序的采样三件套（`Temperature → Top-K → Top-P`）与 **中文多字节 UTF-8 流式防乱码缓冲器**。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Prefill & TTFT** | Prefill（预填充）：并行一次性吃进整段 Prompt（算力密集），决定用户看到第 1 个字的等待时间（TTFT） |
| **Decode & TPOT** | Decode（解码）：每次只算 1 个新字（显存带宽密集），决定后续流畅吐字速度（TPOT / tok/s） |
| **KV-Cache & `pos_offset`** | 把历史 K/V 缓存复用避免重算整篇；Decode 时 RoPE 必须传当前绝对位置偏移 `pos_offset`，否则秒吐乱码 |
| **Temp / Top-K / Top-P** | 采样三道阀门：温度控尖锐/发散、Top-K 留前 K 词、Top-P 留累计概率前 P 的核词（必须保第 1 词防全砍 NaN） |
| **UTF-8 流式字节缓冲** | 1 个中文占 3 个 UTF-8 字节，流式生成时暂存末尾未闭合的 1–2 个残余字节，防止终端蹦出乱码 `` |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C23["第23课: KV-Cache 与极简推理台"]

    C23 --> STAGE["推理两大阶段"]
    STAGE --> S1["Prefill: 并行吃整段 Prompt -> 算力密集 -> 决定首字延迟 TTFT"]
    STAGE --> S2["Decode: 每次仅进 1 个新 Token -> 带宽密集 -> 决定吐字速度 tok/s"]

    C23 --> KV["KV-Cache 纯函数核心细节"]
    KV --> KV1["历史 K/V 永不变化: 每层返回新元组 (k_all, v_all)"]
    KV --> KV2["致命坑: RoPE 必须传绝对偏移 pos_offset = cached_len"]
    KV --> KV3["通用掩码: q_pos >= k_pos 自动兼容首轮/多轮 Prefill 与单步 Decode"]

    C23 --> SAMP["采样三件套 (顺序不可乱)"]
    SAMP --> SM1["1. Temperature 缩放 (<=0 走贪心 argmax)"]
    SAMP --> SM2["2. Top-K 保留最高 K 个候选"]
    SAMP --> SM3["3. Top-P 核采样 (务必右移 1 位保住第 1 词防全砍 NaN)"]

    C23 --> CLI["终端流式输出与黄金验收"]
    CLI --> CL1["UTF-8 增量字节缓冲: 防止中文 3 字节被 BPE 截断印出乱码"]
    CLI --> CL2["黄金对拍: 32 步贪心 ID 100% 一致且 max_logit_diff < 1e-4"]
```

---

## 二、直观追踪：Prefill 与 Decode 的张量形状如何接力？

设 `B=1, H=4, Dh=64`，用户 Prompt 长度 `Tp = 16`：
1. **无 Cache 暴力推理**：吐第 17、18、...、116 个字时，每次都把前缀整串塞回模型重算，总矩阵乘次数按 $O(T^2)$ 暴涨；
2. **Prefill（第 0 步）**：一次输入 `[1, 16]`，`pos_offset = 0` → RoPE 作用在位置 `0..15` → 算出 `K, V: [1, 4, 16, 64]` 存入 `past_kv` → 取末位 Logits 采出新词 `tok_16`；
3. **Decode（第 1 步）**：**只输入 `[1, 1]`（即 `[tok_16]`）**！
   - 从 `past_kv` 读出 `pos_offset = k_past.shape[2] = 16`，把 `q_new, k_new` 旋转到**绝对位置 16**（忘加偏移就会当成位置 0，立刻吐乱码！）；
   - 拼接 `k_all = cat([k_past, k_new], dim=2)` → `[1, 4, 17, 64]`；
   - 计算 `q_new @ k_all^T` → 形状仅 `[1, 4, 1, 17]`！每步计算量从 $O(T)$ 线性重算历史大幅瘦身为仅算 1 个新词，提速 **3× ~ 10×**！

---

## 三、完整纯函数「KV-Cache 注意力 + 采样三件套 + UTF-8 流式缓冲 + 黄金对拍」（`zero2hero/l5_kv_runtime.py`，0 `class`）

```python
import math
import torch
import torch.nn.functional as F


def apply_rope_with_offset(x, cos_tab, sin_tab, pos_offset):
    """对 [B, H, T_new, Dh] 施加带绝对起始偏移 pos_offset 的 RoPE 旋转编码。"""
    t_new = x.shape[2]
    cos = cos_tab[pos_offset : pos_offset + t_new].unsqueeze(0).unsqueeze(0)
    sin = sin_tab[pos_offset : pos_offset + t_new].unsqueeze(0).unsqueeze(0)
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


def causal_attn_kv_cache(x, attn_p, cos_tab, sin_tab, n_heads, past_kv=None):
    """纯函数多头注意力：不原地修改 past_kv，同时支持首轮/多轮 Prefill 与单步 Decode。"""
    bsz, t_new, d_model = x.shape
    head_dim = d_model // n_heads
    q = (x @ attn_p["wq"]).view(bsz, t_new, n_heads, head_dim).transpose(1, 2)
    k = (x @ attn_p["wk"]).view(bsz, t_new, n_heads, head_dim).transpose(1, 2)
    v = (x @ attn_p["wv"]).view(bsz, t_new, n_heads, head_dim).transpose(1, 2)

    pos_offset = 0 if past_kv is None else int(past_kv[0].shape[2])
    q = apply_rope_with_offset(q, cos_tab, sin_tab, pos_offset)
    k = apply_rope_with_offset(k, cos_tab, sin_tab, pos_offset)

    if past_kv is not None:
        k = torch.cat((past_kv[0], k), dim=2)
        v = torch.cat((past_kv[1], v), dim=2)

    t_total = k.shape[2]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(float(head_dim))
    if t_new > 1:
        # 矩形因果掩码：同时正确覆盖首轮 Prefill (pos_offset=0) 与多轮续写 Prefill (pos_offset>0)
        q_pos = torch.arange(pos_offset, pos_offset + t_new, device=x.device).unsqueeze(1)
        k_pos = torch.arange(t_total, device=x.device).unsqueeze(0)
        scores = scores.masked_fill(k_pos > q_pos, float("-inf"))

    probs = F.softmax(scores, dim=-1)
    out = (probs @ v).transpose(1, 2).contiguous().view(bsz, t_new, d_model) @ attn_p["wo"]
    return out, (k, v)


def sample_next_token(logits_1d, temperature=0.8, top_k=40, top_p=0.9, generator=None):
    """精确顺序采样：Temperature -> Top-K -> Top-P（强制保留第 1 候选防全砍 NaN）。"""
    if float(temperature) <= 1e-5:
        return int(torch.argmax(logits_1d).item())

    scaled = logits_1d.to(torch.float32) / float(temperature)
    if top_k is not None and 0 < int(top_k) < scaled.numel():
        kth = torch.topk(scaled, int(top_k)).values[-1]
        scaled = scaled.masked_fill(scaled < kth, float("-inf"))

    if top_p is not None and 0.0 < float(top_p) < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        # 右移 1 位：确保概率最高的第 1 个词永远不会被剔除！
        remove = cum_probs > float(top_p)
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        scaled = scaled.clone()
        scaled[sorted_idx[remove]] = float("-inf")

    probs = F.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


def flush_utf8_stream(pending_bytes, new_bytes):
    """纯函数 UTF-8 流式字节缓冲：防止中文 3 字节被 Byte-BPE 拆成半截导致终端印出乱码。"""
    buf = pending_bytes + new_bytes
    for cut in range(0, min(4, len(buf) + 1)):
        prefix = buf[: len(buf) - cut]
        try:
            return prefix.decode("utf-8"), buf[len(buf) - cut :]
        except UnicodeDecodeError:
            continue
    return "", buf


def verify_kv_cache_parity(full_logits_fn, cached_step_fn, prompt_ids, n_steps=32, atol=1e-4):
    """黄金单测：校验 KV-Cache 增量解码与无 Cache 全量重算 32 步贪心逐位一致且误差 < 1e-4。"""
    seq_full = list(prompt_ids)
    seq_cache = list(prompt_ids)
    kv_state = None
    max_diff = 0.0

    with torch.no_grad():
        for step in range(int(n_steps)):
            logits_full = full_logits_fn(seq_full)[-1]
            inp = seq_cache if step == 0 else [seq_cache[-1]]
            logits_cache, kv_state = cached_step_fn(inp, kv_state)
            logits_cache = logits_cache[-1]

            diff = float((logits_full - logits_cache).abs().max().item())
            max_diff = max(max_diff, diff)
            id_full = int(torch.argmax(logits_full).item())
            id_cache = int(torch.argmax(logits_cache).item())
            if id_full != id_cache or diff >= float(atol):
                raise AssertionError("KV parity fail at step %d: %d!=%d diff=%.2e" % (step, id_full, id_cache, diff))
            seq_full.append(id_full)
            seq_cache.append(id_cache)
    return {"steps": int(n_steps), "max_logit_diff": max_diff, "passed": True}
```

---

## 四、无 Cache vs KV-Cache 实测性能预期对照表（生成 256 Tokens）

| 推理模式 | 首字延迟（TTFT） | 生成 256 字总耗时 | 单字吞吐（tok/s） | 与全量重算最大 Logit 误差 |
|---|---:|---:|---:|---:|
| 无 Cache 全量重算 | `12 ms` | `~2100 ms` | `~122 tok/s` | `0.0`（基准） |
| **手写纯函数 KV-Cache** | `12 ms` | **`~420 ms`（5× 提速！）** | **`~610 tok/s`** | **`< 1e-5`（完全一致）** |

---

## 五、常见踩坑与排雷表

| 常见坑 | 表现症状 | 根因与修复手段 |
|---|---|---|
| Decode 时忘传 `pos_offset`（始终用 `0`） | 第 1 个字正常，从第 2 个字开始胡言乱语 | 必须取 `pos_offset = past_kv[0].shape[2]` 传入 RoPE |
| Top-P 未做右移保护第 1 候选 | 置信度 > 0.9 时整个词表全被置 `-inf`，`multinomial` 报 NaN 崩溃 | 务必令 `remove[1:] = remove[:-1]; remove[0] = False` |
| 多轮对话继续 Prefill 用了方阵掩码 | 第 2 轮提问时模型把历史轮次或未来词遮错 | 用通用矩形掩码 `k_pos > q_pos`（`q_pos` 从 `pos_offset` 起算） |
| 终端流式直接 `.decode("utf-8", errors="replace")` | 中文回答隔三差五冒出 `` 替换符 | 用 `flush_utf8_stream` 暂存尾部未闭合的 1~3 个不完整字节 |
| 生成长度超过 `max_seq_len` 未截断 | `cos_tab[pos_offset:]` 切片越界直接崩程序 | 解码循环前加边界守卫 `pos_offset + t_new <= max_seq_len` |

---

## 六、本课自测题

1. **性能题**：为什么生产环境常说 Prefill 阶段是「算力密集（Compute-Bound）」，而 Decode 阶段（`B=1`）是「显存带宽密集（Memory-Bandwidth-Bound）」？
   - *参考要点*：Prefill 一次性做大矩阵乘 `[Tp, D] @ [D, D]`，权重读一次复用 `Tp` 次，算术强度极高；Decode 每次只算 `[1, D] @ [D, D]`，每搬运整份权重与整份 KV-Cache 只算出 1 个词，GPU 算力大部分时间在等显存搬运！
2. **代码题**：在 `causal_attn_kv_cache` 中，为什么 `t_new == 1` 时可以完全跳过因果掩码？
   - *参考要点*：单步 Decode 的唯一查询位于当前序列的最后一个绝对位置 `t_total - 1`，所有已缓存的历史键下标 `0..t_total-1` 均 `<= q_pos`，没有“未来词”需要屏蔽。
3. **调参题**：如果你在终端聊天台把参数设为 `temperature=0.0, top_k=1, top_p=0.5`，与 `temperature=1.2, top_k=50, top_p=0.95` 相比，模型回答风格会有什么直观差异？
   - *参考要点*：前者退化为确定性贪心解码，回答稳定一致、最适合代码与数学验算；后者保留更宽的尾部概率分布，发散度与创意更高，但幻觉与语法跑偏概率也随之上升。

> **生产推理框架衔接**：想看本课手写的 Python KV-Cache 与采样器，如何一步步演进成支持 **PagedAttention（16 tok/页）、CUDA Graph（-99.1% 发射）、Adaptive MTP 投机解码（237 tok/s）与 Continuous Batching** 的生产级 Zig + CUDA 引擎？请直接衔接阅读 [第七课（L6）· 训练交接给 ORLM 生产推理框架](../07_L6_orlm_inference_engine.md)！
