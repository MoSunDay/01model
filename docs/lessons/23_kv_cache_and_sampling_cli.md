# 第 23 课 · 极简推理运行时：手写 KV-Cache 增量解码与采样控制台

> **所属阶段**：L5 · 系统算账、量化导出与毕业实战部署
> **课堂学习笔记（Q&A）**：[23_qa.md](../qa/23_qa.md)（含「多轮续写 `3×7` 矩形因果掩码图解」「为何采样顺序必须 `Temperature → Top-K → Top-P` 不能反过来」手算）
> **学完你能带走**：① 用「写 100 字做 `5,050` 次 vs `100` 次投影」的小学算账看透 **KV-Cache 增量加速**，以及 **Prefill（首字延迟）vs Decode（吐字速度）** 的本质差别；② 逐项手算 **Temperature / Top-K / Top-P（右移保老大）** 与 **中文 3 字节 UTF-8 防乱码**；③ 跑通纯函数 `l5_kv_runtime.py`，拿下 **32 步贪心逐字一致（`max_logit_diff = 6.26e-7`）** 与实测 **`2.132×`** 加速！

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Prefill & TTFT** | Prefill（预填充）：一次性并行吃掉整段提问（吃算力），决定用户等多久才蹦出第 1 个字（TTFT） |
| **Decode & TPOT** | Decode（逐字解码）：每步只吐 1 个新字（卡显存带宽），决定后续打字机一样吐字快不快（tok/s） |
| **KV-Cache & `pos_offset`** | 把历史算过的 K/V 存起来复用，不重复算旧字；Decode 时 RoPE 必须传绝对位置偏移 `pos_offset`，否则秒吐乱码 |
| **Temp / Top-K / Top-P** | 采样三道阀门：温度控“稳重/发散”、Top-K 只留前 K 词、Top-P 只留累计概率前 P 的核心词 |
| **UTF-8 流式字节缓冲** | 1 个中文占 3 字节，BPE 常拆成半截吐出；缓冲末尾未拼齐的 1–3 字节，防止终端蹦出 `` 乱码 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C23["第23课: KV-Cache 与采样控制台"]

    C23 --> WHY["KV-Cache 省了多少重复活"]
    WHY --> W1["无 Cache 写 100字: 1+2+...+100 = 5050 次投影"]
    WHY --> W2["有 KV-Cache 写 100字: 历史复用, 仅算 100 次 (少 50x!)"]

    C23 --> KV["纯函数 KV-Cache 两大命门"]
    KV --> K1["RoPE 绝对偏移 pos_offset = cached_len (忘传即吐乱码)"]
    KV --> K2["矩形因果掩码 k_pos > q_pos (无缝兼容首轮与多轮 Prefill)"]

    C23 --> SAMP["采样三道阀门 (顺序不可乱)"]
    SAMP --> S1["1. Temperature 温度缩放 (<=0 走确定性贪心)"]
    SAMP --> S2["2. Top-K 砍掉低分长尾词"]
    SAMP --> S3["3. Top-P 核采样 (必须右移 1 位保住第 1 词防 NaN)"]

    C23 --> VER["实测对拍与工程桥接"]
    VER --> V1["32步贪心 100% 一致 (误差 6.26e-7), 算力实测 2.132x 加速"]
    VER --> V2["Python 小模型卡在 CUDA 发射 -> L6 ORLM 用 CUDA Graph 破局"]
```

---

## 二、掰开算透：三笔核心数字手算

### 1. 为什么无 KV-Cache 会慢到发疯？（写 100 字的高斯求和账）

假设模型已经读完 Prompt，现在要一口气续写 **`100` 个新字**：
- **无 Cache 暴力重算**：吐第 1 个字算 `1` 个字的 QKV；吐第 2 个字把前 `2` 个字全重算一遍……吐第 100 个字把 `100` 个字又全重算一遍 → 总计做 **`1 + 2 + 3 + ... + 100 = 5,050` 次**投影！（如果续写 1,000 字，更是 **`500,500` 次**！）
- **有了 KV-Cache**：由于因果掩码规定“旧字永远看不到后面的新字”，第 1~16 个字算出的 `K, V` 之后**一辈子都不会变**！把它们存在 `past_kv` 里，以后每步只塞进 **`[1, 1]`** 这 1 个新字：
  1. 读出已缓存长度 `pos_offset = past_kv[0].shape[2]`（例如 `16`），把新字的 `q, k` 旋到**绝对位置 `16`**（忘加偏移就会旋到位置 `0`，跟开篇第 1 个字撞车，立刻吐乱码！）；
  2. 把新 `k, v` 拼到历史末尾 `cat([k_past, k_new], dim=2)` → `[1, H, 17, Dh]`；
  3. 算 `q_new @ k_all^T`（大小仅 `[1, H, 1, 17]`）→ 写完 100 字总共只需 **`100` 次**投影（少干 **`50 倍`**重复活！）！

### 2. 手算采样三件套（`Temperature → Top-K → Top-P`）：数字怎么一步步变？（顺序不可颠倒，反例见 [23_qa.md](../qa/23_qa.md)）

假设当前只剩 4 个候选词，模型打出的原始 Logits 是 **`[猫=4.0, 狗=3.0, 鱼=1.0, 砖头=0.0]`**：

| 阀门与参数 | 变化后的 Logits / 概率分布 | 大白话效果 |
|---|---|---|
| **① `T = 0.5`（低温稳重）** | Logits ÷ 0.5 = `[8.0, 6.0, 2.0, 0.0]` → 概率 **`[88%, 12%, 0.2%, 0.0%]`** | 强者恒强，几乎死咬“猫”（写代码/数学首选） |
| **① `T = 1.0`（原味）** | Logits 保持 `[4.0, 3.0, 1.0, 0.0]` → 概率 **`[70%, 26%, 3.5%, 1.3%]`** | 忠实按模型原始把握度抽签 |
| **① `T = 2.0`（高温发散）** | Logits ÷ 2.0 = `[2.0, 1.5, 0.5, 0.0]` → 概率 **`[49%, 30%, 11%, 7%]`** | 概率被拉平，连“砖头”都有 7% 机会冒头 |
| **② `Top-K = 3`** | 把第 4 名 `砖头` 设为 `-inf`（归 `0%`） | 一刀切掉离谱长尾废词 |
| **③ `Top-P = 0.90`（在 `T=1.0` 下）** | 累计概率：`猫(70%) → 猫+狗(96%) → +鱼(99.5%)` → 留 **`猫 + 狗`**，砍 `鱼` | 动态只留加起来够 90% 的核心候选 |

> **为什么 Top-P 代码必须写“右移 1 位保老大”？** 假如在 `T = 0.5` 时第 1 名“猫”一个人概率就达到 **`95% > 90%`**！如果傻傻写 `remove = (cum_probs > 0.90)`，连第 1 名“猫”都会被砍成 `-inf`，所有词概率全变 `0`，下一行 `torch.multinomial` 当场报 **`NaN` 崩溃**！把 `remove` 右移 1 位且强制 `remove[0] = False`，就能保证第 1 名永远活着！

### 3. 中文 UTF-8 流式防乱码手算

一个汉字 `"中"` 的 UTF-8 编码占 **3 个字节** `b"\xe4\xb8\xad"`。Byte-BPE 经常第 1 步先生成 `b"\xe4\xb8"`（半个字！），第 2 步才生成 `b"\xad"`。如果立刻 `.decode("utf-8", errors="replace")`，终端就会印出乱码 ``；用 `flush_utf8_stream` 把尾部解不开的 `1~3` 字节留在 `pending_bytes`，等下一字节凑齐 `3` 字节再一起印出完整的 `"中"`！

---

## 三、完整纯函数实现（`zero2hero/l5_kv_runtime.py`，0 `class`）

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
    """精确顺序采样：Temperature -> Top-K -> Top-P（强制右移 1 位保住第 1 候选防全砍 NaN）。"""
    if float(temperature) <= 1e-5:
        return int(torch.argmax(logits_1d).item())

    scaled = logits_1d.to(torch.float32) / float(temperature)
    if top_k is not None and 0 < int(top_k) < scaled.numel():
        kth = torch.topk(scaled, int(top_k)).values[-1]
        scaled = scaled.masked_fill(scaled < kth, float("-inf"))

    if top_p is not None and 0.0 < float(top_p) < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum_probs > float(top_p)
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        scaled = scaled.clone()
        scaled[sorted_idx[remove]] = float("-inf")

    probs = F.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


def flush_utf8_stream(pending_bytes, new_bytes):
    """纯函数 UTF-8 流式字节缓冲：暂存末尾未闭合的 1~3 字节，彻底告别中文 `` 乱码。"""
    buf = pending_bytes + new_bytes
    for cut in range(0, min(4, len(buf) + 1)):
        prefix = buf[: len(buf) - cut]
        try:
            return prefix.decode("utf-8"), buf[len(buf) - cut :]
        except UnicodeDecodeError:
            continue
    return "", buf


def verify_kv_cache_parity(full_logits_fn, cached_step_fn, prompt_ids, n_steps=32, atol=1e-4):
    """黄金单测：校验 KV-Cache 与无 Cache 全量重算 32 步贪心逐位一致且误差 < 1e-4。"""
    seq_full, seq_cache, kv_state, max_diff = list(prompt_ids), list(prompt_ids), None, 0.0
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

## 四、实操对照：真实对拍与性能体检单（`out/l5_23_kv_runtime_report.json`）

运行 `python3 -m zero2hero.l5_kv_runtime --seed 42 --out out/l5_23_kv_runtime_report.json`，真实实测验收数据如下：

| 验收项 | 实测结果 | 门槛标准 | 工程真相解读 |
|---|---:|---:|---|
| 32 步贪心黄金对拍 | **`exact_match = true`**, 误差 **`6.26e-7`** | `< 1e-4` | 小数点后第 7 位才差 6，数学完全等价！ |
| 64 步算力基准（CPU） | 无 Cache `486.40 ms` → KV-Cache **`228.19 ms`** | `> 1.5×` | 实测 **`2.132×` 提速（`280.5 tok/s`）**，越长提速越狠 |
| 64 步极小模型 Python-GPU 参考 | 无 Cache `1833.45 ms` → KV-Cache `1665.77 ms` | 诊断对照 | **揭露真相**：Python 循环发射上千个微小 CUDA Kernel 耗时远超计算本身！ |
| UTF-8 流式缓冲 + Top-P 保老大 | **`utf8_streaming_ok = true`**, **`top_p_keep_first_ok = true`** | 双通过 | 中文流式无乱码，高置信度不崩溃 |

> **关键过渡**：看到表格第 3 行的 `1833 ms → 1665 ms` 了吗？这恰恰说明为什么生产上线**不能直接拿 Python `for` 循环跑推理**——小张量在 Python 里每次调算子都被 GPU 启动开销卡死，必须交棒给 **L6 `ORLM`（Zig + CUDA Graph 一次性录播整张计算图，砍掉 `99.1%` 发射开销）**！

---

## 五、常见踩坑与排雷表

| 常见坑 | 表现症状 | 根因与修复手段 |
|---|---|---|
| Decode 时忘传 `pos_offset`（始终填 `0`） | 第 1 个字正常，从第 2 个字开始胡言乱语 | 必须取 `pos_offset = past_kv[0].shape[2]` 传入 RoPE |
| Top-P 未做右移保护第 1 候选 | 模型很笃定时全词表被砍成 `-inf`，`multinomial` 报 NaN | 必须写 `remove[1:] = remove[:-1].clone(); remove[0] = False` |
| 多轮对话继续 Prefill 用了正方形下三角掩码 | 第 2 轮提问时模型把历史轮次或未来词遮歪 | 用通用矩形掩码 `k_pos > q_pos`（`3×7` 格子图解见 [23_qa.md](../qa/23_qa.md)） |
| 终端直接 `.decode("utf-8", errors="replace")` | 中文回答隔三差五冒出 `` 替换符 | 用 `flush_utf8_stream` 暂存尾部未闭合的 1~3 字节 |
| 生成长度超过 `max_seq_len` 未截断 | `cos_tab[pos_offset:]` 切片越界直接崩程序 | 循环前硬检查 `pos_offset + t_new <= max_seq_len` |

---

## 六、本课自测题

1. **性能题**：为什么常说 Prefill 是「吃算力（Compute-Bound）」，而单人 Decode（`B=1`）是「卡显存带宽（Memory-Bound）」？
   - *参考要点*：Prefill 一次算整段 `[Tp, D] @ [D, D]`，权重搬进 GPU 一次能给几百个词共用；单人 Decode 每次只算 `[1, D] @ [D, D]`，为了吐 1 个字也要把整份权重从显存搬一遍，GPU 算力大部分时间在“干等送货”。
2. **代码题**：在 `causal_attn_kv_cache` 中，为什么单步 Decode（`t_new == 1`）完全不需要加因果掩码？
   - *参考要点*：这唯一的新词站在整句话最末尾位置 `t_total - 1`，缓存里所有历史词位置 `0 .. t_total-1` 都在它前面，根本没有“未来词”需要遮挡。
3. **调参题**：用 `T=0.0` 与 `T=1.5, top_p=0.95` 分别回答“计算 `37 × 43`”和“写一首科幻诗”，各该选哪组？
   - *参考要点*：算术题选 `T=0.0`（确定性贪心，稳准不瞎猜）；写科幻诗选 `T=1.2~1.5, top_p=0.95`（给次高概率词更多出场机会，更有想象力）。

> **生产推理框架衔接**：想看本课手写的 Python KV-Cache 与采样器，如何演进成支持 **PagedAttention（16 tok/页）、CUDA Graph（-99.1% 发射）、Adaptive MTP 投机解码（237 tok/s）与 Continuous Batching** 的生产级 Zig + CUDA 引擎？请直接衔接阅读 [第七课（L6）· 训练交接给 ORLM 生产推理框架](../07_L6_orlm_inference_engine.md)！
