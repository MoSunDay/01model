# 第 06 课 · 零黑盒手搓因果自注意力（Causal Attention）与 RoPE 位置编码

> **所属阶段**：L1 · 文本怎么进模型与手搓极简 GPT
> **课堂学习笔记（Q&A）**：[06_qa.md](../qa/06_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 用 `4 × 4` 黑胶带表彻底看穿 **Causal Mask**；② 用 `30°` 旋转木马小数字算懂 **RoPE 旋转位置编码**；③ 零黑盒手写 **QK-RMSNorm + RoPE + 多头因果注意力**，并通过「未来 Token 严禁泄漏」黄金单测。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Q / K / V（查询/键/值）** | 图书馆查书分工：Q = 搜索框提问词，K = 书脊检索标签，V = 翻开书看到的真正语义内容（分别由 `x @ wq/wk/wv` 生成） |
| **Self-Attention（自注意力）** | 句子里的每个词拿自己的 Q 去碰前面所有词的 K 算默契分，再按百分比把对应的 V 混合起来吸收上下文 |
| **Causal Mask（因果掩码）** | 贴在考卷右上角的防偷看黑胶带：把未来词的打分强置 `-∞`（Softmax 后概率严格为 `0%`） |
| **MHA（多头注意力）** | Multi-Head Attention：把大向量拆成 `H` 个平行小头，同时从语法、指代、逻辑等多个视角各自查信息 |
| **RoPE（旋转位置编码）** | Rotary Position Embedding：按座位号把 Q/K 二维指针旋转不同角度，靠夹角差天然感知两词相距几步 |
| **QK-Norm** | 算 `Q @ K.T` 打分前先给 Q 和 K 各自过一遍 RMSNorm 智能稳压器，防止权重发福把 Softmax 炸成 NaN |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C6["第06课: 因果自注意力与 RoPE"]

    C6 --> INT["直觉: 图书馆动态软检索"]
    INT --> I1["Query Q: 我当前想查什么信息"]
    INT --> I2["Key K: 历史上每个字贴的索引标签"]
    INT --> I3["Value V: 历史上每个字真正携带的内容"]
    INT --> I4["多头 Multi-Head: H个并行视角 (语法/指代/数字)"]

    C6 --> ROPE["RoPE 旋转位置编码"]
    ROPE --> R1["旋转木马直觉: 夹角只依赖相对距离 m-n"]
    ROPE --> R2["只旋转 Q 和 K, 绝不旋转 V"]
    ROPE --> R3["秒针/分针/时针不同转速防绕圈撞车"]
    ROPE --> R4["支持 pos_offset 参数, 天然衔接 L5 KV-Cache"]

    C6 --> MATH["缩放点积与稳定细节"]
    MATH --> M1["QK-RMSNorm: 自动稳压防分数爆炸"]
    MATH --> M2["除以 sqrt(Dh): 防止 Dh 维点积方差放大"]
    MATH --> M3["上三角置 -inf: Softmax 后未来权重严格为 0%"]

    C6 --> TEST["两道必过黄金验证"]
    TEST --> T1["未来零泄漏: 篡改后半句, 前半句输出差 == 0.0"]
    TEST --> T2["RoPE相对不变: (5,2) 与 (23,20) 点积差 < 1e-5"]
```

---

## 二、拿画格子 + 小数字彻底看穿 4 个核心部件（绝不发虚！）

### 1. Causal Mask（因果掩码）= 贴在 `4 × 4` 考卷右上角的“防偷看黑胶带”
训练句子 **`我 爱 吃 瓜`**（座位 `0, 1, 2, 3`）时，4 个字会**同时塞进 GPU** 考 4 道预测题（看“我”猜“爱”，看“我爱”猜“吃”…）。如果不遮挡，“我(0)”往右边一瞟就看见答案“爱(1)”——**把所有 `列号 > 行号`（未来词）填成 `-∞`**：

| 当前站着（Q） \ 去看谁（K） | 我 (0) | 爱 (1) | 吃 (2) | 瓜 (3) | $\xrightarrow{\text{Softmax}\,(e^{-\infty}=0)}$ | 我 (0) | 爱 (1) | 吃 (2) | 瓜 (3) |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| **我 (0)** | 2.0 | ⬛ `-∞` | ⬛ `-∞` | ⬛ `-∞` | | **100%** | `0%` | `0%` | `0%` |
| **爱 (1)** | 1.5 | 3.0 | ⬛ `-∞` | ⬛ `-∞` | | **18%** | **82%** | `0%` | `0%` |
| **吃 (2)** | 0.8 | 2.1 | 4.0 | ⬛ `-∞` | | **3%** | **13%** | **84%** | `0%` |
| **瓜 (3)** | 0.5 | 1.0 | 3.5 | 4.5 | | **1%** | **2%** | **26%** | **71%** |

> ⚠️ **必须填 `-∞` 而不是 `0`**（因为 $e^0 = 1$ 照样分权重泄题！）；且掩码从 **`diagonal=1`** 开始，绝不能把对角线“自己看自己”遮掉，否则第 0 个字全行 `-∞` 直接炸 `NaN`！

### 2. RoPE（旋转位置编码）= “旋转木马上的机械表盘”
把向量的每两个相邻数字 `(x_even, x_odd)` 当成一根二维小箭头。规定每往后走 1 个字逆时针转 **`30°`**（坐 `m` 号位转 `m × 30°`）：
* **句首场景**：`小红`(K) 在 **2 号位**（转 `60°`），`她`(Q) 在 **5 号位**（转 `150°`），相隔 3 步 $\rightarrow$ 夹角 `150° - 60° = ` **`90°`**；
* **后移 18 字**：`小红`(K) 在 **20 号位**（转 `600°`），`她`(Q) 在 **23 号位**（转 `690°`），依然相隔 3 步 $\rightarrow$ 夹角 `690° - 600° = ` **`90°`**（点积分毫不差！）。
* **多转速指针（秒针 + 分针 + 时针）**：前几对维度转得飞快（秒针，分辨紧挨的 1~2 字），后几对维度转得极慢（时针，分辨 500 字以前的伏笔），防止转满 360° 撞车！
* **绝对铁律：只旋 `Q` 和 `K`，绝不旋 `V`！**（`Q/K` 用来按距离找人，转完相乘就抵消了；若把 `V` 也转了，第 2 字和第 8 字的“苹果”相差 180° 反向，一加权平均直接互相抵消归零！）

### 3. 为什么分多头不能直接 `view(B, H, T, Dh)`？拿 `[猫, 狗]` 看内存！
设 `B=1, T=2(猫/狗), D=4, H=2, Dh=2`，刚算完 `q` 内存平铺着 8 个数：`[猫a, 猫b, 猫c, 猫d, 狗a, 狗b, 狗c, 狗d]`：
* ✅ **先 `view(1, T=2, H=2, Dh=2)` 再 `transpose(1, 2)`**：头 0 拿到 `[[猫a, 猫b], [狗a, 狗b]]`，头 1 拿到 `[[猫c, 猫d], [狗c, 狗d]]`（各看全句不同视角！）；
* ❌ **直接偷懒 `view(1, H=2, T=2, Dh=2)`**：按内存硬切两刀，头 0 全是猫 `[[猫a, 猫b], [猫c, 猫d]]`，头 1 全是狗——彻底串台报废！

### 4. `/ √Dh` 与 `QK-Norm` 双保险
当 `Dh = 64` 时，64 对随机乘积相加会让标准差放大 $\sqrt{64} = 8$ 倍，不除以 8 会把 Softmax 推到 `99.999% / 0%` 梯度死锁；而深层训练权重会“发福”飙到 `50`，光靠固定除以 8 仍会炸 `Inf`，所以现代大模型（Qwen3 / Gemma-2）再加一道 **`QK-Norm` 自动稳压器**，算点积前把 Q 和 K 强行压回标准身材！

---

## 三、张量形状逐步追踪表（每一步都不能糊涂！）

| 步骤 | 算子 | 形状变化 | 关键细节 |
|---|---|---|---|
| 1 | 融合投影 `x @ w_qkv` | `[B, T, D] → [B, T, 3D]` | 一次大矩阵乘比三次小投影快 25%+ |
| 2 | 拆 Q/K/V 与分头 | `[B, T, 3D] → 3 × [B, H, T, Dh]` | 先 `view(B, T, H, Dh)` 再 `transpose(1, 2)` |
| 3 | QK-RMSNorm | `[B, H, T, Dh]` 不变 | 分别对 `q, k` 最后一维稳压，防分数爆炸 |
| 4 | RoPE 旋转 | `[B, H, T, Dh]` 不变 | **只旋 `q, k`，不动 `v`**；切片 `[pos_offset : pos_offset + T]` |
| 5 | 因果缩放点积 | `q @ k.T → [B, H, T, T]` | 除以 `√Dh`，上三角 `diagonal=1` 填 `-inf`，再 `softmax` |
| 6 | 汇聚与多头拼接 | `attn @ v → [B, H, T, Dh] → [B, T, D]` | `transpose(1, 2).contiguous().view(B, T, D)` 再乘总管 `w_o` |

---

## 四、完整纯函数实现代码（`zero2hero/l1_attention_rope.py` 核心骨架，0 `class`）

```python
import torch


def rms_norm_last(x, weight, eps=1e-6):
    """沿最后一维执行 RMSNorm（无均值中心化、无 bias）。"""
    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return x * inv_rms * weight


def precompute_rope_tables(max_seq_len, head_dim, base=10000.0, device="cpu", dtype=torch.float32):
    """预计算 RoPE 的 cos/sin 查找表，形状 [max_seq_len, head_dim // 2]。"""
    assert head_dim % 2 == 0, "head_dim must be even for RoPE"
    half = head_dim // 2
    inv_freq = 1.0 / (float(base) ** (torch.arange(0, half, device=device, dtype=torch.float32) / float(half)))
    pos = torch.arange(0, max_seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)  # [max_seq_len, half]
    return torch.cos(angles).to(dtype), torch.sin(angles).to(dtype)


def apply_rope(x, cos_table, sin_table, pos_offset=0):
    """对 [B, H, T, Dh] 张量施加二维旋转位置编码（支持 pos_offset 增量推理）。"""
    t = x.shape[2]
    cos = cos_table[pos_offset : pos_offset + t].view(1, 1, t, -1)
    sin = sin_table[pos_offset : pos_offset + t].view(1, 1, t, -1)
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


def causal_multihead_attention(x, attn_params, n_heads, cos_table, sin_table, use_causal_mask=True):
    """零黑盒纯函数多头因果自注意力（含 QK-RMSNorm + RoPE + 因果掩码）。"""
    b, t, d = x.shape
    dh = d // int(n_heads)
    q, k, v = (x @ attn_params["w_qkv"]).chunk(3, dim=-1)

    q = q.view(b, t, n_heads, dh).transpose(1, 2)  # [B, H, T, Dh]
    k = k.view(b, t, n_heads, dh).transpose(1, 2)
    v = v.view(b, t, n_heads, dh).transpose(1, 2)

    q = apply_rope(rms_norm_last(q, attn_params["q_norm"]), cos_table, sin_table, pos_offset=0)
    k = apply_rope(rms_norm_last(k, attn_params["k_norm"]), cos_table, sin_table, pos_offset=0)

    scores = (q @ k.transpose(-2, -1)) * (dh ** -0.5)  # [B, H, T, T]
    if use_causal_mask:
        mask = torch.triu(torch.ones((t, t), device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    attn_probs = torch.softmax(scores.to(torch.float32), dim=-1).to(x.dtype)
    ctx = (attn_probs @ v).transpose(1, 2).contiguous().view(b, t, d)
    return ctx @ attn_params["w_o"], attn_probs


def verify_zero_future_leakage(attn_params, n_heads, cos_t, sin_t, d_model, seq_len=8):
    """黄金单测：大幅篡改最后一位 Token，验证前 T-1 位输出变化严格 < 1e-7。"""
    x1 = torch.randn((2, seq_len, d_model))
    x2 = x1.clone()
    x2[:, -1, :] = x2[:, -1, :] + 100.0
    y1, _ = causal_multihead_attention(x1, attn_params, n_heads, cos_t, sin_t, use_causal_mask=True)
    y2, _ = causal_multihead_attention(x2, attn_params, n_heads, cos_t, sin_t, use_causal_mask=True)
    max_diff = float((y1[:, :-1, :] - y2[:, :-1, :]).abs().max().item())
    assert max_diff < 1e-7, "Future token leaked! max_diff=%g" % max_diff
    return max_diff
```

---

## 五、常见踩坑与排雷表

| 致命 Bug | 后果 | 正确写法 |
|---|---|---|
| 分头直接 `q.view(b, n_heads, t, dh)` | 把不同字横向切碎串台，完全学不会上下文 | **必须**先 `view(b, t, n_heads, dh)` 再 `transpose(1, 2)` |
| 拼接时漏写 `.contiguous()` | `transpose` 零拷贝不连续，`view` 直接报 stride 错误 | `.transpose(1, 2).contiguous().view(b, t, d)` |
| 在 FP16 下直接 `softmax(scores)` | 大分数 `exp` 易上溢变 `NaN` | `softmax` 内部升到 `float32` 再转回 `x.dtype` |
| 掩码写错 `diagonal=0` 或填 `0` 而非 `-inf` | `diagonal=0` 让第 0 字炸 `NaN`；填 `0` 则 $e^0=1$ 照样泄题 | 必须 `diagonal=1` 且填 **`float("-inf")`** |
| 误对 `v` 调用 `apply_rope` | 相同词在不同位置方向反转抵消，语义崩溃 | RoPE **只旋 `q` 和 `k`**，绝不动 `v` |

---

## 六、本课自测题
1. **形状题**：`B=4, T=16, D=256, H=8`，那么单头维度 `Dh`、注意力权重 `attn_probs` 和输出投影 `w_o` 的形状分别是多少？
   - *参考要点*：`Dh = 32`、`attn_probs: [4, 8, 16, 16]`、`w_o: [256, 256]`。
2. **排错题**：为什么 `verify_zero_future_leakage` 一旦把 `use_causal_mask` 改为 `False` 就会立刻报错失败？
   - *参考要点*：关闭因果掩码后，位置 `0..T-2` 对最后一位 `T-1` 分到了非零权重，篡改 `x[:, -1, :]` 会直接污染所有历史位置输出。
3. **几何题**：RoPE 为什么只需预计算一次 `cos/sin` 表，并能无缝支持 L5 的增量 KV-Cache 解码？
   - *参考要点*：`cos/sin` 只依赖座位号与固定转速，与文字内容无关；增量解码第 `t` 步只需传入 `pos_offset = t` 切片取出对应角度即可。
