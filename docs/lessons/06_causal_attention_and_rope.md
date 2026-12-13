# 第 06 课 · 零黑盒手搓因果自注意力（Causal Attention）与 RoPE 位置编码

> **所属阶段**：L1 · 文本怎么进模型与手搓极简 GPT
> **课堂学习笔记（Q&A）**：[06_qa.md](../qa/06_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 用“图书馆检索”直觉彻底搞懂 `Q/K/V` 与多头分工；② 看懂每一行 `[B, T, D] → [B, H, T, Dh] → [B, H, T, T]` 张量变换；③ 零黑盒手写 **QK-RMSNorm + RoPE 旋转位置编码 + 因果掩码**，并通过「未来 Token 严禁泄漏」黄金单测。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Q / K / V（查询/键/值）** | 图书馆查书分工：Q = 搜索框提问词，K = 书脊检索标签，V = 翻开书看到的真正语义内容（分别由 `x @ wq/wk/wv` 生成） |
| **Self-Attention（自注意力）** | 句子里的每个词拿自己的 Q 去碰前面所有词的 K 算默契分，再按百分比把对应的 V 混合起来吸收上下文 |
| **Causal Mask（因果掩码）** | 防偷看未来挡板：处理第 `t` 个字时，把第 `t+1` 及之后未来词的匹配分强置 `-∞`（Softmax 后概率严格为 `0`） |
| **MHA（多头注意力）** | Multi-Head Attention：把大向量拆成 `H` 个平行小头，同时从语法、指代、情绪等多个视角各自查信息 |
| **RoPE（旋转位置编码）** | Rotary Position Embedding：按词的序号把 Q/K 向量旋转不同角度，靠夹角差天然感知两个词相距几步 |
| **QK-Norm** | 算 $Q \cdot K^T$ 打分前先给 Q 和 K 各自过一遍 RMSNorm 稳压器，防止点积飙爆把 Softmax 炸成 NaN |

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
    ROPE --> R1["为何不用绝对加法PE: 外推差且混入语义"]
    ROPE --> R2["只旋转 Q 和 K, 绝不旋转 V"]
    ROPE --> R3["2D复平面旋转: Q_m · K_n 只依赖相对距离 m-n"]
    ROPE --> R4["支持 pos_offset 参数, 天然衔接 L5 KV-Cache"]

    C6 --> MATH["缩放点积与稳定细节"]
    MATH --> M1["QK-RMSNorm: 抑制深层注意力分数爆炸"]
    MATH --> M2["除以 sqrt(Dh): 保持点积方差=1, 防Softmax饱和"]
    MATH --> M3["上三角置 -inf: Softmax 后未来权重严格为 0.0"]

    C6 --> TEST["两道必过黄金验证"]
    TEST --> T1["未来零泄漏: 篡改 T-1 位, 前 T-1 位输出差 < 1e-7"]
    TEST --> T2["与 PyTorch SDPA 对齐: 最大绝对误差 < 1e-5"]
```

---

## 二、直观理解：自注意力到底在算什么？

假设句子是：**“小明把苹果给了小红，因为 *她* 饿了。”**
当模型读到 **“她”** 时，需要回头搞清楚“她”指代谁：
1. **生成 `Q/K/V`**：每个位置的隐藏向量 $x_t \in \mathbb{R}^D$ 分别乘三个投影矩阵，变成 `Query`（提问：“谁是前面提到的女生？”）、`Key`（标签：“小红=女生，小明=男生，苹果=水果”）、`Value`（完整实体信息）；
2. **打分匹配**：用“她”的 `Q` 与前面所有字的 `K` 做点积，算出相关性分数；
3. **遮住未来（Causal Mask）**：读到第 3 个字时，绝不允许偷看第 4、5 个字——把上三角（`j > i`）分数强制设为 **`-inf`**，经过 `Softmax` 后 $e^{-\infty} = 0$，未来信息 100% 归零；
4. **加权汇聚**：用归一化后的注意力权重把历史 `V` 加权求和，再经输出矩阵 `W_o` 融合各个头的结果。

> **为什么一定要除以 $\sqrt{D_h}$？**
> 假设 $q, k \in \mathbb{R}^{D_h}$ 每个元素均值 0、方差 1 且独立，那么点积 $\sum_{i=1}^{D_h} q_i k_i$ 的方差等于 $D_h$（例如 $D_h = 64$ 时标准差高达 8）。直接送进 `Softmax`，最大分值会飙到 `0.9999`，其余全变 `0.0000`，梯度几乎归零！除以 $\sqrt{D_h}$ 后方差稳稳拉回 `1.0`。

---

## 三、RoPE（旋转位置编码）的精妙几何直觉

注意力点积本身是**无序的**（把句子打乱，不含位置信息时结果一样）。现代开源大模型（Llama / Qwen / DeepSeek）几乎全部抛弃老式绝对位置表，改用 **RoPE**：
- 把每个向量 $q \in \mathbb{R}^{D_h}$ 相邻两维看成一个二维平面点 $(x_{2i}, x_{2i+1})$；
- 对第 $m$ 个 Token，把它在每个二维子平面里逆时针旋转角度 $m \theta_i$（其中高频低维转得快、低频高维转得慢，$\theta_i = 10000^{-2i/D_h}$）：
  $$\begin{pmatrix} x_{2i}' \\ x_{2i+1}' \end{pmatrix} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}$$
- **几何奇迹**：把向量 $q$ 旋转 $m\theta$、把向量 $k$ 旋转 $n\theta$ 后，它们的内积夹角**只取决于相对距离 $(m - n)\theta$**！而且旋转不改变向量模长，天然稳定。

---

## 四、张量形状逐步追踪表（每一步都不能糊涂！）

| 步骤 | 算子 | 形状变化 | 关键细节 |
|---|---|---|---|
| 1 | 融合投影 `x @ w_qkv` | `[B, T, D] → [B, T, 3D]` | 一次大 GEMM 比三次小投影快 25%+ |
| 2 | 拆 Q/K/V 与分头 | `[B, T, 3D] → 3 × [B, H, T, Dh]` | 先 `view(B, T, H, Dh)` 再 `transpose(1, 2)` |
| 3 | QK-RMSNorm | `[B, H, T, Dh]` 不变 | 分别对 `q, k` 最后一维归一化，防分数爆炸 |
| 4 | RoPE 旋转 | `[B, H, T, Dh]` 不变 | **只旋 `q, k`，不动 `v`**；切片 `[pos_offset : pos_offset + T]` |
| 5 | 因果缩放点积 | `q @ k.T → [B, H, T, T]` | 上三角 `diagonal=1` 填 `-inf`，再 `softmax(dim=-1)` |
| 6 | 汇聚与多头拼接 | `attn @ v → [B, H, T, Dh] → [B, T, D]` | `transpose(1, 2).contiguous().view(B, T, D)` 再 `@ w_o` |

---

## 五、完整纯函数实现代码（`zero2hero/l1_attention.py`，0 `class`）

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
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


def causal_multihead_attention(x, attn_params, n_heads, cos_table, sin_table, use_causal_mask=True):
    """零黑盒纯函数多头因果自注意力（含 QK-RMSNorm + RoPE + 可选权重返回）。"""
    b, t, d = x.shape
    dh = d // int(n_heads)
    qkv = x @ attn_params["w_qkv"]  # [B, T, 3D]
    q, k, v = qkv.chunk(3, dim=-1)

    q = q.view(b, t, n_heads, dh).transpose(1, 2)  # [B, H, T, Dh]
    k = k.view(b, t, n_heads, dh).transpose(1, 2)
    v = v.view(b, t, n_heads, dh).transpose(1, 2)

    # 现代稳压细节：QK-RMSNorm 后再施加 RoPE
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

## 六、常见踩坑与排雷表

| 致命 Bug | 后果 | 正确写法 |
|---|---|---|
| 分头时直接 `q.view(b, n_heads, t, dh)` 而没先 `view(b, t, n_heads, dh).transpose(1, 2)` | 把不同时间步的数据横向揉碎在一起，模型完全学不会上下文！ | **必须**先拆最后一维 `(B, T, H, Dh)` 再 `transpose(1, 2)` 交换 `T` 和 `H` |
| 在 FP16 下直接 `softmax(scores)` | 大分数 `exp` 易上溢或产生梯度 `NaN` | `softmax` 内部升到 `float32` 计算再转回 `x.dtype` |
| 掩码写错 `diagonal=0`（把对角线自己也遮掉了） | 第 0 个字所有位置都是 `-inf`，`softmax(-inf)` 瞬间全变 `NaN`！ | 上三角必须是 **`diagonal=1`**（允许看自己 `j == i`，只遮严格未来 `j > i`） |
| 误对 `v` 也调用了 `apply_rope` | 破坏内容向量的语义空间，收敛显著变慢 | RoPE **只作用在 `q` 和 `k`**，绝不旋转 `v` |

---

## 七、本课自测题
1. **形状题**：`B=4, T=16, D=256, H=8`，那么单头维度 `Dh`、注意力权重 `attn_probs` 和输出投影 `w_o` 的形状分别是多少？
   - *参考要点*：`Dh = 32`、`attn_probs: [4, 8, 16, 16]`、`w_o: [256, 256]`。
2. **排错题**：为什么 `verify_zero_future_leakage` 一旦把 `use_causal_mask` 改为 `False` 就会立刻报错失败？
   - *参考要点*：关闭因果掩码后，位置 `0..T-2` 对最后一位 `T-1` 分配了非零注意力权重，篡改 `x[:, -1, :]` 会直接污染所有历史位置的输出。
3. **几何题**：RoPE 为什么只需要预计算 `cos/sin` 一次，而且能无缝支撑后续 L5 的增量 KV-Cache 解码？
   - *参考要点*：`cos/sin` 表只依赖绝对位置和固定频率，与输入内容无关；增量解码第 `t` 步只需传入 `pos_offset = t` 切片取出对应位置的旋转角即可。
