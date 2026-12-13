# 第 07 课 · 拼装完整极简 GPT（1M~15M）：RMSNorm + SwiGLU + 残差缩放 + Weight Tying

> **所属阶段**：L1 · 文本怎么进模型与手搓极简 GPT
> **课堂学习笔记（Q&A）**：[07_qa.md](../qa/07_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 把前两课的积木拼装成一台对齐现代 Llama/Qwen 架构的纯函数极简 GPT；② 会手算每一层的精确参数量账本；③ 掌握工业界大模型开训前必跑的「单 Batch 过拟合烟测（Overfit-One-Batch）」，确认架构与梯度回路 100% 健康。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Embedding（词嵌入查表）** | 一张 `[V, D]` 大字典表：输入 Token ID（如 `42`），查出第 42 行对应的 `D` 维小数特征向量 |
| **RMSNorm（均方根归一化）** | 自动音量稳压器：把每个向量的整体能量强行拉回 `1` 附近、保持比例不变，比老式 LayerNorm 更快更省显存 |
| **Pre-Norm & Residual（残差）** | 先归一化再进模块，并把输入直接跨层相加 `x + f(x)` 修成梯度高速路，让深层网络不再梯度消失 |
| **FFN & SwiGLU** | 注意力负责「词间交流」，FFN 负责「各自消化思考」；SwiGLU 给 FFN 装了动态门控开关，表达力更强 |
| **LM Head & Weight Tying** | 最后一层把隐藏向量投影到全词表打分（Logits）的矩阵；权重绑定指它与输入词嵌入共用同一张表省参数 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C7["第07课: 拼装现代极简 GPT"]

    C7 --> ARC["现代架构四大进化 (超越2018 GPT-2)"]
    ARC --> A1["Pre-RMSNorm: 保护残差梯度高速路, 无Bias更稳更快"]
    ARC --> A2["SwiGLU FFN: 门控乘法 (SiLU(xWg)*xWu)Wd"]
    ARC --> A3["残差输出缩放: w_o / w_down 初值乘 1/sqrt(2L)"]
    ARC --> A4["Weight Tying: tok_emb 与 lm_head 共享权重省参数"]

    C7 --> FLOW["端到端张量流水线"]
    FLOW --> F1["输入 idx [B, T] -> 查表 tok_emb -> h [B, T, D]"]
    FLOW --> F2["循环 L 层: h = h + Attn(Norm(h)); h = h + FFN(Norm(h))"]
    FLOW --> F3["终点 final_norm(h) -> @ tok_emb.T -> logits [B, T, V]"]
    FLOW --> F4["Shift-by-1: inputs=ids[:,:-1], targets=ids[:,1:]"]

    C7 --> CNT["三档预设与参数账本"]
    CNT --> CN1["tiny ~1.0M (L=4, D=128, H=4, F=384)"]
    CNT --> CN2["mini ~5.5M (L=6, D=256, H=8, F=704)"]
    CNT --> CN3["small ~15M (L=8, D=384, H=6, F=1024)"]

    C7 --> SAN["开训前必做健康检查"]
    SAN --> S1["第0步初始 Loss 约等于 ln(V) (如 V=1024 -> 6.93)"]
    SAN --> S2["单 Batch 过拟合 100 步 Loss 必须降到 < 0.05"]
```

---

## 二、为什么现代大模型都用 Pre-RMSNorm + SwiGLU？

### 1. Pre-Norm vs Post-Norm（一条决定能否训深层的分界线）
- **旧 Post-Norm**：`h = Norm(h + Sublayer(h))`——梯度反传回底层时，每过一层都要被 `Norm` 的雅可比矩阵打折，层数一深极易梯度爆炸或消失；
- **现代 Pre-Norm**：`h = h + Sublayer(Norm(h))`——反向传播有一条**无任何阻拦的 `+1` 恒等残差高速路**直通第 0 层！哪怕堆 80 层，底层也能瞬间收到清晰梯度。

### 2. SwiGLU 门控前馈网络（为什么中间维是 `8/3 * D` 而不是 `4 * D`？）
传统 FFN 只有 2 个大矩阵（`[D, 4D]` 和 `[4D, D]`，共 $8D^2$ 参数）。SwiGLU 引入 3 个矩阵（`w_gate, w_up: [D, F]` 和 `w_down: [F, D]`，共 $3DF$ 参数）：
$$\text{SwiGLU}(x) = \Big(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\Big) W_{\text{down}}$$
- 为了让总参数量 $3DF \approx 8D^2$ 保持等参预算，取 $F = \lfloor \frac{8}{3} D \rfloor$ 并向上对齐到 **64 的倍数**（对齐 GPU Tensor Core 访存效率！）；
- 门控乘法 $\odot$ 让模型可以像电路开关一样动态按输入内容开关特定记忆神经元，同等参数下困惑度显著低于普通 ReLU MLP。

### 3. 残差缩放 `1 / sqrt(2L)` 与第 0 步 Loss 黄金验算
- **残差初始化缩放**：`L` 层 Transformer 一共有 `2L` 次残差加法（每层 1 次 Attn + 1 次 FFN）。若每支路方差为 1，叠到顶层方差会膨胀到 $1 + 2L$；把 `w_o` 和 `w_down` 的初值标准差乘以 $1/\sqrt{2L}$，顶层激活方差稳稳锁在 $O(1)$！
- **第 0 步初始 Loss 黄金公式**：刚初始化完、还没训练时，模型对词表里 `V` 个字应该近似均匀乱猜（每字概率 `1/V`），因此第 0 步初始交叉熵 **必须非常接近 $\ln(V)$**（例如 `V = 512 → 6.24`，`V = 1024 → 6.93`）。如果第 0 步 Loss 突然是 `25.0`，说明权重初始化方差严重写大了！

---

## 三、手算一台极简 GPT 的精确参数量账本

以 **`mini` 档**（`V=1024, L=6, D=256, H=8, Dh=32, F=704`，无 Bias、开启 Weight Tying）为例：
- **词表 Embedding（与 lm_head 共享）**：$V \times D = 1024 \times 256 = 262,144$
- **每层 Attention**：`w_qkv` ($3D^2$) + `w_o` ($D^2$) + `q_norm, k_norm` ($2D_h$) = $4 \times 256^2 + 64 = 262,208$
- **每层 SwiGLU FFN**：`w_gate, w_up, w_down` ($3DF$) + `norm1, norm2` ($2D$) = $3 \times 256 \times 704 + 512 = 541,184$
- **6 层总计 + 终点 `final_norm`**：$6 \times (262,208 + 541,184) + 256 = 4,820,608$
- **整机总参数量**：$262,144 + 4,820,608 = \mathbf{5,082,752 \approx 5.08\text{M}}$！

---

## 四、完整纯函数极简 GPT 实现（`zero2hero/l1_mini_gpt.py`，0 `class`）

```python
import math
import torch
import torch.nn.functional as F

from zero2hero.l1_attention import causal_multihead_attention, precompute_rope_tables, rms_norm_last

GPT_PRESETS = {
    "tiny":  {"n_layers": 4, "d_model": 128, "n_heads": 4, "d_ff": 384,  "max_seq_len": 256},
    "mini":  {"n_layers": 6, "d_model": 256, "n_heads": 8, "d_ff": 704,  "max_seq_len": 512},
    "small": {"n_layers": 8, "d_model": 384, "n_heads": 6, "d_ff": 1024, "max_seq_len": 512},
}


def init_mini_gpt_params(cfg, vocab_size, seed=42, device="cpu"):
    """以扁平 dict[str, Tensor] 初始化现代极简 GPT 全部参数（零 class）。"""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    n_l, d, h, f = cfg["n_layers"], cfg["d_model"], cfg["n_heads"], cfg["d_ff"]
    dh = d // h
    base_std = 0.02
    resid_std = base_std / math.sqrt(2.0 * n_l)

    def _w(shape, std):
        return (torch.randn(shape, generator=g) * std).to(device).requires_grad_(True)

    params = {
        "tok_emb": _w((vocab_size, d), base_std),
        "final_norm": torch.ones((d,), device=device).requires_grad_(True),
    }
    for i in range(n_l):
        p = "b%d." % i
        params[p + "norm1"] = torch.ones((d,), device=device).requires_grad_(True)
        params[p + "w_qkv"] = _w((d, 3 * d), base_std)
        params[p + "q_norm"] = torch.ones((dh,), device=device).requires_grad_(True)
        params[p + "k_norm"] = torch.ones((dh,), device=device).requires_grad_(True)
        params[p + "w_o"] = _w((d, d), resid_std)
        params[p + "norm2"] = torch.ones((d,), device=device).requires_grad_(True)
        params[p + "w_gate"] = _w((d, f), base_std)
        params[p + "w_up"] = _w((d, f), base_std)
        params[p + "w_down"] = _w((f, d), resid_std)
    return params


def mini_gpt_forward(token_ids, params, cfg, cos_t=None, sin_t=None,
                     use_residual=True, use_norm=True, use_causal_mask=True):
    """完整前向：token_ids [B, T] -> logits [B, T, V]（内置3开关供第08课排雷复用）。"""
    b, t = token_ids.shape
    dh = cfg["d_model"] // cfg["n_heads"]
    if cos_t is None or sin_t is None:
        cos_t, sin_t = precompute_rope_tables(max(t, cfg["max_seq_len"]), dh, device=token_ids.device)

    h = F.embedding(token_ids, params["tok_emb"])  # [B, T, D]
    for i in range(cfg["n_layers"]):
        p = "b%d." % i
        h_in1 = rms_norm_last(h, params[p + "norm1"]) if use_norm else h
        attn_p = {
            "w_qkv": params[p + "w_qkv"], "w_o": params[p + "w_o"],
            "q_norm": params[p + "q_norm"], "k_norm": params[p + "k_norm"],
        }
        a_out, _ = causal_multihead_attention(
            h_in1, attn_p, cfg["n_heads"], cos_t, sin_t, use_causal_mask=use_causal_mask
        )
        h = (h + a_out) if use_residual else a_out

        h_in2 = rms_norm_last(h, params[p + "norm2"]) if use_norm else h
        ffn_out = (F.silu(h_in2 @ params[p + "w_gate"]) * (h_in2 @ params[p + "w_up"])) @ params[p + "w_down"]
        h = (h + ffn_out) if use_residual else ffn_out

    h_final = rms_norm_last(h, params["final_norm"]) if use_norm else h
    return h_final @ params["tok_emb"].T  # Weight Tying: [B, T, V]


def shift_next_token_loss(token_ids, params, cfg, **fwd_kwargs):
    """标准自回归语言模型 Shift-by-1 交叉熵损失。"""
    logits = mini_gpt_forward(token_ids[:, :-1], params, cfg, **fwd_kwargs)
    targets = token_ids[:, 1:]
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
```

---

## 五、开训前必做「单 Batch 过拟合烟测」与排雷表

**永远不要在没做过“过拟合 1 个 Batch”之前就去跑 10 小时大训练！**
取 1 个固定微批 `batch: [4, 64]`，用 `AdamW(lr=3e-3)` 连续训 100 步：
- **健康标准**：第 0 步 Loss 接近 $\ln(V)$，第 100 步 Loss 必须平滑砸到 **`< 0.05`**，且给定前半段 Prompt 能 100% 逐字还原后半段！
- **常见翻车排查**：
  1. **Loss 卡在 $\ln(V)$ 不动**：检查 `shift_next_token_loss` 是否传错了 `token_ids[:, :-1]` 与 `token_ids[:, 1:]`，或某些参数漏设 `requires_grad=True`；
  2. **第 0 步 Loss 远高于 $\ln(V)$（如 `18.0`）**：检查 `tok_emb` 初始化标准差是不是误用了 `1.0` 而不是 `0.02`（Weight Tying 下 logits 尺度会被平方放大！）；
  3. **显存意外翻倍**：检查 `cos_t, sin_t` 是否在循环外预计算复用，而不是每层重复生成。

---

## 六、本课自测题
1. **算账题**：若 `V = 2048`，刚初始化完的极简 GPT 第 0 步交叉熵理论值大约是多少？
   - *参考要点*：$\ln(2048) \approx 7.62$。
2. **架构题**：为什么 Weight Tying 下，如果把 `tok_emb` 标准差从 `0.02` 错写成 `1.0`，第 0 步初始 Loss 会瞬间爆炸？
   - *参考要点*：`h_final` 经 RMSNorm 后每维约 $O(1)$，乘以 `tok_emb.T` 后每个 logit 方差变为 $D \cdot \sigma^2$；当 $\sigma=1, D=256$ 时 logit 标准差高达 16，随机错词概率飙升导致初始 Loss 剧增。
3. **代码题**：我们在 `mini_gpt_forward` 里故意留了 `use_residual`、`use_norm`、`use_causal_mask` 三个开关，它们在下一课（第 08 课）分别用来复现哪三种经典崩盘？
   - *参考要点*：分别对应「梯度消失（拆残差/Norm）」和「掩码泄漏偷看未来（撤因果掩码）」。
