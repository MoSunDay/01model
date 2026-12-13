# 第 07 课 · 拼装完整极简 GPT（1M~15M）：RMSNorm + SwiGLU + 残差缩放 + Weight Tying

> **所属阶段**：L1 · 文本怎么进模型与手搓极简 GPT
> **课堂学习笔记（Q&A）**：[07_qa.md](../qa/07_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 用具体算术和例子彻底吃透现代 GPT 的四大进化（Pre-RMSNorm 残差高速路、SwiGLU 百科抽屉、残差缩放、Weight Tying）；② 会手算每一层的精确参数量账本与 Shift-by-1 错位对齐；③ 掌握开训前必跑的 `ln(V)` 体检与「单 Batch 过拟合烟测」。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Embedding（词嵌入查表）** | 一张 `[V, D]` 大字典表：输入 Token ID（如 `42`），查出第 42 行对应的 `D` 维小数向量 |
| **RMSNorm（均方根归一化）** | 自动音量稳压器：把每个向量的整体能量强行拉回 `1` 附近，砍掉老 LayerNorm 的减均值与 bias 更快更稳 |
| **Pre-Norm & Residual（残差）** | 先稳压再进模块，并把老值直接跨层相加 `x + f(x)` 留出 `+1` 梯度直达电梯，彻底治好深层梯度消失 |
| **FFN & SwiGLU** | Attention 管“词间横向查上文”，FFN 管“关门翻大脑百科抽屉”；SwiGLU 用 `SiLU` 门卫精准开关抽屉 |
| **LM Head & Weight Tying** | `LM Head` = 拧在顶楼专门“猜下一个字”的工作头；`Weight Tying` = 用绳子把它和入口词典绑成同一块显存省参数 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C7["第07课: 拼装现代极简 GPT"]

    C7 --> ARC["现代架构四大进化 (超越2018 GPT-2)"]
    ARC --> A1["Pre-RMSNorm: 保护光秃秃的 x0 残差高速路"]
    ARC --> A2["SwiGLU FFN: 门控百科抽屉 (SiLU(xWg)*xWu)Wd"]
    ARC --> A3["残差输出缩放: w_o / w_down 初值乘 1/sqrt(2L)"]
    ARC --> A4["Weight Tying: 入口查表与顶楼发榜共用1本词典"]

    C7 --> FLOW["端到端张量流水线"]
    FLOW --> F1["一楼: idx [B, T] -> 查表 tok_emb -> h [B, T, D]"]
    FLOW --> F2["主体 L 层: h = h + Attn(Norm(h)); h = h + FFN(Norm(h))"]
    FLOW --> F3["顶楼发榜: final_norm(h) -> @ lm_head -> logits [B, T, V]"]
    FLOW --> F4["Shift-by-1 错位1格: 看[床]猜[前], 防变无脑复读机"]

    C7 --> CNT["三档预设与参数账本"]
    CNT --> CN1["tiny ~0.9M (L=4, D=128, H=4, F=352)"]
    CNT --> CN2["mini ~5.08M (L=6, D=256, H=8, F=704)"]
    CNT --> CN3["small ~14.6M (L=8, D=384, H=6, F=1024)"]

    C7 --> SAN["开训前两道体检"]
    SAN --> S1["第0步初始 Loss 约等于 ln(V) (双面照妖镜)"]
    SAN --> S2["单 Batch 过拟合 70~100 步 Loss 必须砸到 < 0.05"]
```

---

## 二、拿真数字 + 好例子彻底看穿现代 GPT 的 4 个核心部件

### 1. 残差高速路 & Pre-RMSNorm 的算术原理（直接看展开式！）
假设每层模块 `f(x)` 刚初始化把输入缩成 `0.2` 倍（即 `f(x) = 0.2 * x`）：
* ❌ **无残差串联**（$x_{50} = f_{50}(\dots f_1(x_0))$）：求导是 **50 个数连乘**！就算每层打 8 折，$0.8^{50} = \mathbf{0.000014}$，1 楼梯度彻底归零（梯度消失）！
* ✅ **现代 Pre-RMSNorm + 残差**（每层 `x_new = x + f(RMSNorm(x))`）：把 50 层展开直接变成**加法**：
  $$x_{50} = \mathbf{x_0} + f_1(\text{RMSNorm}) + f_2(\text{RMSNorm}) + \dots + f_{50}(\text{RMSNorm})$$
  对 `x_0` 求导：$\frac{\partial x_{50}}{\partial x_0} = \mathbf{1} + \frac{\partial}{\partial x_0}(\sum f_i)$！**哪怕 50 个模块导数全是 `0`，光靠前面光秃秃的 `x_0`，顶楼梯度仍顺着 `+1` 原封不动直达 1 楼！**
* *(对比老式 `Post-Norm`：$x_{50} = \text{Norm}(\dots\text{Norm}(\mathbf{x_0} + f_1)\dots)$，`x_0` 被 50 层括号死死套住，又退回 50 次连乘打折！)*

### 2. SwiGLU 百科抽屉：拿“埃菲尔铁塔坐落在法国首都 [？]”秒懂！
* **Attention（横向查上文）**把“铁塔 + 法国 + 首都”汇进向量 `h`，但**“巴黎”二字在前文压根没出现过**！
* **SwiGLU FFN（竖向翻大脑百科抽屉）**：`ffn_out = (F.silu(h @ w_gate) * (h @ w_up)) @ w_down`
  1. `h @ w_up`：一口气拉开 `704` 个记忆抽屉（#17 存北京、#302 存**巴黎/塞纳河**、#511 存牛顿定律…）；
  2. `SiLU(h @ w_gate)`：拿线索刷门禁卡——给 #302 抽屉打 **`+4.5`**（大门敞开），无关抽屉打 **`0.00`**（啪嗒关死）；
  3. 两路相乘筛选出干货，再经 `w_down` 压回 `D` 维！（注：因为比老式 2 矩阵 FFN 多了 1 个门卫变成 3 矩阵，中间宽 `F` 取 `8/3 * D` 并对齐 64 的倍数，保持总参数持平且吃满 GPU；而 `SiLU(x)=x·sigmoid(x)` 在 `x=-1` 时输出 `-0.27` 保留活梯度，不会像 ReLU 硬砍成 `0` 导致神经元脑死亡！）

### 3. `LM Head` & `Weight Tying` + 为什么要“错位 1 格对答案（Shift-by-1）”？
* **`LM Head`**：把顶楼 256 维抽象意念向量，和全词表 `V` 个字的标准像逐一做点积打裸分（`Logits`）的“猜词工作头”；**`Weight Tying`** = 入口 `tok_emb [V, D]` 和顶楼 `lm_head [D, V]` 用绳子绑成同一本双向词典，小模型立省一半词表显存！
* **为什么要错位 1 格对答案？** 拿 5 字诗 **`[床, 前, 明, 月, 光]`** 一眼看穿：
  * ❌ 如果不错位（第 0 格输出去对第 0 格“床”）：刚把“床”喂给它又问它刚才喂了啥，1 步抄成无脑复读机！
  * ✅ 错位对齐（`logits[:, :-1]` 对 `labels[:, 1:]`）：看 `[床]` 猜 **`前`**、看 `[床, 前]` 猜 **`明`**、看 `[床, 前, 明]` 猜 **`月`**、看 `[床, 前, 明, 月]` 猜 **`光`**！

### 4. 第 0 步 `ln(V)` 双面照妖镜 + `1 / √(2L)` 缩放
* 刚初始化完的婴儿模型给 `V` 个字打分都接近 `0` $\rightarrow$ 每字概率 `1/V` $\rightarrow$ 理论初始交叉熵必为 $-\ln(1/V) = \mathbf{\ln(V)}$（如 `V = 128 → 4.85`，`V = 1024 → 6.93`）！
  * **远大于 `ln(V)`**（如 `18.5`）：初始化方差太大，婴儿盲目乱押宝；
  * **远小于 `ln(V)`**（如 `0.4`）：**作弊泄题了**（掩码写反或忘了错位）！
* `L` 层大楼共有 `2L` 次残差加法，把出口 `w_o / w_down` 初值乘 **`1 / √(2L)`**，叠到顶楼音量依然稳在 `O(1)` 不破音！

---

## 三、手算一台极简 GPT 的精确参数量账本（`mini` 档：`V=1024, L=6, D=256, H=8, F=704`）

* **词表 Embedding（开启 Weight Tying 共享）**：$1024 \times 256 = 262,144$
* **每层 Attention**：`w_qkv` ($3D^2$) + `w_o` ($D^2$) + `q/k_norm` ($2D_h$) = $4 \times 256^2 + 64 = 262,208$
* **每层 SwiGLU FFN**：`w_gate, w_up, w_down` ($3DF$) + `norm1, norm2` ($2D$) = $3 \times 256 \times 704 + 512 = 541,184$
* **6 层总计 + 终点 `final_norm` + 词表**：$6 \times (262,208 + 541,184) + 256 + 262,144 = \mathbf{5,082,752 \approx 5.08\text{M}}$！

---

## 四、完整纯函数极简 GPT 实现（`zero2hero/l1_minigpt.py` 核心骨架，0 `class`）

```python
import math
import torch
import torch.nn.functional as F

from zero2hero.l1_attention import causal_multihead_attention, precompute_rope_tables, rms_norm_last

GPT_PRESETS = {
    "tiny":  {"n_layers": 4, "d_model": 128, "n_heads": 4, "d_ff": 352,  "max_seq_len": 256},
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

**永远不要在没做过“过拟合 1 个 Batch”前就花 10 小时大训练！**
拿区区 1 批（4 句话）用 `AdamW(lr=5e-3)` 连训 70~100 步：第 0 步 Loss 必须贴近 `ln(V)`，结束必须平滑砸到 **`< 0.05`**（我们 V100 实测 70 步砸到 `0.00101`）！
* **卡在 `ln(V)` 不动**：查是否漏了 `requires_grad=True` 或梯度没连上；
* **第 0 步 Loss 高达 `18.0`**：查 `tok_emb` 标准差是不是误写成了 `1.0` 而非 `0.02`；
* **显存意外翻倍**：查 `cos_t, sin_t` 是否在层循环外预计算复用。

---

## 六、本课自测题
1. **算账题**：若 `V = 2048`，刚初始化完的极简 GPT 第 0 步交叉熵理论值大约是多少？
   - *参考要点*：$\ln(2048) \approx 7.62$。
2. **架构题**：把 `Post-Norm` 升级成 `Pre-RMSNorm` 后，为什么 50 层网络还能把梯度清晰送到第 1 层？
   - *参考要点*：`Pre-RMSNorm` 让原始输入 `x_0` 外面一层括号都不套，展开后 `x_50 = x_0 + Σf_i`，反向传播永远保留纯洁的 `+1` 直达通道。
3. **代码题**：`mini_gpt_forward` 里留的 `use_residual / use_norm / use_causal_mask` 三个开关，在下一课用来复现哪两种经典崩盘？
   - *参考要点*：分别对应「深层梯度消失（拆残差/Norm）」和「掩码泄漏假天才（撤因果掩码）」。
