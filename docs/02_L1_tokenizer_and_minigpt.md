# 第二课（L1）· 文本进模型与手搓极简 GPT（TODO #05 – #08）

> **本课目标**：打通「人类文字 → Token ID → 因果自注意力 + RoPE → 现代纯函数极简 GPT（1M~15M）」的每一行实现细节，并亲手做一次**“故意训崩再修好”的三连崩排雷实验**，彻底建立对 Transformer 数值稳定性的肌肉记忆。

---

## 一、本课知识思维导图

```mermaid
flowchart LR
    L1["L1 Tokenizer 与手搓极简 GPT"]

    L1 --> T5["#05 分词器 Tokenizer"]
    T5 --> T5a["UTF-8 字节底表 (0..255) 杜绝 UNK/OOV"]
    T5 --> T5b["BPE 贪心合并最高频相邻字节对"]
    T5 --> T5c["特殊控制符: BOS / EOS / PAD 独立ID"]
    T5 --> T5d["验收: 100% 无损往返 decode(encode(s))==s"]

    L1 --> T6["#06 因果自注意力与 RoPE"]
    T6 --> T6a["Q/K/V 投影与多头切分 [B,H,T,Dh]"]
    T6 --> T6b["QK-RMSNorm 防注意力分数爆炸"]
    T6 --> T6c["RoPE: 二维平面旋转注入相对位置"]
    T6 --> T6d["下三角掩码 (-inf) 严格防偷看未来"]

    L1 --> T7["#07 拼装现代极简 GPT"]
    T7 --> T7a["Pre-RMSNorm 替代 Post-LN 保梯度高速路"]
    T7 --> T7b["SwiGLU: (SiLU(xW1) * xW3) W2 提表达力"]
    T7 --> T7c["残差投影按 1/sqrt(2L) 缩防深层方差漂移"]
    T7 --> T7d["Weight Tying: 词表Embedding与LM Head共享"]

    L1 --> T8["#08 三连崩排雷实验 1"]
    T8 --> T8a["崩盘A: LR×20 无裁剪 -> NaN爆炸"]
    T8 --> T8b["崩盘B: 拆残差与Norm -> 浅层梯度消失"]
    T8 --> T8c["崩盘C: 撤因果掩码 -> 训练Loss=0/生成全乱码"]
```

---

## 二、TODO #05 · Byte-Level BPE 分词器实现细节

### 1. 为什么现代大模型都用 Byte-Level BPE？
- **字符级**词表小（几十～几百），但一句话切得极长（注意力 `O(T^2)` 算力吃不消）；
- **按空格切词**词表爆炸，且遇到生僻字/中文/拼写错误直接变 `<unk>`（OOV 信息丢失）；
- **Byte-Level BPE**：基础词表永远是 UTF-8 的 256 个单字节（ID `0..255`），**任何中英文/代码/Emoji 都绝对不会 OOV**，再迭代合并高频字节对压缩序列长度。

### 2. 训练与编码的核心算法细节（纯函数 `zero2hero/l1_tokenizer.py`）
1. **训练 `train_bpe(texts, vocab_size)`**：
   - 将所有文本转 UTF-8 字节 ID 列表；
   - 循环 `vocab_size - 256 - num_special` 次：统计所有相邻二元组 `(id_a, id_b)` 频次 → 选频次最高者（平局按字典序确定性打破）分配新 ID `new_id` → 全局替换为 `new_id` → 将 `(id_a, id_b) -> new_id` 顺序记录到 `merges` 列表；
2. **编码 `encode_bpe(text, merges, special_to_id)`**：
   - **关键细节**：编码时必须按 `merges` 中的**合并先后 rank（索引越小优先级越高）**循环合并当前序列中存在的最低 rank 相邻对，而不是按当前短文本自己的频次合并！
3. **解码 `decode_bpe(ids, id_to_bytes)`**：
   - 将每个 ID 映射回 `bytes` 拼接后执行 `raw.decode("utf-8", errors="replace")`（单步采样可能只吐出某个中文汉字的 3 字节中的前 1~2 字节，流式输出时需缓存残余字节直到拼齐合法 UTF-8）。

---

## 三、TODO #06 · 因果自注意力与 RoPE 实现细节

### 1. 完整张量形状流（记住每一步 `[B, T, D]` → `[B, H, T, Dh]`）
设输入 `x: [B, T, D]`，`D = H * Dh`：
1. **一次性融合投影**：`qkv = x @ w_qkv`（`[B, T, 3D]`）→ 切分并重塑为 `q, k, v: [B, H, T, Dh]`；
2. **QK-RMSNorm（现代防炸秘诀）**：对 `q` 和 `k` 沿最后一维 `Dh` 做 RMSNorm，防止点积 `Q K^T` 随训练步数失控飙升导致注意力熵塌缩；
3. **RoPE 旋转位置编码**：
   - 预计算角频率 $\theta_i = 10000^{-2i/D_h}$（$i = 0 \dots D_h/2 - 1$），对位置 $m \in [0, T-1]$ 构造 `cos(mθ), sin(mθ)`；
   - 将 `q`、`k` 的相邻偶/奇维 `(x_even, x_odd)` 做 2D 旋转：
     $$(x_{\text{even}}', x_{\text{odd}}') = (x_{\text{even}}\cos - x_{\text{odd}}\sin,\; x_{\text{even}}\sin + x_{\text{odd}}\cos)$$
   - **绝妙性质**：$q_m^\top k_n$ 只依赖相对距离 $(m - n)$，天然支持长度外推，且不污染 Value 向量（只旋 `Q/K`，**绝不旋 `V`**）。
4. **缩放点积 + 因果掩码**（核心代码）：

```python
def causal_sdpa_projection(q, k, v, w_o):
    # q, k, v: [B, H, T, Dh] -> scores: [B, H, T, T]
    b, h, t, dh = q.shape
    scores = (q @ k.transpose(-2, -1)) * (dh ** -0.5)
    causal_mask = torch.triu(torch.ones(t, t, device=q.device, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal_mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1)   # 上三角严格为 0.0
    return (attn @ v).transpose(1, 2).reshape(b, t, h * dh) @ w_o
```
- **为什么乘 `dh ** -0.5`？**若 `q, k` 各维方差为 1，点积和方差为 `Dh`；不除以 $\sqrt{D_h}$ 会把 Softmax 推入饱和区，梯度几乎归零。

### 2. 未来零泄漏单元测试（小白必跑）
构造输入 `x1`，复制为 `x2` 仅把最后一个位置 `t = T-1` 改成大随机数；分别前向后断言 `max(|out1[:, :T-1] - out2[:, :T-1]|) < 1e-7`。只要这里不为 0，因果掩码一定写错了！

---

## 四、TODO #07 · 现代纯函数极简 GPT 拼装细节

对比 2018 老版 GPT-2，本课程直接教现代主流开源大模型（Llama/Qwen 系）架构，**结构更简、训练更稳**：

### 1. 单个 Transformer Block 数据流（Pre-RMSNorm + SwiGLU）
```python
def rms_norm(x, weight, eps=1e-6):
    # 无均值中心化、无 bias，比 LayerNorm 更快更稳
    rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x * rms * weight

def swiglu_ffn(x, w_gate, w_up, w_down):
    # FFN 中间维通常取 floor(8/3 * D) 并向上对齐到 64 的倍数
    return (F.silu(x @ w_gate) * (x @ w_up)) @ w_down

def transformer_block(x, layer_p, cos, sin):
    # Pre-Norm：残差主干保持“干净无损”的梯度高速公路
    x = x + causal_mha(rms_norm(x, layer_p["norm1"]), layer_p, cos, sin)
    x = x + swiglu_ffn(rms_norm(x, layer_p["norm2"]), layer_p["w_gate"], layer_p["w_up"], layer_p["w_down"])
    return x
```

### 2. 三个极易忽略但决定成败的实现细节
1. **残差分支输出投影缩放（`1 / sqrt(2 * n_layers)`）**：`w_o` 与 `w_down` 的初始化标准差乘以 $(2L)^{-1/2}$，防止 $L$ 层残差叠加后激活方差呈线性膨胀。
2. **Weight Tying（输入/输出词表共享）**：极简模型（1M~15M）词表矩阵占比很大，输出头直接复用 `logits = h_final @ params["tok_emb"].T`（不额外存一份 `[V, D]`），省显存且显著提升小模型收敛速度。
3. **Next-Token 对齐移位（Shift-by-1）**：输入取 `tokens[:, :-1]`，目标取 `tokens[:, 1:]`，计算 `F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))`。

### 3. 三档教学模型预设参数表（`dict[str, Tensor]`）
| 预设档位 | `L` (层数) | `D` (`d_model`) | `H` (头数) | `F` (`d_ff`) | 参数量 (约) | 推荐硬件 |
|---|---:|---:|---:|---:|---:|---|
| `tiny` | 4 | 128 | 4 | 384 | ~1.0M | 笔记本 CPU 秒级跑通 |
| `mini` | 6 | 256 | 8 | 704 | ~5.5M | 入门 GPU / 高配 CPU |
| `small` | 8 | 384 | 6 | 1024 | ~15M | 单卡 8GB+ GPU |

---

## 五、TODO #08 · 「三连崩排雷实验 1」诊断手册

本实验用 3 个布尔故障开关故意弄坏刚拼好的 GPT，教小白看日志一眼破案：

| 崩盘场景 | 故障注入开关 | 肉眼可见的故障症状 | 根本原因 | 标准修复手段 |
|---|---|---|---|---|
| **崩盘 A · 数值爆炸** | `lr = 2e-2`（过大 20×）+ 关闭梯度裁剪 | Step 5~30 Loss 飙升 → `NaN`，梯度范数 `> 1e4` 变 `inf` | 步长跨过谷底反弹放大，Softmax/平方项上溢 | `lr = 1e-3` + 5% Warmup + `clip_grad_norm_(1.0)` + QK-Norm |
| **崩盘 B · 梯度消失** | `use_residual = False` 且 `use_norm = False`（深层 `L=8`） | Loss 长期卡在 `ln(V)` 附近不动；顶层梯度正常、第 0 层梯度 `< 1e-6` | 8 层连乘雅可比矩阵指数衰减，底层根本收不到误差信号 | 恢复残差连接 + Pre-RMSNorm + `1/sqrt(2L)` 残差缩放 |
| **崩盘 C · 掩码泄漏** | `use_causal_mask = False` | 训练集 Loss 20 步就降到 `< 0.05`（看似“天才”），但自回归推理输出全是重复乱码 | 训练时位置 `t` 偷看了 `t+1` 的正确答案，学会了恒等抄袭而非预测 | 恢复严格上三角 `-inf` 掩码 + 跑通未来零泄漏单测 |

---

## 六、本课过关自检清单
- [ ] BPE 分词器通过中英文+代码+标点 100% 无损往返校验；
- [ ] 因果注意力通过“改写 `T-1` 位，前 `T-1` 位输出差 `< 1e-7`”零泄漏单测；
- [ ] 纯函数 GPT 能在 100 步内将单个 Batch 过拟合至 `Loss < 0.05`；
- [ ] 亲手复现全部 3 种崩盘并对照诊断信号完成修复。
