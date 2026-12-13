# 第一课（L0）· 破冰启蒙与训练四步心跳（TODO #01 – #04）

> **本课目标**：用 1 小时彻底打破神经网络的“黑盒恐惧”，不依赖任何高层训练框架，亲手写出 **Forward → Loss → Backward → Step** 四步训练心跳与极简自动求导引擎（Mini-Autograd），并建立对学习率 Warmup、Cosine 衰减与 AdamW 优化器的物理直觉。

---

## 一、本课知识思维导图

```mermaid
flowchart LR
    L0["L0 启蒙与训练心跳"]

    L0 --> T1["#01 破迷思与环境自检"]
    T1 --> T1a["破3迷思: 非背书 / 非唯Loss / 非炼丹"]
    T1 --> T1b["硬件自检: CPU / CUDA / BF16 / 显存"]
    T1 --> T1c["五层杠杆: 评测>数据>目标>架构>超参"]

    L0 --> T2["#02 纯张量四步心跳"]
    T2 --> T2a["Forward: 线性投影 + 非线性激活"]
    T2 --> T2b["Loss: MSE回归 / 数值稳定CrossEntropy"]
    T2 --> T2c["Manual Backward: 显式手推矩阵梯度"]
    T2 --> T2d["SGD Step + 有限差分梯度校验<1e-5"]

    L0 --> T3["#03 极简 Mini-Autograd"]
    T3 --> T3a["不可变节点 dict + 显式 Tape 列表"]
    T3 --> T3b["前向记录 (算子, 输入ID, 局部反传闭环)"]
    T3 --> T3c["逆序遍历 Tape 累加梯度 (+= 防分叉覆盖)"]
    T3 --> T3d["与 PyTorch autograd 逐参比对 <1e-6"]

    L0 --> T4["#04 学习率与优化器动态"]
    T4 --> T4a["Warmup: 消除起步随机权重梯度尖刺"]
    T4 --> T4b["Cosine Decay: 后期慢停滑入宽平谷底"]
    T4 --> T4c["AdamW: 一阶动量m + 二阶自适应v + 解耦衰减"]
    T4 --> T4d["Batch Size 增大 -> 梯度方差↓ / 需配合调LR"]
```

---

## 二、TODO #01 · 破除三大迷思与环境自检实现细节

### 1. 小白最易踩的三个认知坑
- **迷思 1（训练 = 把知识背进权重）**：权重是有限浮点数组，真正该压缩进去的是**泛化规律**；若把易变事实硬背进权重，数据一改就失效。
- **迷思 2（Loss 降了 = 模型变强了）**：Loss 只是代理分数；数据有捷径或验证集泄漏时，Loss 趋近 0 但上线全是错。
- **迷思 3（训练 = 玄学调参）**：先把评测标尺、数据质量和损失函数做对，再谈学习率微调。

### 2. 环境自检脚本关键实现细节（`zero2hero/env_check.py`，纯函数）
1. **自动设备选择**：优先检测 `torch.cuda.is_available()`，其次 `mps`，否则回落 `cpu`；查询 `torch.cuda.get_device_properties(0).total_memory`（换算 GiB）与 `torch.cuda.is_bf16_supported()`（注意：V100 等 Volta 架构不支持硬件 BF16，应自动推荐 FP16 + GradScaler；A100/RTX30/40+ 推荐 BF16）。
2. **1 秒烟测**：在目标设备上跑一次 `[512, 512] @ [512, 512]` 矩阵乘并同步计时，校验输出无 `NaN/Inf`，输出推荐课程档位（CPU → `tiny 1M`；8GB GPU → `mini 6M`；24GB+ GPU → `small 15M`）。

---

## 三、TODO #02 · 纯张量手写四步心跳实现细节

> **核心原则**：参数就是一个普通字典 `params = {"w1": [D_in, H], "b1": [H], "w2": [H, C], "b2": [C]}`，不藏在任何 `nn.Module` 类里。

### 1. 权重初始化（为什么不能全初始化为 0？）
- **全 0 初始化会触发“对称性死锁”**：同一层所有神经元算出完全相同的输出和梯度，永远分化不开。
- **正确做法（Kaiming / He 初始化）**：对搭配 ReLU/GELU 的线性层，按 `w = randn(in_dim, out_dim) * sqrt(2.0 / in_dim)`，偏置 `b = zeros(out_dim)`，确保前向激活与反向梯度方差稳定在 `O(1)`。

### 2. 四步心跳的精确公式与纯函数代码骨架
以 2 层 MLP 分类（输入 `x: [B, D_in]`，标签 `y: [B]`，类别数 `C`）为例：

```python
def forward_and_cache(x, params):
    # x: [B, D_in], w1: [D_in, H], b1: [H]
    z1 = x @ params["w1"] + params["b1"]        # [B, H]
    a1 = torch.clamp(z1, min=0.0)               # ReLU: [B, H]
    logits = a1 @ params["w2"] + params["b2"]   # [B, C]
    return logits, {"x": x, "z1": z1, "a1": a1}

def stable_cross_entropy(logits, y):
    # 数值稳定铁律：先减每行最大值，防止 exp(1000) 溢出为 Inf/NaN
    shifted = logits - logits.max(dim=-1, keepdim=True).values
    log_sum_exp = torch.log(torch.exp(shifted).sum(dim=-1, keepdim=True))
    log_probs = shifted - log_sum_exp           # [B, C]
    probs = torch.exp(log_probs)                # [B, C]
    loss = -log_probs[torch.arange(logits.shape[0]), y].mean()
    return loss, probs

def manual_backward(cache, probs, y, params):
    bsz = probs.shape[0]
    # Softmax + CrossEntropy 合并求导的绝美简洁结果：dL/dlogits = (probs - one_hot(y)) / B
    dlogits = probs.clone()
    dlogits[torch.arange(bsz), y] -= 1.0
    dlogits = dlogits / float(bsz)              # [B, C]

    dw2 = cache["a1"].T @ dlogits               # [H, B] @ [B, C] -> [H, C]
    db2 = dlogits.sum(dim=0)                    # [C]
    da1 = dlogits @ params["w2"].T              # [B, C] @ [C, H] -> [B, H]
    dz1 = da1 * (cache["z1"] > 0.0).to(da1.dtype)  # ReLU 导数掩码: [B, H]
    dw1 = cache["x"].T @ dz1                    # [D_in, H]
    db1 = dz1.sum(dim=0)                        # [H]
    return {"w1": dw1, "b1": db1, "w2": dw2, "b2": db2}

def sgd_step(params, grads, lr):
    # 纯函数不可变风格：返回更新后的新参数字典
    return {k: (params[k] - lr * grads[k]).detach() for k in params}
```

### 3. 有限差分数值梯度校验（如何 100% 证明自己没推错导数？）
对任意参数元素 `θ_i`，施加微小双边扰动 `ε = 1e-4`（建议在 `float64` 下做校验）：
$$g_i^{\text{num}} = \frac{L(\theta_i + \varepsilon) - L(\theta_i - \varepsilon)}{2\varepsilon}$$
对比解析梯度 `g_i^{\text{ana}}` 与 `g_i^{\text{num}}`，要求 `max(|g_ana - g_num|) < 1e-5`。这一步是小白排查手写公式 Bug 的“核武器”。

---

## 四、TODO #03 · 极简微自动求导（Mini-Autograd）实现细节

> **设计目标**：不用 `class Value`，用**显式 Tape（运算磁带）**讲透反向传播只是“记录每步小算子 + 逆序回放链式法则”。

### 1. 数据结构设计（纯函数 + 不可变 Tape）
- 每个中间值就是一个整数 ID `nid`，对应：
  - `values[nid]`: 前向算出的张量（或标量）；
  - `tape`: 列表，每项记录 `(out_id, in_ids, backward_fn)`，其中 `backward_fn(grad_out)` 返回与 `in_ids` 对应的局部梯度元组。
- **关键坑点（多路分叉梯度必须累加 `+=`）**：如果同一个节点 `x` 同时被两个分支使用（如 `y = x * x` 或残差 `y = x + f(x)`），反向传播时必须写成 `grads[in_id] = grads[in_id] + g_in`，**绝不能写成 `=` 覆盖**！

### 2. 核心反传引擎骨架（仅 ~25 行）
```python
def new_tape():
    return {"values": [], "ops": []}

def tape_const(tape, tensor):
    nid = len(tape["values"])
    tape["values"].append(tensor)
    return nid

def tape_add(tape, a_id, b_id):
    out_id = tape_const(tape, tape["values"][a_id] + tape["values"][b_id])
    # 注意广播维度还原：若 b 被广播，反传时须沿广播轴 sum 回原形状
    sa, sb = tape["values"][a_id].shape, tape["values"][b_id].shape
    def _bwd(g):
        return _unbroadcast(g, sa), _unbroadcast(g, sb)
    tape["ops"].append((out_id, (a_id, b_id), _bwd))
    return out_id

def tape_backward(tape, loss_id):
    grads = {i: torch.zeros_like(v) for i, v in enumerate(tape["values"])}
    grads[loss_id] = torch.ones_like(tape["values"][loss_id])
    for out_id, in_ids, bwd_fn in reversed(tape["ops"]):
        g_out = grads[out_id]
        for in_id, g_in in zip(in_ids, bwd_fn(g_out)):
            grads[in_id] = grads[in_id] + g_in  # 关键：分叉梯度必须累加！
    return grads
```

---

## 五、TODO #04 · 学习率调度与 AdamW 优化器实现细节

### 1. 线性 Warmup + 余弦退火（Cosine Annealing）精确公式
设总步数 `S`，预热步数 `W`（通常占 `3%–10%`），最大学习率 `lr_max`，最小学习率 `lr_min = 0.1 * lr_max`：
- 当 `step <= W`：`lr = lr_max * (step / W)`（稳住早期混乱梯度，防 Attention/Norm 炸飞）；
- 当 `step > W`：设进度 `p = (step - W) / (S - W) ∈ [0, 1]`，
  $$\text{lr}(t) = \text{lr}_{\min} + \frac{1}{2}(\text{lr}_{\max} - \text{lr}_{\min})\big(1 + \cos(\pi p)\big)$$

### 2. 为什么大模型几乎全用 AdamW 而不是 SGD 或旧 Adam？
纯函数实现 AdamW 状态更新（状态字典 `opt_state = {"step": 0, "m": {...}, "v": {...}}`）：
1. **一阶动量（惯性）**：$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$（默认 $\beta_1=0.9$，过滤单步噪声）；
2. **二阶矩（每参数自适应步长）**：$v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$（默认 $\beta_2=0.95$，小模型/LLM 比 0.999 更稳）；
3. **偏差修正**：$\hat{m}_t = m_t / (1-\beta_1^t)$，$\hat{v}_t = v_t / (1-\beta_2^t)$；
4. **解耦权重衰减（AdamW 的 “W” 核心区别）**：先直接衰减权重 $\theta \leftarrow \theta \cdot (1 - \text{lr} \cdot \lambda)$，**再**减去 $\text{lr} \cdot \hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon)$。
   - **关键细节**：**绝不对 1D 参数（Bias、RMSNorm/LayerNorm 的 `scale` 权重）施加 Weight Decay**！只对 2D 矩阵权重衰减，否则会破坏归一化层的缩放尺度。

---

## 六、本课过关自检清单
- [ ] 能不查资料说出四步心跳每一步的输入与输出张量形状；
- [ ] 手推 MLP 梯度通过有限差分校验（误差 `< 1e-5`）；
- [ ] 明白 `tape_backward` 中分叉节点为何必须 `+=` 及广播维如何 `_unbroadcast`；
- [ ] 跑通 5 组超参对照实验，肉眼确认「Warmup + Cosine + AdamW（1D 参数免衰减）」最稳收敛。
