# 第 02 课 · 纯张量手写「前向 → Loss → 反向梯度 → 梯度下降」四步心跳

> **所属阶段**：L0 · 破冰启蒙与训练四步心跳
> **课堂学习笔记（Q&A）**：[02_qa.md](../qa/02_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 不借助任何 `nn.Module` 与 `loss.backward()` 黑盒，用纯张量写出完整的 2 层神经网络训练循环；② 亲手算懂一个极简数字算例的梯度流动；③ 掌握工业界通用的「双边有限差分梯度校验」法，100% 确认自己没推错公式。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Forward / Backward** | Forward（前向）：拿当前权重算预测值；Backward（反向）：从扣分 Loss 倒推每个权重该调大还是调小 |
| **Cache（前向缓存）** | 前向计算时顺手记下的中间结果账本，专门留给反向传播算梯度使用 |
| **Logits / Softmax** | Logits = 模型给每个候选类别打的原始分（可正可负）；Softmax = 把原始分折算成总和 100% 的概率 |
| **ReLU / 非线性激活** | `max(0, z)`（正数放行、负数切平为 0），用来把线性空间“折弯”，否则叠 100 层也只是一条直线 |
| **矩阵转置（`.T`）** | 把表格沿对角线翻个面（行变列），反向传播中用于让误差沿着同一张权重路网原路倒车退回上一层 |
| **Kaiming 初始化** | 按 $\sqrt{2/D_{\text{in}}}$ 随机初始化权重，打破“全 0 克隆人死锁”并稳住前向信号幅度 |
| **双边有限差分** | 把参数分别轻轻 `+ε` 和 `-ε` 测 Loss 真实变化斜率，用来 100% 验收手推梯度有没有写错 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C2["第02课: 纯张量四步训练心跳"]

    C2 --> INIT["第一步之前: 权重初始化"]
    INIT --> I1["全0初始化死锁: 所有神经元梯度相同永不分化"]
    INIT --> I2["Kaiming He: std = sqrt(2 / D_in) 保前向方差"]
    INIT --> I3["Bias 设为 0, 权重存为纯字典 dict"]

    C2 --> FWD["心跳1: Forward 前向猜测"]
    FWD --> F1["线性层1: z1 = x @ w1 + b1 [B, H]"]
    FWD --> F2["非线性 ReLU: a1 = max(0, z1) 打破线性叠加"]
    FWD --> F3["线性层2: logits = a1 @ w2 + b2 [B, C]"]
    FWD --> F4["必须缓存 cache = {x, z1, a1} 供反传使用"]

    C2 --> LOSS["心跳2: Loss 数值稳定算错"]
    LOSS --> LS1["先减行最大值 shifted = logits - max(logits)"]
    LOSS --> LS2["防 exp(800) 上溢成 Inf/NaN"]
    LOSS --> LS3["交叉熵 = -log P(正确类别) 的样本均值"]

    C2 --> BWD["心跳3: Manual Backward 责任归因"]
    BWD --> B1["Softmax+CE 合并导数: dlogits = (probs - one_hot)/B"]
    BWD --> B2["矩阵乘反传口诀: 左转置乘右 / 右乘左转置"]
    BWD --> B3["ReLU 反传: 仅 z1 > 0 通道放行梯度"]

    C2 --> UPD["心跳4: Step 更新与梯度校验"]
    UPD --> U1["纯函数更新: w_new = w - lr * grad"]
    UPD --> U2["双边有限差分: (L(w+e)-L(w-e)) / (2e)"]
    UPD --> U3["float64 校验 max_abs_err < 1e-5 才放行"]
```

---

## 二、生活直觉 + 2 分钟手算极简算例

想象你在蒙眼调一台烤面包机的两个旋钮 `w1, w2`，目标是把烤出的温度调到 `y = 10`：
1. **Forward（猜一次）**：当前 `x = 2, w = 3` → 预测 `y_hat = x * w = 6`；
2. **Loss（算错多少）**：误差 $L = \frac{1}{2}(\hat{y} - y)^2 = \frac{1}{2}(6 - 10)^2 = 8$；
3. **Backward（谁该背锅、朝哪拧）**：
   $$\frac{\partial L}{\partial \hat{y}} = \hat{y} - y = -4, \quad \frac{\partial L}{\partial w} = \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial w} = (-4) \times 2 = -8$$
   梯度是 `-8`（负值），说明**把 `w` 调大**，Loss 会下降！
4. **Step（小步纠偏）**：取学习率 `lr = 0.1`，更新 $w_{\text{new}} = 3 - 0.1 \times (-8) = 3.8$。下一轮预测 `2 * 3.8 = 7.6`，误差瞬间从 `8` 降到 `2.88`！

**大模型的千亿参数训练，本质上就是把上面这 4 步同时对千亿个旋钮一起做。**

---

## 三、张量形状全链路追踪（牢记矩阵维度！）

设批量大小 `B`、输入特征维 `D_in`、隐藏层宽度 `H`、类别数 `C`：

| 阶段 | 表达式 | 张量形状 | 关键说明 |
|---|---|---|---|
| 输入与标签 | `x`, `y` | `[B, D_in]`, `[B]` | `y` 为类别整数索引 `0..C-1` |
| 隐藏线性层 | `z1 = x @ w1 + b1` | `[B, H]` | `w1:[D_in, H]`, `b1:[H]` 沿 batch 广播 |
| 隐藏激活 | `a1 = clamp(z1, 0)` | `[B, H]` | 去掉 ReLU 则两层矩阵可合并成单层线性，丧失拟合曲线能力 |
| 输出打分 | `logits = a1 @ w2 + b2` | `[B, C]` | 未归一化原始分数（可正可负） |
| 输出层梯度 | `dlogits = (probs - one_hot) / B` | `[B, C]` | 除以 `B` 对应 Loss 取了 `.mean()` |
| 第 2 层权重梯度 | `dw2 = a1.T @ dlogits` | `[H, C]` | 形状必与 `w2` 完全一致 |
| 传回隐藏层 | `da1 = dlogits @ w2.T` | `[B, H]` | 形状必与 `a1` 完全一致 |
| 过 ReLU 门 | `dz1 = da1 * (z1 > 0)` | `[B, H]` | 死掉的神经元（`z1 <= 0`）本步梯度归 0 |
| 第 1 层权重梯度 | `dw1 = x.T @ dz1` | `[D_in, H]` | 形状必与 `w1` 完全一致 |

> **矩阵反传防错口诀**：如果前向是 `Y = A @ B`，那么反向求 `dA` 一定把 `B.T` 放右边（`dY @ B.T`），求 `dB` 一定把 `A.T` 放左边（`A.T @ dY`）——**只看维度能否对齐就能 100% 推出顺序**！

---

## 四、完整纯函数实现代码（`zero2hero/l0_heartbeat.py` 核心骨架，0 `class`）

```python
import math
import torch


def init_mlp_params(d_in, hidden, num_classes, seed=42, dtype=torch.float32):
    """Kaiming/He 初始化：防止深层方差塌缩或对称性死锁。"""
    g = torch.Generator().manual_seed(int(seed))
    w1 = torch.randn((d_in, hidden), generator=g, dtype=dtype) * math.sqrt(2.0 / d_in)
    b1 = torch.zeros((hidden,), dtype=dtype)
    w2 = torch.randn((hidden, num_classes), generator=g, dtype=dtype) * math.sqrt(2.0 / hidden)
    b2 = torch.zeros((num_classes,), dtype=dtype)
    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2}


def forward_mlp(x, params):
    """心跳 1：前向猜测，并显式返回反传所需的不可变缓存。"""
    z1 = x @ params["w1"] + params["b1"]
    a1 = torch.clamp(z1, min=0.0)
    logits = a1 @ params["w2"] + params["b2"]
    return logits, {"x": x, "z1": z1, "a1": a1}


def cross_entropy_stable(logits, y):
    """心跳 2：数值稳定 Softmax + 交叉熵（先减行最大值防 exp 上溢）。"""
    shifted = logits - logits.max(dim=-1, keepdim=True).values
    lse = torch.log(torch.exp(shifted).sum(dim=-1, keepdim=True))
    log_probs = shifted - lse
    probs = torch.exp(log_probs)
    loss = -log_probs[torch.arange(logits.shape[0], device=logits.device), y].mean()
    return loss, probs


def backward_mlp(cache, probs, y, params):
    """心跳 3：显式手推全参数解析梯度（零 autograd 黑盒）。"""
    bsz = probs.shape[0]
    dlogits = probs.clone()
    dlogits[torch.arange(bsz, device=probs.device), y] -= 1.0
    dlogits = dlogits / float(bsz)

    dw2 = cache["a1"].T @ dlogits
    db2 = dlogits.sum(dim=0)
    da1 = dlogits @ params["w2"].T
    dz1 = da1 * (cache["z1"] > 0.0).to(da1.dtype)
    dw1 = cache["x"].T @ dz1
    db1 = dz1.sum(dim=0)
    return {"w1": dw1, "b1": db1, "w2": dw2, "b2": db2}


def sgd_update(params, grads, lr):
    """心跳 4：纯函数参数更新，返回新字典不原地篡改旧快照。"""
    return {k: (params[k] - float(lr) * grads[k]).detach() for k in params}


def finite_diff_grad_check(x, y, params, eps=1e-5):
    """在 float64 下用双边有限差分逐元素校验解析梯度，误差须 < 1e-5。"""
    p64 = {k: v.to(torch.float64).clone() for k, v in params.items()}
    x64 = x.to(torch.float64)
    logits, cache = forward_mlp(x64, p64)
    _, probs = cross_entropy_stable(logits, y)
    ana = backward_mlp(cache, probs, y, p64)

    max_err = 0.0
    for name, tensor in p64.items():
        flat_p = tensor.reshape(-1)
        flat_a = ana[name].reshape(-1)
        for i in range(flat_p.numel()):
            old = float(flat_p[i].item())
            flat_p[i] = old + eps
            lp, _ = cross_entropy_stable(forward_mlp(x64, p64)[0], y)
            flat_p[i] = old - eps
            lm, _ = cross_entropy_stable(forward_mlp(x64, p64)[0], y)
            flat_p[i] = old
            num_g = float((lp - lm).item()) / (2.0 * eps)
            max_err = max(max_err, abs(num_g - float(flat_a[i].item())))
    return max_err
```

---

## 五、常见踩坑与排雷表

| 报错或异常现象 | 根因 | 排查与修复 |
|---|---|---|
| Loss 第 1 步就变成 `NaN` | 直接对原始 `logits` 算 `exp(logits)`，大数溢出成 `Inf / Inf = NaN` | 永远先做 `shifted = logits - logits.max(dim=-1, keepdim=True).values` |
| 所有神经元学出完全一样的权重 | 把 `w1, w2` 初始化为全 0 | 矩阵权重用 Kaiming 随机初始化，只有偏置 `b` 可以全 0 |
| 梯度校验误差一直是 10 倍或 `B` 倍 | 忘了 `dlogits` 要除以 `B`（Loss 是 `.mean()` 不是 `.sum()`） | 检查 Loss 求平均时，`dlogits` 必须除以 `float(bsz)` |
| `float32` 梯度校验偶尔报 `1e-3` 误差 | `float32` 只有 ~7 位有效数字，`lp - lm` 相减发生大数吃小数 | 梯度校验务必升精度到 `torch.float64` 并取 `eps = 1e-5` |

---

## 六、本课自测题
1. **推导题**：为什么去掉 `ReLU` 激活函数后，把 10 层 `z = x @ W + b` 堆在一起也拟合不了弯弯曲曲的非线性边界？
   - *参考要点*：线性变换的复合仍是单次线性变换 $(x W_1) W_2 = x (W_1 W_2)$，必须靠 ReLU/SiLU 等非线性函数折叠空间。
2. **代码题**：如果某个神经元在所有训练样本上都有 `z1 < 0`，它的 `dw1` 会发生什么现象？
   - *参考要点*：`dz1` 恒为 0，权重永不更新（俗称 **Dying ReLU 死神经元**）；现代大模型改用 **SiLU / GELU** 缓解此问题。
3. **验证题**：为什么双边有限差分 $\frac{L(\theta+\varepsilon)-L(\theta-\varepsilon)}{2\varepsilon}$ 比单边 $\frac{L(\theta+\varepsilon)-L(\theta)}{\varepsilon}$ 精确得多？
   - *参考要点*：泰勒展开中二阶误差项 $O(\varepsilon^2)$ 在双边相减时互相抵消，截断误差从 $O(\varepsilon)$ 降到 $O(\varepsilon^2)$。
