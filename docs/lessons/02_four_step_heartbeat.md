# 第 02 课 · 纯张量手写「前向 → Loss → 反向梯度 → 梯度下降」四步心跳

> **所属阶段**：L0 · 破冰启蒙与训练四步心跳
> **课堂学习笔记（Q&A）**：[02_qa.md](../qa/02_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 不借助任何 `nn.Module` 与 `loss.backward()` 黑盒，用纯张量写出完整的 2 层神经网络训练循环；② 用具体小数字手算懂四步心跳、Softmax 防爆炸与矩阵转置倒车退锅；③ 掌握「双边有限差分梯度校验」，100% 确认自己没推错公式。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Forward / Backward** | Forward（前向）：拿当前权重算预测值；Backward（反向）：从扣分 Loss 倒推每个权重该调大还是调小 |
| **Cache（前向缓存）** | 前向计算时顺手记下的中间结果账本，专门留给反向传播算梯度使用 |
| **Logits / Softmax** | Logits = 模型给每个候选类别打的原始裸分（可正可负）；Softmax = 把裸分折算成总和 100% 的概率 |
| **ReLU / 非线性激活** | `max(0, z)`（正数放行、负数切平为 0），用来把平直的线性空间“折弯”，否则叠 100 层也只是一条直线 |
| **矩阵转置（`.T`）** | 把表格沿对角线翻个面（行变列），反向传播中用于让误差沿着同一张权重路网原路倒车退回上一层 |
| **Kaiming 初始化** | 按 $\sqrt{2/D_{\text{in}}}$ 随机初始化权重，打破“全 0 克隆人死锁”并稳住前向信号幅度 |
| **双边有限差分** | 把参数分别轻轻 `+ε` 和 `-ε` 测 Loss 真实变化斜率，用来 100% 验收手推梯度有没有写错 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C2["第02课: 纯张量四步训练心跳"]

    C2 --> INIT["第一步之前: 权重初始化"]
    INIT --> I1["全0初始化死锁: 所有神经元变克隆人永不分化"]
    INIT --> I2["Kaiming He: std = sqrt(2 / D_in) 保前向方差"]
    INIT --> I3["Bias 设为 0, 权重存为纯字典 dict"]

    C2 --> FWD["心跳1: Forward 前向猜测"]
    FWD --> F1["线性层1: z1 = x @ w1 + b1 [B, H]"]
    FWD --> F2["非线性 ReLU: a1 = max(0, z1) 打破线性叠加"]
    FWD --> F3["线性层2: logits = a1 @ w2 + b2 [B, C]"]
    FWD --> F4["必须缓存 cache = {x, z1, a1} 供反传使用"]

    C2 --> LOSS["心跳2: Loss 数值稳定算错"]
    LOSS --> LS1["先减行最大值 shifted = logits - max(logits)"]
    LOSS --> LS2["防 exp(1000) 上溢成 Inf/NaN"]
    LOSS --> LS3["交叉熵 = -log P(正确类别) 的样本均值"]

    C2 --> BWD["心跳3: Manual Backward 责任归因"]
    BWD --> B1["Softmax+CE 合并导数: dlogits = (probs - one_hot)/B"]
    BWD --> B2["矩阵乘反传: 沿原路网转置 .T 倒车退锅"]
    BWD --> B3["ReLU 反传: 仅 z1 > 0 通道放行梯度"]

    C2 --> UPD["心跳4: Step 更新与梯度校验"]
    UPD --> U1["纯函数更新: w_new = w - lr * grad"]
    UPD --> U2["双边有限差分: (L(w+e)-L(w-e)) / (2e)"]
    UPD --> U3["float64 校验 max_abs_err < 1e-5 才放行"]
```

---

## 二、拿具体小数字手算 4 个最核心机制（彻底去虚！）

### 1. 四步训练心跳极简手算（调烤面包机旋钮 `w`，目标温度 `y = 10`）
1. **Forward（猜一次）**：当前输入 `x = 2`、旋钮 `w = 3` $\rightarrow$ 预测温度 `y_hat = 2 × 3 = ` **`6`**；
2. **Loss（算错多少）**：扣分 $L = \frac{1}{2}(6 - 10)^2 = \mathbf{8.0}$；
3. **Backward（谁该背锅、朝哪拧）**：
   $$\frac{\partial L}{\partial \hat{y}} = 6 - 10 = -4, \quad \frac{\partial L}{\partial w} = (-4) \times 2 = \mathbf{-8}$$
   梯度是 **`-8`**（负数），说明把 `w` 调大，扣分就会狂降！
4. **Step（小步纠偏）**：取步长 `lr = 0.1`，更新 `w_new = 3 - 0.1 × (-8) = ` **`3.8`**！
   下一轮预测 `2 × 3.8 = 7.6`，扣分瞬间从 `8.0` 砸到 **`2.88`**！大模型的千亿参数训练，本质就是把这 4 步同时对千亿个旋钮一起做。

### 2. 为什么绝不能把权重 `w` 全初始化成 `0`？
假如隐藏层有 2 个神经元，初始权重都是 `0`：前向算出来两者输出完全一样（都是 `0`），反向传回来的梯度也完全一样——它们变成了**一模一样的克隆双胞胎**！训练 1 万步后依然长得完全相同，买了 1000 个神经元其实只相当于 1 个！所以必须用 `Kaiming` 随机数打破对称，只允许偏置 `b` 全 `0`。

### 3. Softmax 先减最大值：拿 `[1000, 1001]` 一算就懂！
* ❌ **直接算 `exp([1000, 1001])`**：$e^{1000}$ 远超浮点数天花板，直接变成 **`[Inf, Inf]`** $\rightarrow$ `Inf / Inf = NaN`（整机炸废！）；
* ✅ **先减去本行最大值 `1001`**，变成 **`[-1, 0]`**：
  * $e^{-1} = 0.368$，$e^0 = 1.000$，相加 `1.368`；
  * 概率 = `[0.368/1.368, 1.000/1.368] = ` **`[26.9%, 73.1%]`** —— 数学结果与原值 100% 严格相等，且指数最大只能到 $e^0 = 1$，永不溢出！

### 4. 双边有限差分校验：拿 $L(w) = w^2$ 在 `w = 3` 验算一遍！
怎么 100% 确认自己手推的反向公式没写错？直接把 `w = 3` 往右轻轻挪 `+0.01`、往左挪 `-0.01` 测真实斜率：
* 往右：$L(3.01) = 3.01^2 = 9.0601$；往左：$L(2.99) = 2.99^2 = 8.9401$；
* 实测斜率 = `(9.0601 - 8.9401) ÷ (2 × 0.01) = 0.12 ÷ 0.02 = ` **`6.0000`**（正好等于真实导数 `2 × 3 = 6`！）。
只要手推解析梯度与实测斜率之差 `< 1e-5`，你的反向代码就 100% 无 Bug！

---

## 三、看懂矩阵乘法与 `.T` 转置的直白物理画面 + 形状追踪表

* **前向 `X @ W` 到底在干嘛？** 想象成 **“多岗位综合打分表”**：左边 `X` 是 `B` 个人的 `[身高, 力量]`，右边 `W` 的每一列是一套打分配方（篮球队偏身高 `0.8/0.2`、举重队偏力量 `0.1/0.9`），一乘就一口气把所有人按多套标准全打出分！
* **反向 `.T` 转置到底在干嘛？** 想象成 **“沿同一张路网倒车退锅”**：前向 `Y = A @ W` 顺着路网 `W [2, 3]` 把信号从 2 维送到 3 维；反向已知 3 维误差 `dY [B, 3]`，要原路退回 2 维，路网表格必须翻个面成 `W.T [3, 2]` 才能对得上维度：`[B, 3] @ [3, 2] → [B, 2]`！

| 阶段 | 表达式 | 张量形状 | 一句话说明 |
|---|---|---|---|
| 输入与标签 | `x`, `y` | `[B, D_in]`, `[B]` | `y` 为类别整数编号 `0..C-1` |
| 隐藏线性层 | `z1 = x @ w1 + b1` | `[B, H]` | `w1:[D_in, H]`，`b1:[H]` 自动广播到每行 |
| 隐藏激活 | `a1 = clamp(z1, 0)` | `[B, H]` | 负数压 0 折弯空间；去掉则两层矩阵会塌回 1 层直线 |
| 输出打分 | `logits = a1 @ w2 + b2` | `[B, C]` | 原始裸分（可正可负） |
| 输出层梯度 | `dlogits = (probs - one_hot) / B` | `[B, C]` | 预测概率减标准答案，除以 `B` 对应 `.mean()` |
| 第 2 层权重梯度 | `dw2 = a1.T @ dlogits` | `[H, C]` | 中间批量维 `B` 对消累加，形状必等于 `w2` |
| 误差倒车退回 | `da1 = dlogits @ w2.T` | `[B, H]` | 沿 `w2` 翻面原路退回，形状必等于 `a1` |
| 过 ReLU 闸门 | `dz1 = da1 * (z1 > 0)` | `[B, H]` | 前向关死（`z1 <= 0`）的神经元本步不背锅（梯度为 0） |
| 第 1 层权重梯度 | `dw1 = x.T @ dz1` | `[D_in, H]` | 形状必与 `w1` 完全一致 |

---

## 四、完整纯函数实现代码（`zero2hero/l0_heartbeat.py` 核心骨架，0 `class`）

```python
import math
import torch


def init_mlp_params(d_in, hidden, num_classes, seed=42, dtype=torch.float32):
    """Kaiming/He 初始化：打破全 0 克隆死锁并稳住前向方差。"""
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
| Loss 第 1 步就变成 `NaN` | 直接算 `exp(logits)`，大数溢出成 `Inf / Inf = NaN` | 永远先减行最大值 `shifted = logits - logits.max(...)` |
| 所有神经元学出完全一样的权重 | 把 `w1, w2` 初始化为全 0 | 矩阵权重用 Kaiming 随机初始化，只有偏置 `b` 可以全 0 |
| 梯度校验误差一直是 `B` 倍 | 忘了 `dlogits` 要除以 `B`（Loss 是 `.mean()` 不是 `.sum()`） | 检查 Loss 求平均时，`dlogits` 必须除以 `float(bsz)` |
| `float32` 梯度校验偶尔报 `1e-3` 误差 | `float32` 只有 ~7 位有效数字，`lp - lm` 相减发生大数吃小数 | 梯度校验务必升精度到 `torch.float64` 并取 `eps = 1e-5` |

---

## 六、本课自测题
1. **手算题**：如果 `logits = [500, 500]`，先减最大值再算 Softmax，两个类别的概率各是多少？
   - *参考要点*：减 `500` 得 `[0, 0]`，$e^0 = 1$，概率各为 **`50% / 50%`**（若不减最大值会直接溢出 `NaN`）。
2. **代码题**：如果某个神经元在所有训练样本上都有 `z1 < 0`，它的 `dw1` 会发生什么现象？
   - *参考要点*：`dz1` 恒为 `0`，权重永不更新（俗称 **Dying ReLU 死神经元**）；现代大模型改用 **SiLU / GELU** 缓解此问题。
3. **形状题**：前向 `logits = a1 @ w2`，已知 `a1` 形状 `[4, 16]`、`dlogits` 形状 `[4, 3]`，请用维度对消直接写出 `dw2` 和 `da1` 的乘法顺序！
   - *参考要点*：`dw2 = a1.T @ dlogits`（`[16, 4] @ [4, 3] → [16, 3]`）；`da1 = dlogits @ w2.T`（`[4, 3] @ [3, 16] → [4, 16]`）。
