# 第 03 课 · 手写极简微自动求导（Mini-Autograd），彻底看懂链式法则

> **所属阶段**：L0 · 破冰启蒙与训练四步心跳
> **课堂学习笔记（Q&A）**：[03_qa.md](../qa/03_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 看穿 `loss.backward()` 没有任何黑魔法，本质就是「前向录磁带（Tape）+ 逆序倒放」；② 用 `+0.001` 小数算术亲手算通「灵敏度（梯度）」与菱形分叉累加 `+=`；③ 用不到 90 行 0 `class` 纯函数写出支持广播还原（`_unbroadcast`）的自动求导引擎。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Autograd（自动求导）** | 引擎在前向计算时偷偷录下每步运算，最后一句 `.backward()` 自动算出全部参数的精确梯度 |
| **Tape（计算磁带）** | 前向录下每一步“谁生出了谁、怎么反传”的操作清单；反向只需把磁带从后往前倒放一遍 |
| **反向模式（Reverse-Mode）** | 从唯一终点 Loss 倒走 1 遍同时算出 1,000 万个参数的灵敏度，比逐个试的正向模式快 1,000 万倍 |
| **灵敏度（梯度 `grad`）** | 拧动某个参数 1 点点，终点 Loss 跟着放大变动几倍——正负号指方向、大小分主次 |
| **菱形分叉图 & `+=`** | 同一变量分两条路走完再汇合（如残差连接）；两路退回来的梯度必须累加 `+=`，严禁 `=` 覆盖 |
| **Broadcast / `_unbroadcast`** | 前向加法把 1 份偏置 `b` 自动复制给整批 `B` 条样本（广播）；反向必须沿复制轴求和还原成 `b` 的原形状 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C3["第03课: 极简 Mini-Autograd"]

    C3 --> WHY["为什么选反向模式"]
    WHY --> W1["1000万参数 -> 1个Loss标量"]
    WHY --> W2["正向模式需跑1000万遍 vs 反向倒放1遍全拿齐"]
    WHY --> W3["本质: Tape 录像磁带 + 链式法则"]

    C3 --> CORE["纯函数 Tape 引擎设计"]
    CORE --> CR1["values 列表: 每个节点是整数 ID -> Tensor"]
    CORE --> CR2["ops 磁带: 记录 (out_id, in_ids, bwd_fn)"]
    CORE --> CR3["前向执行时顺手把局部反传函数压入 ops"]
    CORE --> CR4["逆序遍历 ops 天然满足拓扑顺序"]

    C3 --> TRAPS["两大底层致命细节"]
    TRAPS --> TR1["分叉/复用节点 (如残差 x+f(x)): 梯度必须累加 +="]
    TRAPS --> TR2["广播反传 (如 [3,2] + [2]): 必须沿复制轴 sum 还原"]
    TRAPS --> TR3["前向必须留住中间数 -> 训练显存远大于推理"]

    C3 --> VER["双重黄金验收"]
    VER --> V1["+0.001手算菱形图 y = x*x + 3*x 核对 10 vs 7"]
    VER --> V2["与 PyTorch autograd 逐参数比对误差 < 1e-6"]
```

---

## 二、用最直白的小数算术，彻底看穿 4 个核心原理

### 1. 为什么是「反向模式」而不是「正向模式」？
想象一家 **1,000 万名员工**的大公司（模型的 1,000 万个权重 `w`），年底只算出唯一一个总分——**总利润 `Loss`**。老板想知道“每个员工多干 1%，总利润分别变多少”：
* **正向模式**：让 1 号员工动一下、从头跑到尾算 1 遍；再让 2 号员工动一下、重跑 1 遍……要跑 **1,000 万遍**，慢到地球毁灭！
* **反向模式（Backprop）**：从唯一终点 `Loss` 出发，沿录像磁带**从后往前倒走 1 遍**，一次性把全部 **1,000 万名员工**的灵敏度全算完——**快 1,000 万倍！**

### 2. 亲手用 `+0.001` 算懂「菱形分叉图」：为什么前向是 `10`，反向是 `7`？
看这个经典菱形公式 $L = x \cdot x + 3x$，取起点 **`x = 2`**（`x` 先分上下两路，最后相加汇合）：

```mermaid
flowchart LR
    X["起点 x = 2"] --> UP["上路: v1 = x * x = 4"]
    X --> DN["下路: v2 = 3 * x = 6"]
    UP --> SUM["汇合相加: L = v1 + v2 = 10"]
    DN --> SUM
```

**别晕！`10` 是“当前算出的数值”，`7` 是“灵敏度倍率（梯度）”，两者根本不是一回事！**
亲手把 `x` 从 `2` 轻轻推大 **`+0.001`** 变成 **`2.001`**，用小学算术验算：
* **上路 `v1 = x * x`**：`2 × 2 = 4` $\rightarrow$ `2.001 × 2.001 = 4.004001`（多涨 `+0.004` = **`4 倍`**）；
* **下路 `v2 = 3 * x`**：`3 × 2 = 6` $\rightarrow$ `3 × 2.001 = 6.003`（多涨 `+0.003` = **`3 倍`**）；
* **终点汇合 `L = v1 + v2`**：`10` $\rightarrow$ `10.007001`（一共多涨 `+0.007` = **`4 倍 + 3 倍 = 7 倍`**！）。

现在看磁带逆序回放（终点初始倍率永远是 `1`，因为 `L` 自己加 `0.001` 就是 `1 倍`）：
1. 回放 `v3 = v1 + v2`：`g[v1] += 1`，`g[v2] += 1`；
2. 回放 `v2 = 3 * v0`：`g[v0] += 1 × 3 = 3`；
3. 回放 `v1 = v0 * v0`：左分支 `g[v0] += 1 × 2`，右分支再 `+= 1 × 2` $\rightarrow$ **`g[v0] = 3 + 2 + 2 = 7`**！
> ⚠️ **若代码手抖把 `+=` 写成 `=` 覆盖，先到的 `+3` 就会被抹掉错成 `2`！**（大模型里的残差连接 `y = x + f(x)` 就是一个巨型菱形分叉图！）

### 3. 拿 `[3×2] + [2]` 真数字看穿广播与 `_unbroadcast`
假设一批有 `3` 句话，`x @ w` 算出 `[3 × 2]` 的表，但偏置 `b = [10, 20]` 只有 **1 份**（形状 `[2]`）：
* **前向广播**：PyTorch 自动把 `[10, 20]` 复制 3 行贴到 3 句话上相加；
* **反向 `_unbroadcast`**：3 句话各自退回来一份梯度，拼成 `[3 × 2]`，例如 `[[1, 2], [3, 4], [5, 6]]`；既然 3 句话共用了同一个 `b`，就必须把 3 行的梯度沿第 0 维**全部加回来**（`.sum(dim=0)`）$\rightarrow$ **`[1+3+5, 2+4+6] = [9, 12]`**，精确还原回 `[2]`！

### 4. 顺手秒懂：为什么「训练」比「推理」费那么多显存？
你看下面 `tape_mul` 的反传代码：`g * b` 和 `g * a`——想在倒放磁带时算出乘法梯度，**前向算完的中间数字 `a` 和 `b` 必须一直扣在显存里不能扔！** 几十层网络的中间结果全扣着就是“激活显存”；而纯推理（如 `ORLM`）不需要反传，用 `torch.no_grad()` 关掉录像机，算完一层扔一层，显存立刻暴省 5×~15×！

---

## 三、完整纯函数 Tensor Tape 引擎（`zero2hero/l0_mini_autograd.py`，0 `class`）

```python
import torch


def new_tape():
    """创建一条空的计算磁带（values 存前向张量，ops 存逆序反传闭环）。"""
    return {"values": [], "ops": []}


def tape_var(tape, tensor):
    """把一个输入或参数张量注册到磁带，返回整数节点 ID。"""
    nid = len(tape["values"])
    tape["values"].append(tensor.detach().clone())
    return nid


def unbroadcast(grad, target_shape):
    """把广播后的上游梯度精确求和归约回原张量形状。"""
    g = grad
    while g.ndim > len(target_shape):
        g = g.sum(dim=0)
    for axis, dim_sz in enumerate(target_shape):
        if dim_sz == 1 and g.shape[axis] > 1:
            g = g.sum(dim=axis, keepdim=True)
    return g


def tape_add(tape, a_id, b_id):
    a, b = tape["values"][a_id], tape["values"][b_id]
    out_id = tape_var(tape, a + b)
    sa, sb = a.shape, b.shape
    tape["ops"].append((out_id, (a_id, b_id), lambda g: (unbroadcast(g, sa), unbroadcast(g, sb))))
    return out_id


def tape_mul(tape, a_id, b_id):
    a, b = tape["values"][a_id], tape["values"][b_id]
    out_id = tape_var(tape, a * b)
    sa, sb = a.shape, b.shape
    tape["ops"].append((out_id, (a_id, b_id), lambda g: (unbroadcast(g * b, sa), unbroadcast(g * a, sb))))
    return out_id


def tape_matmul(tape, a_id, b_id):
    a, b = tape["values"][a_id], tape["values"][b_id]
    out_id = tape_var(tape, a @ b)
    tape["ops"].append((out_id, (a_id, b_id), lambda g: (g @ b.T, a.T @ g)))
    return out_id


def tape_relu(tape, x_id):
    x = tape["values"][x_id]
    out_id = tape_var(tape, torch.clamp(x, min=0.0))
    mask = (x > 0.0).to(x.dtype)
    tape["ops"].append((out_id, (x_id,), lambda g: (g * mask,)))
    return out_id


def tape_cross_entropy(tape, logits_id, targets):
    logits = tape["values"][logits_id]
    shifted = logits - logits.max(dim=-1, keepdim=True).values
    lse = torch.log(torch.exp(shifted).sum(dim=-1, keepdim=True))
    log_p = shifted - lse
    probs = torch.exp(log_p)
    bsz = logits.shape[0]
    loss = -log_p[torch.arange(bsz, device=logits.device), targets].mean()
    out_id = tape_var(tape, loss)

    def _bwd(g_scalar):
        dl = probs.clone()
        dl[torch.arange(bsz, device=logits.device), targets] -= 1.0
        return ((dl / float(bsz)) * g_scalar,)

    tape["ops"].append((out_id, (logits_id,), _bwd))
    return out_id


def tape_backward(tape, loss_id):
    """逆序回放磁带，一次遍历同时产出全部节点的精确梯度。"""
    grads = [torch.zeros_like(v) for v in tape["values"]]
    grads[loss_id] = torch.ones_like(tape["values"][loss_id])
    for out_id, in_ids, bwd_fn in reversed(tape["ops"]):
        g_out = grads[out_id]
        for in_id, g_in in zip(in_ids, bwd_fn(g_out)):
            grads[in_id] = grads[in_id] + g_in  # 严禁覆盖，必须累加！
    return grads
```

---

## 四、常见踩坑与排雷表

| 故障症状 | 根因 | 修复手段 |
|---|---|---|
| 残差网络 `y = x + f(x)` 梯度偏小一半 | `grads[in_id] = g_in` 把另一路分支的梯度冲掉了 | 一律改用 `grads[in_id] = grads[in_id] + g_in` |
| 偏置 `b` 反传报 shape mismatch (`[B, H]` vs `[H]`) | 忘了对前向广播过的张量调用 `unbroadcast` | 所有支持广播的二元算子（`add/mul/sub/div`）反传必包 `unbroadcast` |
| 第 2 步起内存暴涨、梯度叠加错乱 | 跨步复用了旧 `tape`（对应 PyTorch 中忘记 `zero_grad()`） | 每一步前向必须创建全新的 `new_tape()`，并在更新后清零梯度 |
| 前向改了缓存张量（如 `x += 1`）导致反传错数 | `bwd_fn` 闭包里引用的张量被就地篡改 | 坚持纯函数不可变张量，严禁在计算图中间做就地 `+= / relu_()` |

---

## 五、本课自测题
1. **手算题**：把上面的菱形函数换成 $L = x \cdot x + 5x$，在 `x = 3` 处前向数值是多少？反向梯度（灵敏度）是多少？
   - *参考要点*：前向数值 `3×3 + 5×3 = 24`；反向梯度 `2×3 + 5 = 11`（`x` 增 `+0.001`，`L` 增约 `+0.011`）。
2. **原理题**：为什么 `reversed(tape["ops"])` 一定满足拓扑逆序，不需要额外写深度优先排序？
   - *参考要点*：每个算子只能在它的所有输入节点都算出后才追加进 `ops`，因此 `ops` 天然是拓扑正序，直接倒序遍历即为合法拓扑逆序。
3. **扩展题**：如果要给 Mini-Autograd 加一个 `tape_pow(tape, x_id, p)`（求 $x^p$），它的 `bwd_fn(g)` 应该返回什么？
   - *参考要点*：`lambda g: (g * p * (x ** (p - 1)),)`。
