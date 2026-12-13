# 第 03 课 · 手写极简微自动求导（Mini-Autograd），彻底看懂链式法则

> **所属阶段**：L0 · 破冰启蒙与训练四步心跳
> **课堂学习笔记（Q&A）**：[03_qa.md](../qa/03_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 看穿 `loss.backward()` 没有任何黑魔法，本质就是「前向录磁带（Tape）+ 逆序回放局部导数」；② 用不到 90 行零 `class` 纯函数写出支持广播与矩阵乘的自动求导引擎；③ 掌握多路分叉梯度累加（`+=`）与广播维度还原（`_unbroadcast`）两大底层核心细节。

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

    C3 --> WHY["为什么需要自动求导"]
    WHY --> W1["手推公式在百层残差网络中极易出错"]
    WHY --> W2["反向模式AD: 1次反传同时拿到全部百万参数梯度"]
    WHY --> W3["本质: Wengert Tape 运算磁带 + 链式法则"]

    C3 --> CORE["纯函数 Tape 引擎设计"]
    CORE --> CR1["values 列表: 每个节点是整数 ID -> Tensor"]
    CORE --> CR2["ops 磁带: 记录 (out_id, in_ids, bwd_fn)"]
    CORE --> CR3["前向执行时顺手把局部反传闭环压入 ops"]
    CORE --> CR4["逆序遍历 ops 就能保证拓扑顺序永不出错"]

    C3 --> TRAPS["两大底层致命细节"]
    TRAPS --> TR1["分叉/复用节点 (如残差 x+f(x)): 梯度必须累加 +="]
    TRAPS --> TR2["广播反传 (如 [B,H] + [H]): 必须沿广播轴 sum 还原"]
    TRAPS --> TR3["in-place 就地修改会毁掉前向缓存导致错梯度"]

    C3 --> VER["双重黄金验收"]
    VER --> V1["手算菱形图 y = x*x + 3*x 核对分叉累加"]
    VER --> V2["与 PyTorch autograd 逐参数比对误差 < 1e-6"]
```

---

## 二、为什么是「反向模式」而不是「正向模式」？

设一个模型有 $10^7$ 个参数 $\theta_1 \dots \theta_{10^7}$，但最终只有一个标量 Loss $L$：
- **有限差分 / 正向自动求导**：每次只能算 1 个参数对 $L$ 的偏导，算全量梯度要前向跑 $10^7$ 遍——完全不可用；
- **反向模式自动求导（Reverse-Mode AD / Backprop）**：从终点标量 $L$ 出发（初始梯度 $\frac{\partial L}{\partial L} = 1$），**沿计算图逆序回放 1 遍**，就能一次性同时拿到全部 $10^7$ 个参数的精确梯度！

### 手算菱形分叉图（证明为什么梯度必须累加 `+=`）
计算 $L = x \cdot x + 3x$ 在 $x = 2$ 处的导数：
1. **前向录磁带**：
   - `v0 = x = 2`
   - `v1 = v0 * v0 = 4`（依赖 `(v0, v0)`，局部导数 `(v0, v0) = (2, 2)`）
   - `v2 = 3 * v0 = 6`（依赖 `(v0,)`，局部导数 `(3,)`）
   - `v3 = v1 + v2 = 10`（依赖 `(v1, v2)`，局部导数 `(1, 1)`）
2. **逆序回放（`g[v3] = 1`）**：
   - 回放 `v3 = v1 + v2`：`g[v1] += 1`，`g[v2] += 1`；
   - 回放 `v2 = 3 * v0`：`g[v0] += 1 * 3 = 3`；
   - 回放 `v1 = v0 * v0`：`g[v0] += 1 * 2`（左分支）再 `+= 1 * 2`（右分支）→ **`g[v0] = 3 + 2 + 2 = 7`**！
3. **解析验算**：$\frac{d}{dx}(x^2 + 3x) = 2x + 3 = 2(2) + 3 = 7$，分毫不差！若误写成 `=` 覆盖，结果会错成 `2`！

---

## 三、核心实现细节：纯函数 Tensor Tape 引擎（`zero2hero/l0_mini_autograd.py`）

### 1. 广播维度还原 `_unbroadcast` 为什么必不可少？
在神经网络中，`z = x @ w + b` 里 `x @ w` 是 `[B, H]`，偏置 `b` 是 `[H]`。前向加法自动把 `b` 沿着第 0 维复制（广播）成了 `[B, H]`。
- **反传直觉**：既然 `b` 被复制了 `B` 份送进下游，下游 `B` 个样本的梯度就必须全部汇流加回 `b`（沿被广播的轴 `.sum()`），最终形状才能与原 `b` 精确匹配！

### 2. 完整纯函数 Mini-Autograd 实现（0 `class`，支持与 PyTorch 对齐）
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
    """把广播后的上游梯度精确归约回原张量形状。"""
    g = grad
    # 1. 先把多出来的前导维度（如 [B, H] 相对 [H] 多出的 B 维）全部求和消掉
    while g.ndim > len(target_shape):
        g = g.sum(dim=0)
    # 2. 再把原形状为 1 但被拉伸的维度求和并保留维数 (keepdim=True)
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

## 四、与 PyTorch Autograd 的自动化对齐验证

1. 构造同一个随机 `x: [8, 4]`、`y: [8]` 及 2 层 MLP 权重 `w1, b1, w2, b2`；
2. **路径 1（自研 Tape）**：用 `tape_matmul / tape_add / tape_relu / tape_cross_entropy` 搭前向并跑 `tape_backward`；
3. **路径 2（PyTorch 官方）**：开启 `requires_grad=True` 跑 `F.cross_entropy(...).backward()`；
4. **硬门槛**：4 个参数的 `max(|g_tape - g_torch|) < 1e-6`！通过后即可彻底信任自己对反向传播的理解。

---

## 五、常见踩坑与排雷表

| 故障症状 | 根因 | 修复手段 |
|---|---|---|
| 残差网络 `y = x + f(x)` 梯度偏小一半 | `grads[in_id] = g_in` 把另一路分支的梯度冲掉了 | 一律改用 `grads[in_id] = grads[in_id] + g_in` |
| 偏置 `b` 反传报 shape mismatch (`[B, H]` vs `[H]`) | 忘了对前向广播过的张量调用 `unbroadcast` | 所有支持广播的二元算子（`add/mul/sub/div`）反传必包 `unbroadcast` |
| 训完第 1 步后第 2 步内存暴涨、梯度叠加错乱 | 跨步复用了旧 `tape`（对应 PyTorch 中忘记 `zero_grad()`） | 每一步前向必须创建全新的 `new_tape()`，并在更新后清零梯度 |
| 前向改了缓存张量（如 `x += 1`）导致反传错数 | `bwd_fn` 闭包里引用的张量被就地篡改 | 坚持纯函数不可变张量，严禁在计算图中间做就地 `+= / relu_()` |

---

## 六、本课自测题
1. **原理题**：为什么 `reversed(tape["ops"])` 一定满足拓扑逆序，不需要额外写深度优先拓扑排序？
   - *参考要点*：每个算子只能在它的所有输入节点都算出后才被追加进 `ops`，因此 `ops` 天然就是一条合法的拓扑正序，直接 `reversed()` 即为合法拓扑逆序。
2. **内存直觉题**：为什么前向传播要占那么多显存（激活显存），而纯推理不需要？
   - *参考要点*：反传闭环必须记住前向中间结果（如 `tape_mul` 记 `a, b`、`tape_relu` 记 `mask`）；推理不需要反传，用 `torch.no_grad()` 关掉磁带录制即可立省激活显存。
3. **手写扩展题**：如果要给 Mini-Autograd 加一个 `tape_pow(tape, x_id, p)`（求 $x^p$），它的 `bwd_fn(g)` 应该返回什么？
   - *参考要点*：`lambda g: (g * p * (x ** (p - 1)),)`。
