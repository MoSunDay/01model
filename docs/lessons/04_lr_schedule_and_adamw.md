# 第 04 课 · 训练动态可视化：Warmup、Cosine 衰减、AdamW 与 Batch Size

> **所属阶段**：L0 · 破冰启蒙与训练四步心跳（本阶段收官课）
> **课堂学习笔记（Q&A）**：[04_qa.md](../qa/04_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 亲手写出工业级 Linear Warmup + Cosine 衰减调度器与纯函数 AdamW；② 彻底懂 Adam 与 AdamW 的本质区别、为什么大模型常用 `beta2 = 0.95`、为什么 1D 参数绝不能做 Weight Decay；③ 掌握 5 组受控对比实验读图技能，看懂 Loss 曲线背后的物理状态。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **LR（学习率）** | Learning Rate，每次拧旋钮时的步子大小（油门刻度）：太大震飞，太小蜗牛爬 |
| **朴素 SGD** | Stochastic Gradient Descent：随机抽一小把样本 + 算梯度 + 用固定步子 `w - lr*g` 往下走（零外挂原版） |
| **Warmup + Cosine** | Warmup（热身）：前 5% 步从 0 慢慢拉高学习率防冷启动踢飞；Cosine（余弦衰减）：中后期按波浪线温柔减速沉进谷底 |
| **AdamW（`m / v / W`）** | 给每个参数配惯性重球 `m`（滤波）+ 独立变速箱 `v`（高频降速、冷门提速）+ 解耦权重衰减 `W`（轻拉 2D 权重防死背） |
| **`beta1 / beta2` & 偏差修正** | 记忆长度旋钮（`0.9` 记 ~10 步，`0.95` 记 ~20 步抗尖刺）；除以 `1-beta^t` 补救前几步初值为 0 导致的缩水 |
| **Batch Size & 全局梯度裁剪** | Batch = 每拧一次旋钮同时看几道题；全局裁剪按总长度等比缩放，保方向不变、单步不超红线 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C4["第04课: 学习率调度与 AdamW"]

    C4 --> LR["学习率调度 Schedule"]
    LR --> LR1["Linear Warmup: 前3%-10%步从0爬升稳起步"]
    LR --> LR2["Cosine Decay: 中期快降 / 尾声慢滑入宽平谷底"]
    LR --> LR3["lr_min = 0.1 * lr_max 保留尾声微调能力"]

    C4 --> OPT["零黑盒手写 AdamW"]
    OPT --> O1["一阶动量 m (beta1=0.9): 过滤单步噪声保持惯性"]
    OPT --> O2["二阶矩 v (beta2=0.95): 自适应每参数步长"]
    OPT --> O3["偏差修正: 除以 (1-beta^t) 纠正早期偏0估计"]
    OPT --> O4["解耦衰减 W: 只衰2D矩阵, 1D偏置/Norm免衰减"]

    C4 --> CLIP["全局梯度裁剪与 Batch Size"]
    CLIP --> CL1["全局 L2 Norm 裁剪: 保方向不变只缩步长"]
    CLIP --> CL2["Batch 越大 -> 梯度方差越小 -> 可配更大 LR"]
    CLIP --> CL3["Batch 过小易震荡 / 过大易落入尖锐过拟合谷"]

    C4 --> LAB["5组受控对比读图实验"]
    LAB --> LB1["过大学习率 -> 剧烈震荡甚至发散"]
    LAB --> LB2["无 Warmup -> 前50步出现梯度尖刺破坏初始结构"]
    LAB --> LB3["Warmup+Cosine+AdamW -> 最快且验证泛化最稳"]
```

---

## 二、为什么「固定学习率 + 朴素 SGD」训不动大模型？

1. **不同参数坡度差一万倍**：Embedding 层某些冷门词 100 步才收到一次梯度，而高频词和输出头每步都被狂轰滥炸。固定学习率对冷门词太小（学不动），对高频词又太大（直接炸飞）。
2. **早期方向极不稳定**：随机初始化刚开训时，网络输出一团糟，前几十步的梯度充满误导噪声；此时直接用峰值学习率迈大步，很容易把模型冲进极差区域（尤其 Transformer 的注意力层）。
3. **终点需要“宽平谷底”**：训练尾声如果步子还很大，参数会在极小值两侧反复横跳；缓慢退火才能沉进宽而平的谷底——宽谷底意味着测试集稍微偏移一点，Loss 也不会暴涨（泛化更好）。

---

## 三、核心实现细节：Warmup+Cosine、全局裁剪与纯函数 AdamW

### 1. 为什么 AdamW 里的 “W” 如此关键？
- **老式 Adam + L2 正则**：把 $\lambda \theta$ 加进梯度 $g$，再被 $\sqrt{v_t}$ 除掉——结果梯度大的权重衰减变弱、梯度小的权重衰减变强，正则化完全失真！
- **AdamW（Decoupled Weight Decay）**：把权重衰减从自适应步长里**彻底解耦**出来：先统一按比例收缩权重 $\theta \leftarrow \theta (1 - \text{lr} \cdot \lambda)$，**再**执行自适应梯度步。
- **两条生产铁律**：
  1. **1D 参数免衰减**：`ndim < 2` 的张量（所有 `bias`、`RMSNorm/LayerNorm` 的 `weight`）强制设 `weight_decay = 0.0`，防止归一化层缩放尺度被错误压扁；
  2. **大模型常用 `beta2 = 0.95`（而非 PyTorch 默认 `0.999`）**：`0.999` 记忆长达 1000 步，当训练中遇到单次数据尖刺（loss spike）时二阶矩恢复极慢；`0.95` 响应快、抗尖刺能力更强。

### 2. 全局梯度裁剪为什么不能写成 `clamp(-1, 1)`？
- **错误写法**：逐元素截断 `g.clamp(-1, 1)` 会改变梯度向量的**方向**（把原本指向东北的向量硬掰成正东北 45°）；
- **正确写法（Global L2 Norm Clipping）**：算出全模型所有参数拼接后的总欧氏范数 $\|g\|_2 = \sqrt{\sum_k \|g_k\|_2^2}$；若 $\|g\|_2 > \text{max\_norm}$，给**全部梯度乘以同一个缩放系数** `scale = max_norm / (total_norm + 1e-6)`——**严格保持下降方向不变，只缩短单步跨度**！

### 3. 完整纯函数代码实现（`zero2hero/l0_lr_and_opt_lab.py` 核心骨架，0 `class`）
```python
import math
import torch


def get_lr_warmup_cosine(step, total_steps, warmup_steps, lr_max, lr_min=None):
    """线性 Warmup + 余弦退火学习率调度器（step 从 1 开始计数）。"""
    lr_lo = (0.1 * lr_max) if lr_min is None else float(lr_min)
    s = max(1, int(step))
    w = max(0, int(warmup_steps))
    if w > 0 and s <= w:
        return float(lr_max) * (float(s) / float(w))
    if s >= total_steps:
        return lr_lo
    prog = float(s - w) / float(max(1, total_steps - w))
    return lr_lo + 0.5 * (float(lr_max) - lr_lo) * (1.0 + math.cos(math.pi * prog))


def clip_grad_norm_pure(grads, max_norm=1.0):
    """全局 L2 范数梯度裁剪：保持方向不变，返回 (裁剪后梯度字典, 原始总范数)。"""
    sq_sum = sum(float(g.detach().pow(2).sum().item()) for g in grads.values())
    total_norm = math.sqrt(sq_sum)
    if total_norm <= float(max_norm):
        return grads, total_norm
    scale = float(max_norm) / (total_norm + 1e-6)
    return {k: g * scale for k, g in grads.items()}, total_norm


def init_adamw_state(params):
    """初始化 AdamW 优化器状态字典（FP32 一阶动量 m 与二阶矩 v）。"""
    return {
        "step": 0,
        "m": {k: torch.zeros_like(v, dtype=torch.float32) for k, v in params.items()},
        "v": {k: torch.zeros_like(v, dtype=torch.float32) for k, v in params.items()},
    }


def adamw_step_pure(params, grads, opt_state, lr, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.1):
    """零黑盒纯函数 AdamW 更新步（自动跳过 1D 参数的 Weight Decay）。"""
    t = int(opt_state["step"]) + 1
    new_params, new_m, new_v = {}, {}, {}
    bc1 = 1.0 - (beta1 ** t)
    bc2 = 1.0 - (beta2 ** t)
    for k, p in params.items():
        g = grads[k].detach().to(torch.float32)
        p32 = p.detach().to(torch.float32)
        # 1. 解耦权重衰减：仅对 2D+ 矩阵权重生效，1D bias/norm 免衰减
        wd = float(weight_decay) if p32.ndim >= 2 else 0.0
        if wd > 0.0:
            p32 = p32 * (1.0 - float(lr) * wd)
        # 2. 更新一阶动量 m 与二阶矩 v
        m_t = beta1 * opt_state["m"][k] + (1.0 - beta1) * g
        v_t = beta2 * opt_state["v"][k] + (1.0 - beta2) * (g * g)
        # 3. 偏差修正 + 自适应步长更新
        m_hat = m_t / bc1
        v_hat = v_t / bc2
        p_next = p32 - float(lr) * m_hat / (torch.sqrt(v_hat) + float(eps))
        new_params[k] = p_next.to(p.dtype)
        new_m[k] = m_t
        new_v[k] = v_t
    return new_params, {"step": t, "m": new_m, "v": new_v}
```

---

## 四、5 组受控对比实验与 Loss 曲线诊断法

在同一固定随机种子、同一数据集与同一初始化权重上跑完以下 5 组，教小白像老中医一样“看曲线号脉”：

| 实验组 | 配置设定 | 典型曲线特征 | 工程启示 |
|---|---|---|---|
| **G1 · 学习率过大** | `lr = 0.1`，无 Warmup | 前 10 步剧烈锯齿震荡甚至发散 | 调参第一步先看 LR 是否跨过稳定边界 |
| **G2 · 学习率过小** | `lr = 1e-5` | 曲线平滑如直线但 500 步几乎没降 | 算力浪费，容易卡在早期鞍点 |
| **G3 · 无 Warmup 冲刺** | `lr = 3e-3`，直接满速开跑 | 第 1~30 步出现明显 Loss 尖刺，后续收敛慢一拍 | Warmup 成本极低（3%~5% 步），回报极高 |
| **G4 · 朴素 SGD** | `lr = 3e-3`，无自适应步长 | 早期慢热、在峡谷方向来回震荡 | 异质参数尺度下收敛远慢于 AdamW |
| **G5 · 黄金组合** | `AdamW(b2=0.95)` + 5% Warmup + Cosine + `clip=1.0` | 起步稳、中段陡降、尾声平滑沉底、验证集最优 | 现代大模型默认起手式 |

### Batch Size 与学习率的联动直觉
- **小 Batch（如 8~16）**：单步梯度噪声大（自带一点隐式正则，容易跳出尖锐极小值），但 GPU 并行吃不满；
- **大 Batch（如 256~2048）**：梯度估计极准、GPU 吞吐高，但需要按**平方根或线性法则**同步抬高 `lr_max`（通常 Batch 增 $k$ 倍，`lr` 增 $\sqrt{k}$~$\,k$ 倍，同时加长 Warmup 步数）。

---

## 五、本课自测题
1. **代码题**：在 `adamw_step_pure` 中，为什么要把 `m_t` 除以 `1 - beta1**t`？当 `t = 1` 且 `beta1 = 0.9` 时，不做偏差修正的步长会被缩小多少倍？
   - *参考要点*：`m_0 = 0` 导致 `m_1 = 0.1 * g_1`，不做偏差修正会被人为缩水 **10 倍**；除以 `1 - 0.9^1 = 0.1` 恰好恢复无偏尺度。
2. **工程题**：为什么 `RMSNorm.weight`（形状 `[D]`）必须免于 Weight Decay？
   - *参考要点*：Norm 权重初始化为全 `1.0` 用来维持激活尺度，施加权重衰减会把它往 `0` 硬拉，破坏层间信号幅度平衡。
3. **诊断题**：如果发现训练到第 400 步出现一次单步 Loss 尖刺，但随后又掉回正常趋势，最可能该检查哪两个参数？
   - *参考要点*：检查是否开启了**全局梯度裁剪（`max_norm=1.0`）**以及把 `beta2` 从 `0.999` 调至 `0.95`（同时抽查该 Batch 是否有极端脏数据）。
