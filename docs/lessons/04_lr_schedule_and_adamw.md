# 第 04 课 · 训练动态可视化：Warmup、Cosine 衰减、AdamW 与 Batch Size

> **所属阶段**：L0 · 破冰启蒙与训练四步心跳（本阶段收官课）
> **课堂学习笔记（Q&A）**：[04_qa.md](../qa/04_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 用具体数字算明白 Warmup+Cosine、AdamW 独立变速箱、偏差修正与全局梯度裁剪；② 亲手写出工业级纯函数调度器与 AdamW；③ 学会看 Loss 曲线给训练“号脉”，一眼分清过拟合尖谷与泛化宽谷。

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

## 二、用具体小数字算懂「为什么必须用 Warmup + Cosine + AdamW + 裁剪」

### 1. 朴素 SGD vs AdamW：拿“高频词 vs 冷门词”算一遍！
假设词表里高频词 **`的`** 梯度极大 `g = 100`，冷门词 **`量子`** 梯度极小 `g = 0.01`，统一学习率 `lr = 0.01`：
* ❌ **朴素 SGD（`w - lr * g`）**：
  * 高频词一步跨 `0.01 × 100 = ` **`1.0`**（步子太大直接震飞！）；
  * 冷门词一步只移 `0.01 × 0.01 = ` **`0.0001`**（蜗牛爬一万年学不动！）。
* ✅ **AdamW 自适应变速箱（`w - lr * m / √v`）**：
  因为 `v` 记录了梯度的平方（`√v ≈ |g|`），一除之下每个参数都自动归一化到 `±1` 左右：
  * 高频词：`0.01 × (100 / 100) = ` **`0.01`**（自动踩刹车！）；
  * 冷门词：`0.01 × (0.01 / 0.01) = ` **`0.01`**（自动加助推！）。
  **不管坡度差一万倍，每个人都能拿到最稳的步速！**

### 2. 偏差修正 `m / (1 - beta^t)` 到底在修啥？2 行心算！
开机第 0 步，旧账 `m_0 = 0`。第 1 步来了个真实梯度 `g_1 = 10`（`beta1 = 0.9`）：
* 直接套加权平均：`m_1 = 0.9 × 0 + 0.1 × 10 = ` **`1.0`** —— 明明梯度是 `10`，却被“零底子”人为缩水了 **10 倍**！
* 除以 `1 - 0.9^1 = 0.1` $\rightarrow$ `1.0 ÷ 0.1 = ` **`10.0`**（精准还原！到第 100 步 `0.9^100 ≈ 0`，分母自动变成 `1` 悄然退场）。

### 3. 为什么大模型改用 `beta2 = 0.95` + 解耦衰减 `W`（1D 参数免衰减）？
* **`beta2 = 0.95` vs `0.999`**：记忆长度大约是 $\frac{1}{1-\beta_2}$ 步——PyTorch 默认 `0.999` 记 **1000 步**，遇到 1 条脏数据尖刺要惊吓 1000 步才缓过来；改 `0.95` 只记 **20 步**，迅速忘掉尖刺恢复正常！
* **AdamW 的 “W”（解耦衰减）**：直接给 2D 矩阵权重挂一根往 `0` 轻拉的橡皮筋 `p = p * (1 - lr * wd)`，防止权重长得奇大无比去死背训练题；但 **`ndim < 2` 的 1D 参数（`bias`、`RMSNorm.weight`）绝不能衰减**，否则会把初始化为 `1.0` 的稳压器压扁毁掉！

### 4. 全局梯度裁剪为什么不能写 `clamp(-1, 1)`？拿 `(30, 40)` 算一遍！
假设两个参数算出的下山梯度是 **`g = (30, 40)`**（方向是东 3 : 北 4），上限 `max_norm = 1.0`：
* ❌ **硬截断 `clamp(-1, 1)`**：变成 `(1, 1)`，方向被掰歪成正东北 `1 : 1`（指南针歪了！）；
* ✅ **全局 L2 范数等比缩放**：先用勾股定理算总步长 $\sqrt{30^2 + 40^2} = \mathbf{50}$，全员同除以 `50` 得 **`(0.6, 0.8)`** —— 总长正好 `1.0`（绝不超速），方向仍是 **`3 : 4`**（一丝不歪！）。

### 5. 一眼看懂 Warmup + Cosine 的终极目的：**沉进“宽平谷底”**
```text
【尖锐谷底：过拟合（死背练习册）】        【宽平谷底：泛化好（举一反三）】
  \       /                                \                 /
   \     /                                  \               /
    \   /                                    \_____________/
     \_/ ← 模拟卷踩在针尖                         ↑
(期末真题地形稍微偏 1 毫米，              (真题地形稍微偏移，
 扣分直接顺着陡壁飙上天！)                 依然稳稳待在低扣分盆地！)
```
热身（Warmup）防冷启动踢飞，尾声余弦退火（Cosine）慢慢减速，稳稳滑进泛化最好的宽平盆地！

---

## 三、完整纯函数代码实现（`zero2hero/l0_lr_adamw.py` 核心骨架，0 `class`）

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

在同一固定随机种子、同一数据集与同一初始化权重上跑完以下 5 组，学会像老中医一样“看曲线号脉”：

| 实验组 | 配置设定 | 典型曲线特征 | 工程启示 |
|---|---|---|---|
| **G1 · 学习率过大** | `lr = 0.1`，无 Warmup | 前 10 步剧烈锯齿震荡甚至发散 | 调参第一步先看 LR 是否跨过稳定边界 |
| **G2 · 学习率过小** | `lr = 1e-5` | 曲线平滑如直线但 500 步几乎没降 | 算力浪费，容易卡在早期平台 |
| **G3 · 无 Warmup 冲刺** | `lr = 3e-3`，直接满速开跑 | 第 1~30 步出现明显 Loss 尖刺，后续慢一拍 | Warmup 成本极低（3%~5% 步），回报极高 |
| **G4 · 朴素 SGD** | `lr = 3e-3`，无自适应步长 | 早期慢热、在峡谷方向来回震荡 | 异质参数尺度下收敛远慢于 AdamW |
| **G5 · 黄金组合** | `AdamW(b2=0.95)` + 5% Warmup + Cosine + `clip=1.0` | 起步稳、中段陡降、尾声平滑沉底、验证集最优 | 现代大模型默认起手式 |

> **Batch Size 直觉**：`Batch` 太小（如 8）像只问 2 个路人就定选址，梯度抖且喂不饱 GPU；`Batch` 变大 $k$ 倍，通常按 $\sqrt{k}\sim k$ 同步调高 `lr_max`；单卡显存不够就用第 11 课的**梯度累积**白嫖大 Batch！

---

## 五、本课自测题
1. **心算题**：若第 1 步梯度是 `g_1 = 20`，`beta1 = 0.9`，不做偏差修正 `m_1` 是多少？除以 `1 - 0.9^1` 后恢复成多少？
   - *参考要点*：不修正是 `2.0`（缩水 10 倍）；修正后精准恢复为 `20.0`。
2. **工程题**：为什么 `RMSNorm.weight`（形状 `[D]`）必须免于 Weight Decay？
   - *参考要点*：Norm 权重初始化为全 `1.0` 用来维持激活尺度，施加权重衰减会把它往 `0` 硬拉，破坏层间信号幅度平衡。
3. **诊断题**：如果训练到第 400 步出现单步 Loss 尖刺后又恢复正常，最先检查哪两个设置？
   - *参考要点*：检查是否开启了**全局梯度裁剪（`max_norm=1.0`）**以及把 `beta2` 从 `0.999` 调至 `0.95`（并抽查该 Batch 是否有脏数据）。
