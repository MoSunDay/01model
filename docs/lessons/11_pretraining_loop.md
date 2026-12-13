# 第 11 课 · 跑通人生第一次完整预训练（Pre-training）与工程四件套

> **所属阶段**：L2 · 评测先行与数据工程
> **课堂学习笔记（Q&A）**：[11_qa.md](../qa/11_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 写出一套可以直接拿去训真实模型的完整预训练主循环；② 彻底掌握 **AMP 混合精度（BF16 vs FP16+GradScaler）**、**等价梯度累积**与 **5 要素原子断点续训**；③ 看懂 `tokens/sec` 与 MFU（算力利用率）怎么算，并亲眼记录模型从 Step 0 随机乱码进化到通顺续写。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Pre-training（预训练）** | 用海量无标注文本让模型反复做「预测下一个字」，从随机乱码培养出懂语言规律的通用底座 |
| **AMP（自动混合精度）** | 矩阵乘用 FP16/BF16 提速省显存，主权重与累加留 FP32 保精度；V100 必配 `GradScaler` 防小梯度归零 |
| **Gradient Accumulation（梯度累积）** | 小显存省钱神技：小批连跑 `K` 步把梯度累加求平均再更新 1 次，等价于 `K` 倍大 Batch 但不加显存 |
| **Exact Resume（断点续训一致）** | 保存权重 + 优化器 `m/v` + 步数 + 随机种子，中断重启后的 Loss 曲线必须与不停机误差 `< 1e-5` |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C11["第11课: 完整预训练与工程四件套"]

    C11 --> AMP["工程1: AMP 混合精度"]
    AMP --> A1["矩阵乘走半精度 (快2x-3x, 省一半激活显存)"]
    AMP --> A2["主权重/AdamW状态/Norm/Loss 严守 FP32"]
    AMP --> A3["A100+ 用 BF16 (免Scaler) / V100 用 FP16+GradScaler"]

    C11 --> ACC["工程2: 等价梯度累积"]
    ACC --> AC1["effective_batch = micro_batch * accum_steps"]
    ACC --> AC2["每个微批 loss 先除以 accum_steps 再 backward"]
    ACC --> AC3["攒满 accum_steps 步才执行1次裁剪与参数更新"]

    C11 --> CKPT["工程3: 5要素原子断点续训"]
    CKPT --> CK1["必须存齐: params + opt_state + scaler + cursor + RNG"]
    CKPT --> CK2["原子写盘: 先写 .tmp 再 os.replace 防断电损坏"]
    CKPT --> CK3["黄金校验: 中途断电重启续训50步与连续训误差 < 1e-4"]

    C11 --> MON["工程4: 吞吐监控与进化快照"]
    MON --> M1["tokens/sec = (eff_batch * seq_len) / step_sec"]
    MON --> M2["MFU = (6 * N * tokens/sec) / 显卡理论峰值FLOPs"]
    MON --> M3["固定Prompt在 Step 0/200/1000/Final 拍进化快照"]
```

---

## 二、混合精度 AMP 与 `GradScaler` 的底层原理解析

### 1. 为什么 FP16 必须配 `GradScaler`，而 BF16 不需要？
| 浮点格式 | 总位数 | 指数位（决定最大/最小范围） | 尾数位（决定精度） | 最小正规正数 | 梯度下溢风险 |
|---|---:|---:|---:|---:|---|
| **FP32** | 32 | 8 bit | 23 bit | `1.18e-38` | 极低 |
| **BF16** | 16 | **8 bit（与 FP32 相同！）** | 7 bit | **`1.18e-38`** | **极低（无需 Scaler）** |
| **FP16** | 16 | **5 bit（范围极窄！）** | 10 bit | **`6.10e-5`** | **极高（小梯度直接变 0！）** |

- **`GradScaler` 的绝妙魔术**：在 V100 等 FP16 显卡上，先把 Loss 放大 $S = 65536$ 倍再反向传播（把原本 `1e-6` 的小梯度抬到 `0.065`，躲开下溢区）；在裁剪与更新前**再把梯度除回 $S$**（`scaler.unscale_()`）；如果本步出现 `Inf/NaN`，自动跳过更新并把 $S$ 折半！

---

## 三、完整纯函数预训练主循环与原子断点续训（`zero2hero/l2_pretrain.py`，0 `class`）

```python
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from zero2hero.l0_lr_and_opt_lab import get_lr_warmup_cosine
from zero2hero.l1_mini_gpt import mini_gpt_forward


def build_deterministic_batch(stream_arr, cursor, micro_batch, seq_len, device):
    """按游标确定性切片 Packed Token 流，返回 (x, y, next_cursor)。"""
    n_tok = len(stream_arr)
    span = micro_batch * seq_len
    xs, ys = [], []
    pos = int(cursor)
    for _ in range(micro_batch):
        if pos + seq_len + 1 > n_tok:
            pos = 0  # 滚回开头开启下一 epoch
        chunk = stream_arr[pos : pos + seq_len + 1]
        xs.append(chunk[:-1])
        ys.append(chunk[1:])
        pos += seq_len
    x_t = torch.from_numpy(np.stack(xs)).to(device=device, dtype=torch.long)
    y_t = torch.from_numpy(np.stack(ys)).to(device=device, dtype=torch.long)
    return x_t, y_t, pos


def save_atomic_checkpoint(ckpt_path, params, opt, scaler, step, cursor, cfg):
    """5 要素原子写盘：先写临时文件再 os.replace，彻底防止中断写坏文件。"""
    payload = {
        "params": {k: v.detach().cpu() for k, v in params.items()},
        "opt_state": opt.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "step": int(step),
        "data_cursor": int(cursor),
        "cfg": cfg,
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "rng_np": np.random.get_state(),
    }
    tmp_path = str(ckpt_path) + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, ckpt_path)  # POSIX 原子替换，绝不留下半截坏文件


def run_pretrain_step(stream_arr, cursor, params, cfg, opt, scaler, step, total_steps,
                      warmup_steps, lr_max, micro_batch, accum_steps, seq_len,
                      device, amp_dtype=torch.float16, use_amp=True):
    """执行 1 个完整的 Effective Batch 预训练步（含 AMP + 梯度累积 + 全局裁剪）。"""
    t0 = time.perf_counter()
    lr = get_lr_warmup_cosine(step, total_steps, warmup_steps, lr_max)
    for pg in opt.param_groups:
        pg["lr"] = lr

    opt.zero_grad(set_to_none=True)
    dev_type = "cuda" if str(device).startswith("cuda") else "cpu"
    loss_acc = 0.0

    for _ in range(int(accum_steps)):
        x, y, cursor = build_deterministic_batch(stream_arr, cursor, micro_batch, seq_len, device)
        with torch.autocast(device_type=dev_type, dtype=amp_dtype, enabled=use_amp and dev_type == "cuda"):
            logits = mini_gpt_forward(x, params, cfg)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)) / float(accum_steps)
        loss_acc += float(loss.item())
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

    if scaler is not None:
        scaler.unscale_(opt)
    grad_norm = float(torch.nn.utils.clip_grad_norm_(params.values(), max_norm=1.0).item())
    if scaler is not None:
        scaler.step(opt)
        scaler.update()
    else:
        opt.step()

    if dev_type == "cuda":
        torch.cuda.synchronize()
    dt = max(time.perf_counter() - t0, 1e-6)
    eff_tokens = int(micro_batch) * int(accum_steps) * int(seq_len)
    return {
        "step": int(step),
        "cursor": int(cursor),
        "loss": round(loss_acc, 5),
        "lr": lr,
        "grad_norm": round(grad_norm, 4),
        "tokens_per_sec": round(eff_tokens / dt, 1),
    }
```

---

## 四、肉眼可见的进化里程碑（固定 Prompt 照妖镜）

在训练中每 200 步冻结随机种子、给同一条固定提示词（如 `"从前有一座山，"`）贪心生成 40 字，你会亲眼看到语言能力按经典 4 阶段涌现：
- **Step 0**：`“从前有一座山，#@啊89的了；；…”`（完全均匀噪声，Loss ≈ `ln(V)`）；
- **Step 200**：`“从前有一座山，山上有个的，他在的是了…”`（学会高频词与标点节奏）；
- **Step 800**：`“从前有一座山，山上住着一位老道士，他每天早上…”`（句法连贯、局部语义通顺）；
- **Step 2000**：能维持完整角色与前后呼应的小故事，验证集 PPL 与最差子任务桶持续下降！

---

## 五、常见踩坑与排雷表

| 事故现象 | 真实根因 | 排查与修复 |
|---|---|---|
| 断点续训重启后 Loss 突然暴涨 1.5 再慢慢降回来 | 只保存了 `params`，漏存了 `opt.state_dict()`（AdamW 动量归零） | 必须保存 5 要素，并用“连跑 100 步 vs 50+50 续训”校验误差 `< 1e-4` |
| 开梯度累积 `accum=8` 后 Loss 变成原来的 8 倍并爆炸 | 忘记把每个 micro-step 的 `loss` 先除以 `accum_steps` | 累积前必写 `loss = raw_loss / float(accum_steps)` |
| 开 FP16 后训练第 1 步 `grad_norm` 一直是 `65536` | 在 `clip_grad_norm_` 前忘了调用 `scaler.unscale_(opt)`！ | 顺序铁律：`scale(loss).backward()` → `unscale_(opt)` → `clip_grad_norm_` → `scaler.step(opt)` → `scaler.update()` |
| 测 MFU（算力利用率）发现只有 5% | `micro_batch` 太小导致 GPU 都在等 Python 循环和内存搬运 | 尽量把 `micro_batch` 拉大到接近单卡显存 80%，用 `pin_memory=True` 与 `torch.compile` 提速 |

---

## 六、本课自测题
1. **代码题**：使用 `torch.optim.AdamW` 给纯函数参数字典 `params` 分组时，怎样一行代码实现“2D+ 矩阵做 `wd=0.1`，1D Norm/Bias 免衰减 `wd=0.0`”？
   - *参考要点*：`[{"params": [v for v in params.values() if v.ndim >= 2], "weight_decay": 0.1}, {"params": [v for v in params.values() if v.ndim < 2], "weight_decay": 0.0}]`。
2. **故障题**：为什么保存 Checkpoint 不能直接 `torch.save(payload, "latest.pt")`，而要先写 `latest.pt.tmp` 再 `os.replace`？
   - *参考要点*：如果机器在写入到 50% 时 OOM 或断电，直接覆盖会毁掉上一份完好的历史快照；`os.replace` 在同一文件系统上是原子操作，保证磁盘上永远要么是完整旧版、要么是完整新版。
3. **吞吐题**：一个 5M 参数模型在 V100（FP16 理论峰值 ~125 TFLOPs）上跑到 `50,000 tokens/sec`，它的粗略 MFU 是多少？为什么小模型 MFU 天然偏低？
   - *参考要点*：计算量 $6 \times 5\times 10^6 \times 5\times 10^4 = 1.5\text{ TFLOPs}$，MFU ≈ `1.2%`；因为小矩阵受限于 Kernel 发射与显存带宽瓶颈（Memory-bound），增大 Batch 或模型宽度 MFU 才会明显攀升。
