# 第 11 课 · 跑通人生第一次完整预训练（Pre-training）与工程四件套

> **所属阶段**：L2 · 评测先行与数据工程
> **课堂学习笔记（Q&A）**：[11_qa.md](../qa/11_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 用具体小数字彻底看懂 **FP16+GradScaler 升降压**、**梯度累积**、**5 要素断点续训** 与 **`6 × N × Tokens` 算力账**；② 写出一套可以直接拿去训真实模型的完整纯函数预训练主循环；③ 亲眼见证模型从 Step 0 乱码（`PPL 340.7`）进化到通顺续写（`PPL 5.18`）且断点续训 `0.0` 误差。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Pre-training（预训练）** | 用海量无标注文本让模型反复做「预测下一个字」，从随机乱码培养出懂语言规律的通用底座 |
| **AMP（自动混合精度）** | 矩阵乘用 FP16/BF16 提速省显存，主权重与累加留 FP32 保精度；V100 必配 `GradScaler` 防小梯度归零 |
| **Gradient Accumulation（梯度累积）** | 小显存省钱神技：小批连跑 `K` 步把梯度累加求平均再更新 1 次，等价于 `K` 倍大 Batch 但不加显存 |
| **Exact Resume（断点续训一致）** | 保存权重 + 优化器 `m/v` + 步数 + 随机种子，中断重启后的 Loss 曲线必须与不停机误差 `< 1e-5` |
| **MFU（模型算力利用率）** | 显卡实际干了多少活 ÷ 显卡理论峰值算力（用来判断显卡是在狂飙还是在摸鱼） |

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

    C11 --> CKPT["工程3: 5要素安全断点续训"]
    CKPT --> CK1["必须存齐: params + opt_state + scaler + cursor + RNG"]
    CKPT --> CK2["优选 safetensors 防木马 + 临时文件原子 os.replace"]
    CKPT --> CK3["V100实测: 5+5断点续训 vs 连跑10步 误差 == 0.0"]

    C11 --> MON["工程4: 吞吐监控与进化快照"]
    MON --> M1["算力账: 前向2N + 反向4N = 6 * N * Tokens"]
    MON --> M2["MFU = (6 * N * tokens/sec) / 显卡理论峰值FLOPs"]
    MON --> M3["固定Prompt从 PPL 340.7 进化到 5.18 实拍"]
```

---

## 二、拿具体数字彻底看懂「工程四件套」底层原理

### 1. `GradScaler` 在 V100 `FP16` 下怎么救活小梯度？（1 个数字演一遍！）
`FP16` 范围极窄：任何小于 **`0.00006`** 的梯度会被硬件直接抹成 `0.0`，超过 **`65,504`** 会炸成 `Inf`！（而 A100/4090 的 `BF16` 最小可存 `1e-38`，完全不需要 `GradScaler`。）
假设训练后期某关键真实梯度 **`g = 0.00001`**：
* ❌ 不开 `GradScaler`：`0.00001 < 0.00006` $\rightarrow$ 直接归零变 `0.0`，学不动！
* ✅ 开启 `GradScaler`（倍率 `S = 65536`）：
  1. `scaler.scale(loss).backward()`：Loss 临时放大 `65536` 倍 $\rightarrow$ 小梯度抬成 `0.00001 × 65536 = ` **`0.65536`**（活下来了！）；
  2. `scaler.unscale_(opt)`：在 `FP32` 主空间除以 `65536` 还原回 `0.00001`（**必须写在梯度裁剪之前！**）；
  3. `scaler.step(opt)`：查有无撑爆 `65504` 变 `Inf`——干净就更新，**一旦爆了自动熔断跳过本步**并把 `S` 砍半自愈！

### 2. 梯度累积（小显卡白嫖大 Batch）：`8 × 4 = 32`
显卡最多只塞得下 `micro_batch = 8`，但你想跑 `effective_batch = 32`？连跑 `4` 趟小批，**每趟把 `loss` 先除以 `4`** 再反向传播把梯度加进同一个字典里，攒满 `4` 趟后再统一裁剪更新 1 次权重！数学上与单卡直接跑 `32` **100% 严格等价**，显存只占 **1/4**！

### 3. `MFU` 里的 `6 × N × Tokens` 怎么数出来的？
对单个参数 `w` 处理 1 个 Token（1 次乘 + 1 次加 = `2 FLOPs`）：
* 前向算输出 `y = x * w`：**`2` FLOPs**；
* 反向算权重梯度 `dL/dw`：**`2` FLOPs**；
* 反向算输入梯度 `dL/dx` 往上传：**`2` FLOPs**；
* 合计 **`2 + 2 + 2 = 6` FLOPs / 参数 / Token**！（推理只需前向，所以推理是 **`2 × N × Tokens`**。）
* **为什么 5M 小模型 MFU 往往只有 `1%~5%`？** 好比“开百吨重卡去巷口买 1 斤青菜”——小矩阵算乘加只花 `0.5` 微秒，发车启动和搬显存却花 `20` 微秒，97% 时间在干等！

### 4. 为什么存 Checkpoint 优先用 `safetensors` + 原子写盘？
PyTorch 默认 `.pt`（`pickle`）实质是可执行代码脚本，藏木马加载即中毒，且加载要整本拷贝吃双倍内存；`safetensors` 是“纯 JSON 目录 + 纯二进制数字”，零木马且支持操作系统 **`mmap` 零拷贝秒开**！写盘时先写 `.tmp` 再 `os.replace`，写到一半断电也绝不毁掉旧快照。

---

## 三、完整纯函数预训练主循环与原子断点续训（`zero2hero/l2_pretrain.py` 核心骨架，0 `class`）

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
    n_tok, pos = len(stream_arr), int(cursor)
    xs, ys = [], []
    for _ in range(micro_batch):
        if pos + seq_len + 1 > n_tok:
            pos = 0  # 滚回开头开启下一 epoch
        chunk = stream_arr[pos : pos + seq_len + 1]
        xs.append(chunk[:-1])
        ys.append(chunk[1:])
        pos += seq_len
    return (
        torch.from_numpy(np.stack(xs)).to(device=device, dtype=torch.long),
        torch.from_numpy(np.stack(ys)).to(device=device, dtype=torch.long),
        pos,
    )


def save_atomic_checkpoint(ckpt_path, params, opt, scaler, step, cursor, cfg):
    """5 要素原子写盘：先写 .tmp 再 os.replace，彻底防止断电写坏文件。"""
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
    os.replace(tmp_path, ckpt_path)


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
        (scaler.scale(loss) if scaler is not None else loss).backward()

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
        "step": int(step), "cursor": int(cursor), "loss": round(loss_acc, 5),
        "lr": lr, "grad_norm": round(grad_norm, 4), "tokens_per_sec": round(eff_tokens / dt, 1),
    }
```

---

## 四、V100 真实进化实拍与断点续训验收（报告 `out/l2_11_pretrain_report.json`）

一台 `891,264` 参数纯函数 Mini-GPT 在 V100 上跑完 110 步的真实对比：

| 里程碑 | 验证集 PPL | 固定 Prompt `算式 15 + 10 =` 的真实自回归续写 |
|---|---:|---|
| **Step 0（刚出生）** | **`340.666`** *(词表 340 纯瞎猜)* | `算式 15 + 10 =u克水Qu克水Q\Q\Q...5O水Q` *(火星乱码)* |
| **Step 110（预训练后）** | **`5.185`** *(暴降 **65 倍**！)* | `算式 15 + 10 =3 = 55。规则：火克木，面对木选火。<eos>` *(句法通顺 + 自己吐 `<eos>` 停下！)* |

* **断点续训黄金校验**（连跑 10 步 vs 跑 5 步存 `safetensors` 重载再跑 5 步）：`max_loss_diff = 0.0`、`max_param_diff = 0.0`！

---

## 五、常见踩坑与排雷表

| 事故现象 | 真实根因 | 排查与修复 |
|---|---|---|
| 断点续训重启后 Loss 突然暴涨 1.5 | 只存了 `params`，漏存 `opt_state`（AdamW 动量 `m/v` 归零） | 必须存齐 5 要素并做“连跑 vs 断点续训” `< 1e-5` 验收 |
| 开梯度累积 `accum=8` 后梯度暴涨 8 倍 | 忘了把每个微批 `loss` 先除以 `accum_steps` | 累积前必写 `loss = raw_loss / float(accum_steps)` |
| 开 FP16 后第 1 步 `grad_norm` 飙到 `65536` | 在 `clip_grad_norm_` 前漏调用了 `scaler.unscale_(opt)` | 铁律顺序：`scale → backward → unscale_ → clip → step → update` |

---

## 六、本课自测题
1. **代码题**：用 `torch.optim.AdamW` 给纯函数字典 `params` 分组，怎么让 2D+ 矩阵做 `wd=0.1`、1D Norm/Bias 免衰减？
   - *参考要点*：`[{"params": [v for v in params.values() if v.ndim >= 2], "weight_decay": 0.1}, {"params": [v for v in params.values() if v.ndim < 2], "weight_decay": 0.0}]`。
2. **吞吐题**：一个 5M 模型在 V100（FP16 理论峰值 125 TFLOPs）上跑到 `50,000 tokens/sec`，粗略 MFU 是多少？
   - *参考要点*：$6 \times 5\times 10^6 \times 5\times 10^4 = 1.5\text{ TFLOPs}$，MFU ≈ **`1.2%`**（小模型受限于启动与显存带宽）。
3. **故障题**：为什么不能直接 `torch.save(payload, "latest.pt")` 覆盖旧存档？
   - *参考要点*：写到 50% 时若 OOM 或断电会毁掉上一份完好存档；必须先写 `.tmp` 再 `os.replace` 原子切换。
