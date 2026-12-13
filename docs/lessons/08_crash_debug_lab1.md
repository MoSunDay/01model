# 第 08 课 · 实战「三连崩排雷实验 1」：故意训崩再亲手修复

> **所属阶段**：L1 · 文本怎么进模型与手搓极简 GPT（本阶段收官课）
> **课堂学习笔记（Q&A）**：[08_qa.md](../qa/08_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 亲手复现大模型训练最经典的 3 种翻车现场（NaN 爆炸、梯度消失、掩码泄漏“假天才”）；② 掌握一套**通用 3 维体检仪表盘**（Loss、分层梯度范数、教师强制 vs 自回归生成偏差）；③ 以后遇到真实训练事故，30 秒内精准定位根因而不是瞎改参数。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **NaN / Inf 数值爆炸** | 权重或点积滚雪球突破浮点上限变成无穷大 `Inf`，再算加减除变成传染全模型的 `NaN` 彻底报废 |
| **梯度消失（Vanishing Grad）** | 深层网络里梯度倒传每过一层被乘以小于 1 的小数，传到浅层衰减成 `0.000001`，浅层彻底学不动 |
| **掩码泄漏（Mask Leakage）** | 因果掩码下三角画反导致模型偷看下一个真值词：训练 Loss 虚低到 `0.01`，一到真实生成全吐乱码 |
| **残差输出缩放 `1/√(2L)`** | 随层数 `L` 增加把残差分支初始权重按 `1/√(2L)` 缩小，防止几十层累加后激活方差越滚越大 |
| **Fault Injection（故障注入）** | 主动制造可控 Bug 并验证诊断脚本能否 100% 抓出，是工程排雷练手感的最佳方式 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C8["第08课: 三连崩排雷实验 1"]

    C8 --> TEL["通用 3 维训练体检仪"]
    TEL --> TL1["信号1: Loss 曲线 (起跳值是否约等于 ln(V))"]
    TEL --> TL2["信号2: 分层梯度范数 (Layer0 vs LayerMid vs LayerTop)"]
    TEL --> TL3["信号3: 训练 Loss 与真实自回归生成是否一致"]

    C8 --> CA["崩盘 A: NaN 数值爆炸"]
    CA --> CA1["注入: lr放大20倍 + 关Warmup + 关梯度裁剪"]
    CA --> CA2["症状: grad_norm 冲破 1e4 -> Loss 变 inf/NaN"]
    CA --> CA3["修复: 合理LR + 5% Warmup + clip=1.0 + QK-Norm"]

    C8 --> CB["崩盘 B: 深层梯度消失"]
    CB --> CB1["注入: L=8 且 use_residual=False, use_norm=False"]
    CB --> CB2["症状: 顶层有梯度但 Layer0 < 1e-7, Loss 卡死 ln(V)"]
    CB --> CB3["修复: 恢复残差高速路 + Pre-RMSNorm + 1/sqrt(2L)"]

    C8 --> CC["崩盘 C: 掩码泄漏假天才"]
    CC --> CC1["注入: use_causal_mask=False (位置t偷看t+1)"]
    CC --> CC2["症状: 训练Loss 20步降到0.02, 但真实生成全乱码!"]
    CC --> CC3["修复: 恢复 diagonal=1 上三角 -inf 掩码 + 零泄漏单测"]
```

---

## 二、为什么必须先做「训练体检仪表盘」？

很多初学者训模型只打印一行 `step=100 loss=4.21`——这就像开车只看里程表、不看油表和水温表。真正有效的调试日志，每步必须采集 3 组核心体检信号：
1. **有限性与 Loss 趋势**：第一时间捕获 `torch.isfinite(loss)` 与每个参数的 `torch.isfinite(grad)`，在 `NaN` 污染权重之前紧急刹车；
2. **分层梯度比值（`grad_ratio = norm(layer_0) / norm(layer_top)`）**：
   - 健康范围通常在 `0.1 ~ 10.0` 之间；
   - 若 `< 1e-4` → 底层断粮（**梯度消失**）；
   - 若 `> 1e3` → 底层被冲爆（**梯度爆炸**）；
3. **自回归真实生成快照**：只看训练集 Teacher-Forcing Loss 极易被掩码泄漏或数据泄漏骗过，必须定期给固定 Prompt 让模型**逐字自己往后猜**！

---

## 三、完整排雷实验代码实现（`zero2hero/l1_crash_debug_lab.py`，0 `class`）

```python
import math
import torch

from zero2hero.l0_lr_and_opt_lab import adamw_step_pure, clip_grad_norm_pure, get_lr_warmup_cosine, init_adamw_state
from zero2hero.l1_mini_gpt import init_mini_gpt_params, mini_gpt_forward, shift_next_token_loss


def inspect_layer_grad_norms(grads, n_layers):
    """按层聚合 L2 梯度范数，30秒定位梯度消失或爆炸发生在哪一层。"""
    per_layer = {}
    for i in range(n_layers):
        prefix = "b%d." % i
        sq = sum(float(g.detach().pow(2).sum().item()) for k, g in grads.items() if k.startswith(prefix))
        per_layer["layer_%d" % i] = round(math.sqrt(sq), 8)
    top = max(per_layer["layer_%d" % (n_layers - 1)], 1e-12)
    bot = per_layer["layer_0"]
    return {"per_layer": per_layer, "bot_to_top_ratio": round(bot / top, 6)}


def greedy_generate_eval(prompt_ids, params, cfg, steps=16, use_residual=True, use_norm=True, use_causal_mask=True):
    """关闭 Teacher-Forcing，检验模型真实逐字自回归续写能力。"""
    seq = prompt_ids.clone()
    with torch.no_grad():
        for _ in range(steps):
            logits = mini_gpt_forward(
                seq[:, -cfg["max_seq_len"]:], params, cfg,
                use_residual=use_residual, use_norm=use_norm, use_causal_mask=use_causal_mask,
            )
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            seq = torch.cat((seq, next_tok), dim=1)
    return seq


def run_crash_scenario(batch_ids, vocab_size, scenario_name, steps=40, seed=42):
    """在完全相同的固定数据与种子上，精确复现 3 种崩盘与 1 组健康对照。"""
    cfg = {"n_layers": 8, "d_model": 128, "n_heads": 4, "d_ff": 384, "max_seq_len": 128}
    presets = {
        "crash_a_nan":      {"lr": 5e-2, "warmup": 0, "clip": None, "res": True,  "norm": True,  "mask": True},
        "crash_b_vanish":   {"lr": 2e-3, "warmup": 5, "clip": 1.0,  "res": False, "norm": False, "mask": True},
        "crash_c_leak":     {"lr": 2e-3, "warmup": 5, "clip": 1.0,  "res": True,  "norm": True,  "mask": False},
        "healthy_fixed":    {"lr": 2e-3, "warmup": 5, "clip": 1.0,  "res": True,  "norm": True,  "mask": True},
    }
    sp = presets[scenario_name]
    params = init_mini_gpt_params(cfg, vocab_size, seed=seed, device=batch_ids.device)
    opt_state = init_adamw_state(params)

    nan_hit_step = None
    first_diag = None
    last_loss = None

    for step in range(1, steps + 1):
        loss = shift_next_token_loss(
            batch_ids, params, cfg,
            use_residual=sp["res"], use_norm=sp["norm"], use_causal_mask=sp["mask"],
        )
        if not bool(torch.isfinite(loss).item()):
            nan_hit_step = step
            break
        last_loss = float(loss.item())
        raw_grads = torch.autograd.grad(loss, list(params.values()), allow_unused=True)
        grads = {
            k: (torch.zeros_like(v) if g is None else g)
            for (k, v), g in zip(params.items(), raw_grads)
        }
        if step == 1:
            first_diag = inspect_layer_grad_norms(grads, cfg["n_layers"])
        if any(not bool(torch.isfinite(g).all().item()) for g in grads.values()):
            nan_hit_step = step
            break
        if sp["clip"] is not None:
            grads, _ = clip_grad_norm_pure(grads, max_norm=sp["clip"])
        lr = get_lr_warmup_cosine(step, steps, sp["warmup"], sp["lr"])
        params, opt_state = adamw_step_pure(params, grads, opt_state, lr=lr)
        params = {k: v.detach().requires_grad_(True) for k, v in params.items()}

    # 校验前 8 个字续写后 16 个字的真实自回归匹配率（专抓崩盘 C 假天才！）
    prefix, gold_tail = batch_ids[:1, :8], batch_ids[:1, 8:24]
    gen = greedy_generate_eval(prefix, params, cfg, steps=16, use_residual=sp["res"], use_norm=sp["norm"], use_causal_mask=sp["mask"])
    ar_exact_acc = float((gen[:, 8:24] == gold_tail).float().mean().item()) if nan_hit_step is None else 0.0

    return {
        "scenario": scenario_name,
        "nan_hit_step": nan_hit_step,
        "last_loss": None if last_loss is None else round(last_loss, 4),
        "step1_grad_diag": first_diag,
        "autoregressive_tail_acc": round(ar_exact_acc, 4),
    }
```

---

## 四、三连崩实测现象解读与急救决策树

| 场景 | `last_loss` | `bot_to_top_ratio` | `autoregressive_tail_acc` | 急救口诀 |
|---|---|---|---|---|
| **崩盘 A（NaN 爆炸）** | 急剧上升 → `NaN` | `> 50` 或 `inf` | `0.00` | 先砍学习率 3~10×，补 Warmup 与 `clip=1.0`，查 FP16 下 Softmax 是否升了 FP32 |
| **崩盘 B（梯度消失）** | 死锁在 `ln(V)` 不降 | **`< 1e-5`**（底层饿死） | `~0.00` | 查残差连接是否写漏、查 Pre-RMSNorm 与残差初始化缩放 |
| **崩盘 C（掩码泄漏）** | 假象极低（`< 0.05`） | 正常（最隐蔽！） | **断崖跌至 `< 0.15`** | **训练 Loss 极低但自回归全是乱码** → 99% 是因果掩码漏遮或 Shift-by-1 没错位！ |
| **健康修复组** | 平滑降到 `< 0.05` | `~0.3 ~ 3.0` | **`>= 0.95`** | 可以放心进入 L2 正式预训练！ |

---

## 五、本课自测题
1. **实战排查题**：某同学训了一夜 8 层 GPT，训练 Loss 20 步就降到了 `0.01`，但推理一问全是胡言乱语。你会让他最先跑哪一行检查？
   - *参考要点*：立刻跑第 06 课的 `verify_zero_future_leakage`（查因果掩码是否生效）并检查 `shift_next_token_loss` 是否误把 `inputs` 和 `targets` 写成了同一个未错位序列 `token_ids`！
2. **源码细节题**：在 `run_crash_scenario` 中，如果把 `params = {k: v.detach().requires_grad_(True) ...}` 忘掉了，第 2 步会发生什么？
   - *参考要点*：纯函数 `adamw_step_pure` 返回的是 `detach()` 的新张量，若不重新开启 `requires_grad_(True)`，`torch.autograd.grad` 会直接报错 `element 0 of tensors does not require grad`。
3. **思维跃迁**：为什么说「崩盘 C」比「崩盘 A」危险 10 倍？
   - *参考要点*：崩盘 A 会直接报 `NaN` 逼你停机修 Bug；崩盘 C 不会报任何错，还会给你极其漂亮的 Loss 假象，只有靠**独立自回归评测 + 零泄漏单测**才能提前捕获——这直接引出下一阶段 **L2 · Eval-First（评测先行）**！
