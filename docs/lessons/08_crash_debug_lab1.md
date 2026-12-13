# 第 08 课 · 实战「三连崩排雷实验 1」：故意训崩再亲手修复

> **所属阶段**：L1 · 文本怎么进模型与手搓极简 GPT（本阶段收官课）
> **课堂学习笔记（Q&A）**：[08_qa.md](../qa/08_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 用具体数字看懂大模型训练最经典的 3 种翻车事故（NaN 爆炸、18 层梯度消失、掩码泄漏“假天才”）；② 掌握一套**通用 3 维体检仪表盘**；③ 遇到真实训练事故时，30 秒内按急救卡精准定位根因而不是瞎改参数。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **NaN / Inf 数值爆炸** | 权重或点积滚雪球突破浮点上限变成无穷大 `Inf`，再算加减除变成传染全模型的 `NaN` 彻底报废 |
| **梯度消失（Vanishing Grad）** | 深层网络里梯度倒传每过一层被乘以小于 1 的小数，传到 1 楼衰减成 `0.000005`，浅层彻底学不动 |
| **掩码泄漏（Mask Leakage）** | 因果掩码画反导致模型偷看下一个真值词：训练 Loss 虚低到 `0.01`，一到真实聊天全吐乱码 |
| **Teacher-Forcing vs 自回归** | 训练时老师每步强行喂标准上文（Teacher-Forcing）；真聊天时只能把自己刚吐的字拼回去闭卷续写（自回归） |
| **Fault Injection（故障注入）** | 像“事故体验馆”一样故意把车弄坏，专门验证体检报警器能否 100% 揪出故障 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C8["第08课: 三连崩排雷实验 1"]

    C8 --> TEL["通用 3 维训练体检仪"]
    TEL --> TL1["信号1: Loss 曲线 (起跳值是否约等于 ln(V))"]
    TEL --> TL2["信号2: 分层梯度比 (第1层 ÷ 顶层是否在 0.1~10)"]
    TEL --> TL3["信号3: 篡改未来照妖镜 + 闭卷自回归续写"]

    C8 --> CA["崩盘 A: NaN 数值爆炸"]
    CA --> CA1["注入: 初值放大20倍 + 关QK-Norm + 大LR + 关裁剪"]
    CA --> CA2["实测: Loss飙爆到 19490 -> Inf/NaN"]
    CA --> CA3["修复: 正常初值 + QK-Norm + Warmup + clip=1.0"]

    C8 --> CB["崩盘 B: 深层梯度消失"]
    CB --> CB1["注入: 18层无残差 Sigmoid (每层最多2.5折)"]
    CB --> CB2["实测: 1楼/18楼梯度比 = 5.83e-6 (缩水17万倍!)"]
    CB --> CB3["修复: Pre-RMSNorm + 残差高速路 -> 回血到 1.02"]

    C8 --> CC["崩盘 C: 掩码泄漏假天才"]
    CC --> CC1["注入: 因果掩码写反 (允许偷看右边答案)"]
    CC --> CC2["症状: 训练Loss极低, 闭卷续写全是火星文!"]
    CC --> CC3["修复: 恢复上三角 -inf 掩码 -> 篡改未来 diff == 0.0"]
```

---

## 二、用具体数字看穿「三连崩」怎么发生的（V100 真机实测对照！）

新手训模型只打印一行 `step=100 loss=4.21`——就像开飞机只看里程表不看油表和水温表！专业炼丹必须装 **3 块仪表盘**（Loss 起跳点、第 1 层/顶层梯度比、篡改未来/闭卷续写），下面直接看三场事故的数字真相：

### 1. 崩盘 A：数值大爆炸（`NaN / Inf` 炸锅）
* **故意投毒**：初始权重硬放大 20 倍 + 关掉 `QK-Norm` + 关掉梯度裁剪 + 学习率开到 `5.0`。
* **V100 翻车实测**：词表 `V = 64` 原本起跳 Loss 应该是 `ln(64) = 4.16`，结果瞬间炸到 **`19,490.6`** 随即变 `NaN` 报废！
* **急救修复**：恢复 `0.02` 初值 + 开 `QK-Norm` + `Warmup + Cosine + AdamW` + 全局 L2 梯度裁剪 `clip = 1.0`（把超速步幅等比缩回 `1.0` 且不歪方向）。
* **抢救实测**：起跳 Loss 稳贴 **`4.1989`**，40 步平滑砸到 **`0.0057`**！

### 2. 崩盘 B：18 层老式网络「梯度缩水 17 万倍」
* **数学元凶**：老式 `Sigmoid(x)` 的斜率公式是 $p \cdot (1 - p)$，两个和为 `1` 的正数相乘**最大不超过 `0.5 × 0.5 = 0.25`**！
  没有残差高速路时，反向每过 1 层最多保留 2.5 折，连过 **18 层**就是 $0.25^{18} \approx 1.45 \times 10^{-11}$！
* **V100 实测对比**：
  * ❌ 无残差 18 层 Sigmoid：`第 1 层 ÷ 第 18 层梯度比` = **`0.0000058`**（`5.83e-6`，1 楼梯度被粉碎了 **17 万倍**，底层彻底饿死！）；
  * ✅ 装回 **Pre-RMSNorm + 残差高速路（`h = h + ...`）**：比值瞬间回血到 **`1.0221`**（完美印证第 07 课的 `+1` 直达电梯！）。

### 3. 崩盘 C（比 NaN 危险 10 倍！）：掩码泄漏「假天才」怎么穿帮？
拿 **`[床, 前, 明, 月]`** 看穿 **Teacher-Forcing vs 自回归**：
* **训练时（Teacher-Forcing）**：整句 4 个字都在显卡里！掩码写反后，“床”直接往右偷看到了答案“前”，“前”偷看到了“明”——模型学会的只是 **“抄右边下一格”**，20 步训练 Loss 就砸到 `0.01`，**一行错都不报！**
* **真聊天时（自回归）**：用户只输入 `[床]`，**右边一片虚空无字可抄！** 模型当场狂吐火星文！
* **V100 照妖镜实测**（篡改句子后半段第 8~15 位，测前半段第 0~7 位输出变化）：
  * ❌ 泄漏 Bug 版：`leaky_diff = ` **`0.6864`**（前半段瞬间被未来污染，当场人赃俱获！）；
  * ✅ 修复正常版：`fixed_diff = ` **`0.0`**（小数点后一万位纹丝不动！）。

---

## 三、完整排雷实验代码实现（`zero2hero/l1_crash_lab1.py` 核心骨架，0 `class`）

```python
import math
import torch

from zero2hero.l0_lr_and_opt_lab import adamw_step_pure, clip_grad_norm_pure, get_lr_warmup_cosine, init_adamw_state
from zero2hero.l1_mini_gpt import init_mini_gpt_params, mini_gpt_forward, shift_next_token_loss


def inspect_layer_grad_norms(grads, n_layers):
    """按层聚合 L2 梯度范数，30 秒定位梯度消失或爆炸发生在哪一层。"""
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
        "crash_a_nan":    {"lr": 5e-2, "warmup": 0, "clip": None, "res": True,  "norm": True,  "mask": True},
        "crash_b_vanish": {"lr": 2e-3, "warmup": 5, "clip": 1.0,  "res": False, "norm": False, "mask": True},
        "crash_c_leak":   {"lr": 2e-3, "warmup": 5, "clip": 1.0,  "res": True,  "norm": True,  "mask": False},
        "healthy_fixed":  {"lr": 2e-3, "warmup": 5, "clip": 1.0,  "res": True,  "norm": True,  "mask": True},
    }
    sp = presets[scenario_name]
    params = init_mini_gpt_params(cfg, vocab_size, seed=seed, device=batch_ids.device)
    opt_state = init_adamw_state(params)
    nan_hit_step, first_diag, last_loss = None, None, None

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
        grads = {k: (torch.zeros_like(v) if g is None else g) for (k, v), g in zip(params.items(), raw_grads)}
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

## 四、贴在工位旁的「30 秒事故急救速查卡」

| 你在屏幕上看到的症状 | 99% 的真正元凶 | 30 秒急救动作 |
|---|---|---|
| Loss 猛飙 `19,490 → Inf → NaN` | LR 太大 / 缺 Warmup / 缺裁剪 / 初值过大 / 缺 QK-Norm | 先砍 LR 3~10×，补 Warmup + `clip=1.0` + `QK-Norm`，查 Softmax 是否升 `fp32` |
| Loss 死死卡在 `ln(V)` 纹丝不动 | **梯度消失**（或漏写 `requires_grad=True`） | 打印 `第 1 层 ÷ 顶层梯度比`，若 `< 1e-4` 立刻查残差高速路和 `Pre-RMSNorm` |
| 训练 Loss 飙降到 `0.01`，聊天全乱码！ | **作弊泄题**（掩码泄漏 或 忘了 `Shift-by-1` 错位） | 立刻跑“篡改未来照妖镜”单测，并核对 `logits[:, :-1]` 与 `labels[:, 1:]` |

---

## 五、本课自测题
1. **实战排查题**：某同学训了一夜 8 层 GPT，训练 Loss 20 步降到 `0.01`，但推理一问全是胡言乱语，你最先让他跑哪两项检查？
   - *参考要点*：跑第 06 课的「篡改未来照妖镜单测」查因果掩码，并核对 `shift_next_token_loss` 是否忘了错位 1 格！
2. **源码细节题**：为什么 `run_crash_scenario` 每次更新后都要重新写 `requires_grad_(True)`？
   - *参考要点*：纯函数优化器返回的是 `detach()` 后的新张量，若不重新开启 `requires_grad_(True)`，下一步反传会直接报错。
3. **思维跃迁**：为什么说「崩盘 C」比「崩盘 A」危险 10 倍？
   - *参考要点*：崩盘 A 会立刻报 `NaN` 逼你停机止损；崩盘 C 一行错都不报，还用极低 Loss 骗你烧完几万块算力——这直接引出下一阶段 **L2 · Eval-First（先造防作弊裁判，再正式预训练）**！
