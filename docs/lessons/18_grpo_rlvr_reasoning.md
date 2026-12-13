# 第 18 课 · 可验证奖励强化学习（GRPO / RLVR）：去 Critic 与组内自博弈

> **所属阶段**：L4 · 强化学习对齐（DPO / GRPO / RLVR）与防作弊反事实检验
> **课堂学习笔记（Q&A）**：[18_qa.md](../qa/18_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 彻底理解为什么 **GRPO + 可验证规则裁判（RLVR）** 能让小模型在推理任务上超越 SFT 老师；② 亲手写出零黑盒纯函数 GRPO 四步闭环（同题组采样 `G=8` → 确定性规则验算 → 组内归一化优势 & 零方差跳过 → PPO 裁剪 + Schulman `k3` 非负 KL）；③ 学会用 `Pass@1 / Pass@G / 零方差比例 / KL` 四个仪表盘诊断 RL 训练健康度。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **RLVR（可验证奖励 RL）** | 用确定性代码/数学规则验算最终答案给 `0 / 1` 客观分，不用易被钻空子的黑盒打分模型 |
| **GRPO（组相对策略优化）** | 砍掉传统 PPO 显存翻倍的 Critic 价值网，改成「同一道题一次采 `G` 个回答（Rollout），拿组内平均分当基线」 |
| **Advantage（组内相对优势）** | 把组内每个回答的得分减去均值再除以标准差：高于平均鼓励、低于平均压制；全对或全错（零方差）自动跳过 |
| **PPO Clip & Schulman `k3` KL** | 限制单步概率变化幅度防扯断；`k3 = exp(x)-x-1` 数学上严格非负且无偏，堵死把 KL 刷成负数的作弊漏洞 |
| **Pass@1 / Pass@G** | 答 1 次就对的概率 vs 试 `G` 次至少对 1 次的概率——RLVR 就是把“偶尔能蒙对”固化成“次次稳做对” |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C18["第18课: GRPO 与可验证强化学习"]

    C18 --> WHY["为什么能超越 SFT 天花板"]
    WHY --> W1["SFT 只会模仿老师固定路径"]
    WHY --> W2["RLVR 只验收最终对错, 允许模型探索出更优推理链"]
    WHY --> W3["砍掉 Critic 价值网 -> 显存立省近半, 调参大幅简化"]

    C18 --> LOOP["GRPO 四步核心闭环"]
    LOOP --> L1["1. 组采样 Rollout: 同题用 pi_old 采 G=8 条回答并存 old_lp"]
    LOOP --> L2["2. 规则裁判 Verifier: 答案正确 +1.0 / 格式合规 +0.2"]
    LOOP --> L3["3. 组内优势: A_i = (r_i - mean) / (std + eps), 零方差组自动跳过"]
    LOOP --> L4["4. 策略更新: PPO Clip 裁剪 + Schulman k3 非负 KL 锚点"]

    C18 --> K3["为什么必须用 k3 近似 KL"]
    K3 --> K3a["简单 log_new - log_ref 单样本可为负, 易被刷分作弊"]
    K3 --> K3b["k3 = exp(ref - new) - (ref - new) - 1 严格非负且无偏"]

    C18 --> MON["四大核心监控指标"]
    MON --> M1["Pass@1 贴近 Pass@G: 探索成果转化为稳态能力"]
    MON --> M2["zero_var_ratio 过高: 题目太简单或太难, 有效梯度枯竭"]
```

---

## 二、直观理解与手算一组 `G=4` 轨迹

### 1. 砍掉 Critic 网络的妙招
传统 PPO 需要额外训练一个和策略模型一样大的 **Critic（价值网络）** 来估计“这道题平均能拿几分”，显存直接翻倍且在稀疏的 0/1 结果奖励上极难收敛。**GRPO（Group Relative Policy Optimization）** 的核心洞察极其朴素：
- 与其费劲训练神经网络去猜平均分，不如让当前模型把**同一道题一口气做 $G$ 遍**（例如 $G=8$），直接用这 $G$ 个回答的**组内平均分**作为基线！
- 只要这 $G$ 次尝试里哪怕只有 1 次蒙对了正确推理路径（`Pass@G > 0`），确定性规则裁判就能精准把它挑出来并放大概率——模型由此实现了「从自己偶尔做对，进化到次次做对」，从而**突破 SFT 老师的天花板**！

### 2. 手算一组 `G=4` 组内优势
假设题目为「计算 `(14 + 6) * 3`」，规则裁判打分 `r = 1.0(答案=60) + 0.2(严格包含 <think>...</think><answer>...</answer>)`：
- 轨迹 1（格式全对 + 答案 60）：`r1 = 1.2`
- 轨迹 2（格式全对 + 答案 54）：`r2 = 0.2`
- 轨迹 3（缺思考标签 + 答案 60）：`r3 = 1.0`
- 轨迹 4（格式错 + 答案 32）：`r4 = 0.0`

组内均值 $\mu = (1.2 + 0.2 + 1.0 + 0.0)/4 = 0.6$，标准差 $\sigma = \sqrt{((0.6^2 + 0.4^2 + 0.4^2 + 0.6^2)/4)} \approx 0.510$：
$$A_1 = +1.18, \quad A_2 = -0.78, \quad A_3 = +0.78, \quad A_4 = -1.18$$
- **结果一目了然**：轨迹 1 获得最强正向推力，轨迹 4 受到最强压制！
- **零方差组自动跳过**：如果 4 条全对 `[1.2, 1.2, 1.2, 1.2]` 或全错 `[0, 0, 0, 0]`，则 $r_i - \mu = 0$，整组优势为 `0`，天然过滤掉“太简单”与“太超纲”的无效题。

---

## 三、完整纯函数 GRPO / RLVR 实现（`zero2hero/l4_grpo_rlvr.py`，0 `class`）

```python
import re
import torch
import torch.nn.functional as F

_FMT_RE = re.compile(r"^\s*<think>(.+?)</think>\s*<answer>(.+?)</answer>\s*$", re.DOTALL)
_ANS_RE = re.compile(r"<answer>(.+?)</answer>", re.DOTALL)


def verify_reasoning_response(text, gold_answer):
    """确定性可验证规则裁判（RLVR）：只信程序客观验算，绝不引入易被钻空子的黑盒打分。"""
    fmt_match = _FMT_RE.match(text)
    format_ok = fmt_match is not None
    ans_match = fmt_match if format_ok else _ANS_RE.search(text)
    pred = ans_match.group(2 if format_ok else 1).strip() if ans_match else ""
    correct = pred == str(gold_answer).strip()
    reward = (1.0 if correct else 0.0) + (0.2 if format_ok else 0.0)
    return reward, {"correct": float(correct), "format_ok": float(format_ok), "pred": pred}


def compute_group_advantages(rewards, eps=1e-6):
    """计算组内归一化优势 A_i；当整组全对或全错（方差为 0）时显式置零跳过。"""
    # rewards: [G]
    mean_r = rewards.mean()
    std_r = rewards.std(unbiased=False)
    is_zero_var = bool(std_r.item() < eps)
    if is_zero_var:
        return torch.zeros_like(rewards), True
    return (rewards - mean_r) / (std_r + eps), False


def shifted_token_logprobs(logits, token_ids, response_mask):
    """提取每条轨迹在回答区的逐 Token 对数概率，严格对齐 t -> t+1 因果移位。"""
    # logits: [G, T, V], token_ids: [G, T], response_mask: [G, T] (回答区为 1, Prompt/PAD 为 0)
    log_p = F.log_softmax(logits[:, :-1, :], dim=-1)
    targets = token_ids[:, 1:].unsqueeze(-1)
    tok_lp = log_p.gather(-1, targets).squeeze(-1)
    valid_mask = response_mask[:, 1:].to(logits.dtype)
    return tok_lp * valid_mask, valid_mask


def grpo_clipped_kl_loss(new_lp, old_lp, ref_lp, adv, valid_mask, eps_clip=0.2, kl_beta=0.04):
    """GRPO 核心纯函数损失：PPO 重要性比率裁剪 + Schulman k3 严格非负逐 Token KL 惩罚。"""
    # new_lp/old_lp/ref_lp/valid_mask: [G, T-1], adv: [G]
    adv_2d = adv.unsqueeze(-1)
    log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)

    surr1 = ratio * adv_2d
    surr2 = torch.clamp(ratio, 1.0 - float(eps_clip), 1.0 + float(eps_clip)) * adv_2d
    policy_obj = torch.minimum(surr1, surr2)

    # Schulman k3 近似: x = log(pi_ref / pi_new) = ref_lp - new_lp; exp(x) - x - 1 >= 0 恒成立
    log_r = (ref_lp - new_lp).clamp(-10.0, 10.0)
    kl_tok = torch.exp(log_r) - log_r - 1.0

    denom = valid_mask.sum().clamp_min(1.0)
    loss = -((policy_obj - float(kl_beta) * kl_tok) * valid_mask).sum() / denom

    clipped = ((ratio < 1.0 - float(eps_clip)) | (ratio > 1.0 + float(eps_clip))).to(new_lp.dtype)
    metrics = {
        "loss_grpo": float(loss.detach()),
        "mean_kl": float((kl_tok * valid_mask).sum().detach() / denom.detach()),
        "clip_frac": float((clipped * valid_mask).sum().detach() / denom.detach()),
        "mean_ratio": float((ratio * valid_mask).sum().detach() / denom.detach()),
    }
    return loss, metrics
```

---

## 四、GRPO 训练四大仪表盘判读指南

| 监控指标 | 健康区间 | 异常信号与排查方向 |
|---|---|---|
| `Pass@1` vs `Pass@G` | `Pass@1` 持续向 `Pass@G` 靠拢 | 若 `Pass@G` 一开始就为 `0`，说明题太难或缺少 SFT 格式冷启动 |
| `zero_var_ratio`（零方差组占比） | `0.15 ~ 0.65` | 超过 `0.85` 说明绝大多数题已全对或全错，应动态提高题目难度（课程学习） |
| `mean_kl`（`k3` 估计） | `0.01 ~ 0.15` | 突增超过 `0.5` 意味着策略正在剧烈偏离底座，需调大 `kl_beta` 或降学习率 |
| `clip_frac`（触发裁剪比例） | `0.02 ~ 0.20` | 超过 `0.40` 说明单步策略改得太猛，立即把学习率减半或减少内循环 epoch |

---

## 五、常见踩坑与排雷表

| 常见坑 | 表现症状 | 根因与修复手段 |
|---|---|---|
| 组采样时用了 `temperature = 0`（贪婪解码） | `loss` 恒为 0、模型纹丝不动 | `G=8` 条轨迹一模一样 → `std=0` 全部跳过！Rollout 必须用 `temp=0.8~1.0` |
| 用简单 `new_lp - ref_lp` 当 KL 惩罚 | `mean_kl` 跌成大负数，输出迅速乱码 | 单样本上 `new_lp - ref_lp` 可正可负，模型会钻空子刷负 KL；必须用 `k3` |
| Rollout 与更新阶段 Dropout 状态不一致 | 内循环第 0 步 `mean_ratio` 就偏离 `1.0` | RL 阶段一律关闭 Dropout（`eval` 语义），确保同一权重下 `new_lp == old_lp` |
| 未经 SFT 格式热身直接裸跑 RLVR | 前 500 步平均分一直贴近 `0.0` | 纯预训练底座不会主动吐 `<think>/<answer>` 标签，先用少量 SFT 教会格式 |
| 逐序列除以各自长度引发「长废话偏差」 | 错误回答越来越长、正确回答却很短 | 负优势除大长度会变弱惩罚！本课采用全组有效 Token 总和归一化（或固定长度除数） |

---

## 六、本课自测题

1. **数学题**：为什么 Schulman `k3` 估计量 $\hat{D}_{k3} = e^{x} - x - 1$（其中 $x = \log \pi_{\text{ref}} - \log \pi_\theta$）既保证单步非负，又在期望意义下等于真实 $D_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$？
   - *参考要点*：由基本不等式 $e^x \ge 1 + x$ 可知逐 Token 严格 $\ge 0$；对 $y \sim \pi_\theta$ 取期望时 $\mathbb{E}[\pi_{\text{ref}}/\pi_\theta] = \sum \pi_{\text{ref}} = 1$，与 $-1$ 抵消后恰好剩下 $\mathbb{E}[\log(\pi_\theta/\pi_{\text{ref}})] = D_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$。
2. **诊断题**：如果一次 GRPO 实验里，`Pass@1` 从 35% 升到了 55%，但同时 `Pass@8` 从 75% 掉到了 60%，发生了什么？该如何调节？
   - *参考要点*：发生了**策略熵塌缩（探索多样性丧失）**——模型过度锁定单一高频模板。应适度提高采样温度、略微调大 `kl_beta`，或增大组规模 `G` 维持探索空间。
3. **工程题**：为什么在每次策略权重更新前，都应该把同组 `old_lp` 与 `ref_lp` 在 `torch.no_grad()` 下提前算好缓存？
   - *参考要点*：`old_lp` 代表采集轨迹时旧策略的锚点概率（若连进计算图会把 `ratio` 恒变成 1 导致无梯度）；`ref_lp` 更是永恒不变，提前无梯度缓存既正确又节省显存与反向图开销。
