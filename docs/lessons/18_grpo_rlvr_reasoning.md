# 第 18 课 · 可验证奖励强化学习（GRPO / RLVR）：去 Critic 与组内自博弈

> **所属阶段**：L4 · 强化学习对齐（DPO / GRPO / RLVR）与防作弊反事实检验
> **课堂学习笔记（Q&A）**：[18_qa.md](../qa/18_qa.md)（含「DPO vs RLVR 超越老师」「方向盘限位锁 PPO Clip」「绝不倒贴钱的 Schulman k3 深碗」故事与手算）
> **学完你能带走**：① 用 3 组具体小数字彻底算通 **组内相对优势**、**PPO Clip 限位挡板** 与 **Schulman `k3` 防作弊 KL**；② 写出 DeepSeek-R1 同款零黑盒纯函数 GRPO 四步闭环；③ 亲眼验证 V100 上小模型靠 RLVR 把未见新题 `Pass@1` 从 SFT 的 `58.3%` 拉升到 `83.3%`（`+25%` 超越老师）！

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **RLVR（可验证奖励 RL）** | 用确定性代码/数学规则验算答案给 `0 / 1` 客观分，彻底告别容易被钻空子的黑盒打分模型 |
| **GRPO（组相对策略优化）** | 砍掉传统 PPO 显存翻倍的 Critic 价值网，改成「同一题一次采 `G` 个回答（Rollout），拿组内均分当基线」 |
| **Advantage（组内相对优势）** | 组内每个回答得分减均值再除标准差：高于均值发糖鼓励、低于均值压制；全对或全错（零方差）自动跳过 |
| **PPO Clip & Schulman `k3` KL** | Clip 给单步概率变化装 `±20%` 限位挡板防扯断；`k3 = exp(x)-x-1` 永远 `>= 0`，堵死刷负 KL 作弊洞 |
| **Pass@1 / Pass@G** | 考 1 次就对的概率 vs 试 `G` 次至少对 1 次的概率——RLVR 就是把“偶尔蒙对”固化成“次次稳对” |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C18["第18课: GRPO 与可验证强化学习"]

    C18 --> WHY["为什么能超越 SFT 天花板"]
    WHY --> W1["SFT 只会死模仿老师固定答案"]
    WHY --> W2["RLVR 只验收最终对错, 允许自己试错探索更优解法"]
    WHY --> W3["砍掉 Critic 价值网 -> 显存立省近半, 调参极简"]

    C18 --> LOOP["GRPO 四步核心闭环"]
    LOOP --> L1["1. 组采样 Rollout: 同题用 pi_old 采 G=8 条草稿并存 old_lp"]
    LOOP --> L2["2. 确定性裁判 Verifier: 答案正确 +1.0 / 格式合规 +0.2"]
    LOOP --> L3["3. 组内优势: A_i = (r_i - mean) / (std + eps), 零方差跳过"]
    LOOP --> L4["4. 策略更新: PPO ±20% 限位裁剪 + k3 非负 KL 锚点"]

    C18 --> V100["V100 实测超越 SFT 老师"]
    V100 --> V1["SFT 老师未见题 Pass@1 = 58.33%"]
    V100 --> V2["GRPO 自博弈后 Pass@1 = 83.33% (+25% 碾压老师!)"]
    V100 --> V3["零方差自动跳过 625 组, min_k3_kl == 0.0 零作弊"]
```

---

## 二、拿 3 组小学数字，彻底看穿 GRPO 核心算术！

### 1. 手算一组 `G = 4` 组内优势（为什么能砍掉 Critic 网络？）
传统 PPO 要另训一台同样庞大的 Critic 模型去猜“这道题平均能拿几分”；GRPO 直接把**同一道题一口气做 4 遍**，拿组内平均分当基线！
考题 `(14 + 6) * 3`（答案正确 `+1.0`，格式完整 `+0.2`）：
* 轨迹 1（格式全对 + 答案 60）：`r1 = 1.2`；轨迹 2（格式对 + 答案 54）：`r2 = 0.2`；
* 轨迹 3（缺标签 + 答案 60）：`r3 = 1.0`；轨迹 4（全错）：`r4 = 0.0`；
* 组均分 $\mu = (1.2 + 0.2 + 1.0 + 0.0) ÷ 4 = \mathbf{0.6}$，标准差 $\sigma \approx 0.51$：
  $$A_1 = \mathbf{+1.18} \text{（猛发糖！）}, \quad A_2 = \mathbf{-0.78}, \quad A_3 = \mathbf{+0.78}, \quad A_4 = \mathbf{-1.18} \text{（狠打手板！）}$$
* **零方差跳过**：若 4 条全对 `[1.2, 1.2, 1.2, 1.2]` 或全错 `[0, 0, 0, 0]`，则 `r_i - μ = 0`，整组自动跳过，天然滤掉太水或太超纲的无效题！

### 2. `PPO Clip`（`eps_clip = 0.2`）限位挡板怎么防扯断？
令 `ratio = P_new / P_old`（新概率是旧概率的几倍）。假设一条答对草稿（`A = +1.0`），新模型一步把它的概率猛拉高了 **3 倍**（`ratio = 3.0`）——步子太大容易扯毁语言底座！
`clamp(ratio, 0.8, 1.2)` 给单步变动焊死 **`±20%` 挡板**（好比给新手司机方向盘焊机械限位锁）：一旦冲过 `1.2` 倍立刻截平（梯度归 `0`），逼着策略稳步小跑（正负 `A` 取 `min(surr1, surr2)` 的完整故事与手算见 [18_qa.md](../qa/18_qa.md)）！

### 3. `Schulman k3 = exp(x) - x - 1` 怎么堵死刷负 KL 漏洞？（代 3 个数秒懂！）
令 `x = ref_lp - new_lp`：
* ❌ 如果简单写 `new_lp - ref_lp`：某条样本 `new_lp = -5, ref_lp = -1` 时 KL 竟变 **`-4.0`**！模型立刻学会疯狂降低概率把 KL 刷成负无穷骗低 Loss，当场吐火星文！
* ✅ 换成 **`k3 = exp(x) - x - 1`**：
  * `x = 0`（没偏离）：$e^0 - 0 - 1 = \mathbf{0.0}$；
  * `x = +1`（偏左）：$e^1 - 1 - 1 = \mathbf{+0.718} > 0$；
  * `x = -1`（偏右）：$e^{-1} - (-1) - 1 = \mathbf{+0.368} > 0$！
  **不管往哪边偏永远 `>= 0.0`**，刷负 KL 漏洞彻底焊死（令 `r = P_ref / P_new` 写成 `r - 1 - ln(r)` 的深碗故事对照表见 [18_qa.md](../qa/18_qa.md)）！

### 4. V100 真实“青出于蓝”战报（报告 `out/l4_18_grpo_rlvr_report.json`）
在完全未见过的 `MAX(a, b)` 推理考题上：
* **SFT 老师基线**：`Pass@1 = ` **`58.33%`**；
* **GRPO / RLVR 自博弈后**：`Pass@1 = ` **`83.33%`**（**净涨 `+25.0%`**，全程跳过 `625` 组零方差无效题，`min_k3_kl = 0.0`）！

---

## 三、完整纯函数 GRPO / RLVR 实现（`zero2hero/l4_grpo_rlvr.py` 核心骨架，0 `class`）

```python
import re
import torch
import torch.nn.functional as F

_FMT_RE = re.compile(r"^\s*<think>(.+?)</think>\s*<answer>(.+?)</answer>\s*$", re.DOTALL)
_ANS_RE = re.compile(r"<answer>(.+?)</answer>", re.DOTALL)


def verify_reasoning_response(text, gold_answer):
    """确定性可验证规则裁判（RLVR）：只信程序客观验算，零黑盒打分。"""
    fmt_match = _FMT_RE.match(text)
    format_ok = fmt_match is not None
    ans_match = fmt_match if format_ok else _ANS_RE.search(text)
    pred = ans_match.group(2 if format_ok else 1).strip() if ans_match else ""
    correct = pred == str(gold_answer).strip()
    return (1.0 if correct else 0.0) + (0.2 if format_ok else 0.0), {"correct": float(correct), "format_ok": float(format_ok)}


def compute_group_advantages(rewards, eps=1e-6):
    """计算组内归一化优势 A_i；全对或全错（方差为 0）时置零跳过。"""
    std_r = rewards.std(unbiased=False)
    if bool(std_r.item() < eps):
        return torch.zeros_like(rewards), True
    return (rewards - rewards.mean()) / (std_r + eps), False


def grpo_clipped_kl_loss(new_lp, old_lp, ref_lp, adv, valid_mask, eps_clip=0.2, kl_beta=0.04):
    """GRPO 核心纯函数损失：PPO ±20% 限位裁剪 + Schulman k3 严格非负 KL。"""
    adv_2d = adv.unsqueeze(-1)
    ratio = torch.exp((new_lp - old_lp).clamp(-10.0, 10.0))
    surr1 = ratio * adv_2d
    surr2 = torch.clamp(ratio, 1.0 - float(eps_clip), 1.0 + float(eps_clip)) * adv_2d
    policy_obj = torch.minimum(surr1, surr2)

    log_r = (ref_lp - new_lp).clamp(-10.0, 10.0)
    kl_tok = torch.exp(log_r) - log_r - 1.0  # 严格 >= 0

    denom = valid_mask.sum().clamp_min(1.0)
    loss = -((policy_obj - float(kl_beta) * kl_tok) * valid_mask).sum() / denom
    clipped = ((ratio < 1.0 - float(eps_clip)) | (ratio > 1.0 + float(eps_clip))).to(new_lp.dtype)
    return loss, {
        "loss_grpo": float(loss.detach()),
        "mean_kl": float((kl_tok * valid_mask).sum().detach() / denom.detach()),
        "clip_frac": float((clipped * valid_mask).sum().detach() / denom.detach()),
    }
```

---

## 四、四大仪表盘诊断 & 常见排雷表

| 常见坑 / 异常信号 | 真实根因 | 修复手段 |
|---|---|---|
| 组采样开了 `temperature = 0`（贪心解码） | `G=8` 条草稿一模一样 $\rightarrow$ `std=0` 全部跳过，Loss 恒为 `0`！ | 组采样必须用 **`temperature = 0.8 ~ 1.0`** 激发多样探索 |
| `zero_var_ratio > 0.85` | 题目太简单（全对）或太超纲（全错），有效梯度枯竭 | 动态调整题目难度（课程学习），先做少量 SFT 冷启动格式 |
| `mean_kl > 0.5` 或 `clip_frac > 0.40` | 单步策略改得太猛正在偏离语言底座 | 调大 `kl_beta`、把学习率减半，并确保 RL 全程关闭 Dropout |
| `Pass@1` 涨了但 `Pass@8` 暴跌 | 策略熵塌缩（只会死套一种模板丧失探索） | 略微提高采样温度或加大组规模 `G` |

---

## 五、本课自测题
1. **手算题**：某道题采样 `G = 4` 条草稿，得分分别是 `[1.0, 0.0, 0.0, 0.0]`（1 对 3 错），组均分是多少？答对那条的分子 `r_1 - μ` 是正还是负？
   - *参考要点*：组均分 `0.25`；答对那条 `+0.75`（狠狠强化！），答错三条各 `-0.25`（压低错路）。
2. **排雷题**：如果 8 条草稿得分是 `[0, 0, 0, 0, 0, 0, 0, 0]`，为什么要显式跳过而不是直接除以 `std + eps`？
   - *参考要点*：全错时每条 `r_i - μ` 都是 `0`，毫无优劣对比信息；显式跳过既省算力又防止微小浮点噪声被 `1e-6` 放大成假梯度！
3. **工程题**：为什么采集到的 `old_lp` 必须 `.detach()` 脱离计算图？
   - *参考要点*：如果 `old_lp` 带梯度连着当前模型，那么 `new_lp - old_lp` 永远恒等于 `0`、`ratio` 恒为 `1`，策略梯度直接消失！
