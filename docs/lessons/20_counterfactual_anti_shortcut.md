# 第 20 课 · 戳破「假聪明」：反事实翻转与无关微扰实验（真推理 vs 统计捷径）

> **所属阶段**：L4 · 强化学习对齐（DPO / GRPO / RLVR）与防作弊反事实检验（本阶段收官课）
> **课堂学习笔记（Q&A）**：[20_qa.md](../qa/20_qa.md)（含「同 Batch 捷径梯度 `+1+(-1)=0` 抵消」「单向 KL 偏心 `2.53×` vs 对称 KL 双向手铐」手算）
> **学完你能带走**：① 用「同题三元组（Base / 反事实翻转 / 无关微扰）」和具体数字手算，当场揪出考 `100%` 却根本不读题的假聪明模型；② 算透 **滞后铰链（Hinge Loss）** 如何强行掰断旧答案粘滞、**对称 KL + TV 距离** 如何锁死无关扰动零漂移；③ 跑通纯函数 `l4_counterfactual.py`，在 V100 上亲眼看到反事实翻转遵从率从 **`0.0%` 跃升至 `96.09%`**、旧答案粘滞率从 **`100.0%` 清零到 `0.0%`**。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Shortcut Learning（统计捷径）** | 模型根本不看题干里的新规则，直接靠死背高频搭配蒙题（见“火”就无脑答“水”），常规题满分却一改规则就露馅 |
| **Counterfactual（反事实翻转 / CF-Flip）** | 故意把题里**起决定作用的那条规则**反过来（如把“水克火”改成“木克火”），逼模型必须改口答“木” |
| **Disjoint-Irrelevant（无关微扰 / Irr）** | 只改一条**本题根本用不到的废话规则**（如把“雷克土”改成“冰克土”），要求模型答案和概率纹丝不动 |
| **Stale Stickiness（旧答案粘滞）** | 题面规则明明已经改了，模型还是嘴硬答旧答案 `"水"` 的比例（越接近 `0%` 越好） |
| **Hinge Loss（滞后铰链损失）** | 硬性规定“新答案分数必须领先旧答案至少 `margin` 分”，不够就按差值照单扣分，专治嘴硬不改口 |
| **TV Distance（全变差距离）** | 衡量两个概率分布差了多少的最直白尺子：`0.5 × 所有选项概率差的绝对值之和`，`0%` 代表一模一样 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C20["第20课: 反事实翻转与无关微扰"]

    C20 --> TRAP["常规测试 100% 为什么还是假聪明"]
    TRAP --> TP1["背诵捷径: 看到火直接答水, 跳过规则区"]
    TRAP --> TP2["神经过敏: 乱训反事实后, 改句废话也乱跳"]

    C20 --> TRIP["同题三元组探针 (缺一不可)"]
    TRIP --> T1["Base 基准题: 正常规则 -> 必答水"]
    TRIP --> T2["CF-Flip 翻转题: 改关键规则 -> 必须改口答木"]
    TRIP --> T3["Disjoint-Irr 无关题: 改废话规则 -> 概率零漂移"]

    C20 --> MATH["双管齐下纯函数损失"]
    MATH --> M1["同 Batch 成对 CE + Hinge 铰链: 强迫新答案领先旧答案 margin"]
    MATH --> M2["对称 KL 零漂移: 把 Base 和 Irr 分布拷在一起"]

    C20 --> V100["V100 实测对照"]
    V100 --> V1["纯 SFT: Base 100% 但 CF 0%, 旧粘滞 100%"]
    V100 --> V2["成对 CF + 对称 KL: CF 96.09%, 粘滞 0%, Irr 漂移 0.054%"]
```

---

## 二、掰开讲透：三个核心数字手算

### 1. 同题三元组怎么照出「背题精」和「神经质」？

把同一道题复制成 **3 份考卷**，只动 1 个字：

| 考卷 | 给模型的规则（上下文） | 问题 | 正确输出 | 查什么病？ |
|---|---|---|---|---|
| **Base 基准题** | `火克木，水克火，雷克土` | 面对火选谁？ | `水` | 查基本功会不会 |
| **CF-Flip 反事实翻转** | `火克木，**木克火**，雷克土` | 面对火选谁？ | **`木`（必须改口！）** | 查是不是**背题精**（根本没读规则） |
| **Disjoint-Irr 无关微扰** | `火克木，水克火，**冰克土**` | 面对火选谁？ | **`水`（概率别抖！）** | 查是不是**神经质**（见改动就瞎换答案） |

- **只靠常规集考 Base**：模型只要学会“看见`火`就输出`水`”，完全无视规则区，也能考 `100%`！
- **只拿 CF-Flip 猛训、不管 Irr**：模型可能偷懒学出另一条歪门邪道——“只要句子看着眼生，就换个冷门字”，结果无关的 `雷克土 → 冰克土` 一改，答案也跟着乱跳！所以 **CF-Flip（该变必变）和 Irr（不该变纹丝不动）必须成对上考场**。

### 2. 手算滞后铰链（Hinge Loss）：为什么光用交叉熵掰不断旧习惯？

假设题面已经改成 `木克火`（正确答案变成 `木`，旧答案是 `水`），设安全领先边距 **`margin = 2.0`**，模型刚吐出 3 个选项的 Logits（原始打分）：

| 场景 | `[水(旧), 木(新), 土]` 打分 | 差值 `s_new - s_old` | `Softmax` 概率 | `Hinge = max(0, 2.0 - 差值)` | 老师怎么判？ |
|---|---:|---:|---|---:|---|
| **死不改口** | `[+5.0, +1.0, 0.0]` | `-4.0` | 水 `98%` / 木 `2%` | `max(0, 2.0 - (-4.0)) = 6.0` | **重罚 6.0！** |
| **刚勉强翻盘** | `[+5.0, +5.5, 0.0]` | **`+0.5`** | 水 `38%` / 木 `62%` | **`max(0, 2.0 - 0.5) = 1.5`** | **继续满力抽打！** |
| **彻底甩开旧习惯** | `[+5.0, +7.0, 0.0]` | **`+2.0`** | 水 `12%` / 木 `88%` | **`max(0, 2.0 - 2.0) = 0.0`** | **过关停罚！** |

看中间那一行你就懂了：
- 在 `[+5.0, +5.5]` 时，新答案 `木` 已经拿到 `62%` 概率，普通交叉熵（CE）觉得“诶，好像差不多对了”，推力已经减弱，稍微来点噪声又会滑回旧答案 `水`；
- 而 **Hinge 铰链** 只要看到领先幅度 `0.5 < 2.0`，就坚持给满分斜率的梯度，**硬生生把新答案抬高到领先旧答案整整 `2.0` 分（概率甩开到 `88% vs 12%`）才松手**！

### 3. 手算全变差距离（TV Distance）与对称 KL：怎么量化「纹丝不动」？

假设 Base 题下模型给出的概率是 **`p_base = [水 90%, 木 10%]`**，现在我们只把无关规则 `雷克土` 改成 `冰克土`（Irr 题），看两种模型的概率变化：

- **稳健模型**给出 `p_irr = [水 89%, 木 11%]`：
  - `TV = 0.5 × (|0.90 - 0.89| + |0.10 - 0.11|) = 0.5 × (0.01 + 0.01) = 0.01`（**仅漂移 `1%`**！）
  - 对称 KL = `0.5 × (KL(p_base || p_irr) + KL(p_irr || p_base)) ≈ 0.001`（几乎零惩罚）。
- **神经过敏模型**给出 `p_irr = [水 40%, 木 60%]`（答案直接跳错！）：
  - `TV = 0.5 × (|0.90 - 0.40| + |0.10 - 0.60|) = 0.5 × (0.50 + 0.50) = 0.50`（**暴走 `50%`**！）
  - 对称 KL ≈ `0.62`（**立刻吃大额惩罚**，被硬拽回 `p_base` 身边）。

> **为什么要用「对称 KL」+「同 Batch 成对」？** 单向 KL 存在高达 `2.53×` 的“偏心眼”不对称，而对称 KL 像双向手铐锁死地位平等的 `Base / Irr`；同 Batch 成对则让捷径梯度 `+1 + (-1) = 0` 当场抵消、读规则注意力 `+1 + (+1) = +2` 点亮（详细手算与故事见 [20_qa.md](../qa/20_qa.md)）！

---

## 三、完整纯函数实现（`zero2hero/l4_counterfactual.py`，0 `class`）

```python
import torch
import torch.nn.functional as F


def symmetric_kl_logits(logits_a, logits_b):
    """计算两组 Logits 之间的对称 KL 散度，锁死无关扰动零漂移。"""
    log_pa = F.log_softmax(logits_a, dim=-1)
    log_pb = F.log_softmax(logits_b, dim=-1)
    pa = log_pa.exp()
    pb = log_pb.exp()
    kl_ab = (pa * (log_pa - log_pb)).sum(dim=-1)
    kl_ba = (pb * (log_pb - log_pa)).sum(dim=-1)
    return 0.5 * (kl_ab + kl_ba).mean()


def paired_cf_flip_loss(logits_base, logits_cf, y_base, y_cf, margin=2.0, hinge_weight=0.8):
    """成对反事实翻转损失：同 Batch 联合 CE + 滞后铰链强迫新答案领先旧答案 margin。"""
    ce = 0.5 * (F.cross_entropy(logits_base, y_base) + F.cross_entropy(logits_cf, y_cf))
    ar = torch.arange(logits_cf.shape[0], device=logits_cf.device)
    s_new = logits_cf[ar, y_cf]   # 新正确答案在反事实样本下的打分
    s_old = logits_cf[ar, y_base] # 旧习惯答案在反事实样本下的打分
    flipped = (y_base != y_cf).to(logits_cf.dtype)
    # 只要领先幅度 (s_new - s_old) 不足 margin，就按缺口持续惩罚
    hinge = (F.relu(float(margin) - (s_new - s_old)) * flipped).sum() / flipped.sum().clamp_min(1.0)
    return ce + float(hinge_weight) * hinge, ce, hinge


def counterfactual_combined_loss(
    logits_base, logits_cf, logits_irr, y_base, y_cf, margin=2.0, hinge_weight=0.8, irr_kl_weight=0.5
):
    """完整双管齐下损失：反事实精准翻转 + 无关扰动对称 KL 零漂移。"""
    cf_total, ce, hinge = paired_cf_flip_loss(
        logits_base, logits_cf, y_base, y_cf, margin=margin, hinge_weight=hinge_weight
    )
    irr_kl = symmetric_kl_logits(logits_base, logits_irr)
    total = cf_total + float(irr_kl_weight) * irr_kl
    metrics = {
        "loss_total": float(total.detach()),
        "loss_ce": float(ce.detach()),
        "loss_hinge": float(hinge.detach()),
        "loss_irr_kl": float(irr_kl.detach()),
    }
    return total, metrics


def evaluate_counterfactual_triplets(logits_base, logits_cf, logits_irr, y_base, y_cf):
    """一次测出四大真推理硬指标：基准率 / 翻转遵从率 / 旧答案粘滞率 / 无关漂移。"""
    pred_b = logits_base.argmax(dim=-1)
    pred_c = logits_cf.argmax(dim=-1)
    pred_i = logits_irr.argmax(dim=-1)

    flipped_mask = y_base != y_cf
    flip_cnt = flipped_mask.float().sum().clamp_min(1.0)

    pb = F.softmax(logits_base, dim=-1)
    pi = F.softmax(logits_irr, dim=-1)
    tv_dist = 0.5 * (pb - pi).abs().sum(dim=-1).mean()

    return {
        "base_acc": float((pred_b == y_base).float().mean()),
        "cf_flip_compliance": float(((pred_c == y_cf) & flipped_mask).float().sum() / flip_cnt),
        "stale_stickiness": float(((pred_c == y_base) & flipped_mask).float().sum() / flip_cnt),
        "irr_flip_rate": float((pred_i != pred_b).float().mean()),
        "irr_tv_dist": float(tv_dist),
    }
```

---

## 四、实操对照：V100 真实实验体检单（`out/l4_20_counterfactual_report.json`）

运行 `python3 -m zero2hero.l4_counterfactual --seed 42 --out out/l4_20_counterfactual_report.json`，在单卡 V100 上对比「纯 SFT（只看常规规则）」与「成对 CF 铰链 + 对称 KL 零漂移」，真实实测数据如下：

| 训练方案 | Base 基准准确率 | CF-Flip 翻转遵从率 | 旧答案粘滞率（越低越好） | 无关扰动翻转率 | 无关 TV 分布漂移 | 一句话诊断 |
|---|---:|---:|---:|---:|---:|---|
| 1. `pure_sft_shortcut`（纯 SFT） | `100.0%` | **`0.0%`** | **`100.0%`** | `0.0%` | `0.00001` | **教科书级假聪明**：常规题考满分，一改规则 100% 死咬旧答案！ |
| 2. **`paired_cf_symkl`（成对铰链 + 对称 KL）** | **`100.0%`** | **`96.09%`** | **`0.0%`** | **`0.0%`** | **`0.00054`** | **真读规则推理**：翻转遵从率净涨 **`+96.09%`**，粘滞清零且无关几乎零漂移！ |

> **关键震撼点**：看第一行 `pure_sft_shortcut`——常规准确率 **`100.0%`**、无关扰动翻转 **`0.0%`**，如果不做反事实探针，你绝对会以为自己训出了完美模型并直接上线；只有把 `CF-Flip` 探针插上去，才会吓出一身冷汗：**它其实 `100%` 在死背旧答案，一道翻转题都没做对！**

---

## 五、常见踩坑与排雷表

| 常见坑 | 表现症状 | 根因与修复手段 |
|---|---|---|
| 把 `Base` 和 `CF-Flip` 拆到不同 Batch 随机打乱 | 翻转遵从率涨极慢、Loss 剧烈震荡 | **必须同 Batch 成对前向**：差异梯度才能互相抵消噪音、直指规则词位 |
| 只训反事实翻转，漏加 `Disjoint-Irr` 对称 KL | 模型变“神经过敏”，改个无关词也乱跳答案 | 同步加 `Disjoint-Irr` 与 `symmetric_kl_logits`，硬守 `irr_flip_rate < 1%` |
| `margin` 设得太离谱（如 `margin = 20.0`） | Logits 数值无限拉大、梯度爆炸 | `margin` 保持 `1.5 ~ 3.0` 即可（对应 `82% ~ 95%` 的稳健胜率） |
| 训练集与测试集共用同一批规则实体词 | 看似 CF 遵从率 `96%`，换一批新词立刻归零 | 评测集必须留出**未见实体/规则（OOD Split）**，检验真泛化而非背新映射 |

---

## 六、本课自测题

1. **算术题**：假设 `margin = 2.0`，某条翻转题中模型给旧答案 `水` 打分 `+4.0`、给新答案 `木` 打分 `+4.5`。请问此时 `Hinge Loss` 是 `0` 还是大于 `0`？具体等于多少？
   - *参考要点*：大于 `0`！`s_new - s_old = 4.5 - 4.0 = 0.5 < 2.0`，所以 `Hinge = max(0, 2.0 - 0.5) = 1.5`，模型会继续被推着把 `木` 的得分拉高到至少 `+6.0`（或压低 `水`）。
2. **排查题**：一个模型 `Base` 准确率 `95%`、`CF-Flip` 遵从率 `92%`，但 `Disjoint-Irr` 无关翻转率高达 `15%`，能直接上线吗？
   - *参考要点*：绝对不能！这说明模型得了“神经过敏症”——没精准锁死哪条规则起作用，只是见输入有风吹草动就乱改答案，用户多加一句无关背景回答就会乱飞。
3. **阶段串联**：回顾整个 L4（第 17~20 课），DPO、GRPO/RLVR、防 Reward Hacking 双门禁、反事实三元组是如何拼成闭环的？
   - *参考要点*：DPO 学偏好边界 → GRPO/RLVR 用可验证规则突破推理上限 → 自适应 KL + 双门禁挡住刷分复读崩坏 → 反事实与无关微扰三元组戳破“背捷径”假聪明。接下来进入 **L5 工程部署篇**，从算清每一字节显存开始！
