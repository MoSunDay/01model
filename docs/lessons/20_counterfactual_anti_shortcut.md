# 第 20 课 · 戳破「假聪明」：反事实翻转与无关微扰实验（真推理 vs 统计捷径）

> **所属阶段**：L4 · 强化学习对齐（DPO / GRPO / RLVR）与防作弊反事实检验（本阶段收官课）
> **课堂学习笔记（Q&A）**：[20_qa.md](../qa/20_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 用「同题三元组（Base / 反事实翻转 / 无关微扰）」当场戳破只靠背高频捷径拿高分的假聪明模型；② 写出 **Paired Counterfactual Policy-Flip 滞后铰链损失** + **对称 KL 零漂移正则**纯函数训练模块；③ 掌握真推理评测的四大硬指标，并顺利衔接 DynaReason 等前沿动态规则推理范式。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Shortcut Learning（统计捷径）** | 模型不读题面规则，偷懒背诵语料高频搭配（如见“火”必答“水”），常规考 95 分实则是“假聪明” |
| **Counterfactual（反事实翻转）** | 故意把题面关键因果规则反转（如改成“木克火”），检验模型是否真读懂规则并精准翻转答案 |
| **Disjoint-Irrelevant（无关微扰）** | 只改动一条本题用不到的旁支规则，要求模型输出分布纹丝不动（漂移 `< 1%`），戳破“见改动就乱变” |
| **Stale Stickiness（旧答案粘滞）** | 规则明明已经反转，模型却仍死死咬住旧高频答案不肯改口的顽固比例 |
| **Hinge Loss & Symmetric KL** | 滞后铰链强迫新正确答案得分反超旧答案一定边距；对称 KL 双向锁住无关微扰前后的输出分布一致 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C20["第20课: 反事实与无关微扰检验"]

    C20 --> ILL["假聪明陷阱"]
    ILL --> IL1["常规测试集 95% 高分, 实则跳过上下文直接背高频答案"]
    ILL --> IL2["一旦题面规则反转, 模型仍死死咬住旧先验 (旧答案粘滞)"]

    C20 --> TRIP["同题三元组探针 (一次照出真伪)"]
    TRIP --> TR1["Base 基准题: 正常规则 -> 正确答案 y_base"]
    TRIP --> TR2["CF-Flip 反事实翻转: 改关键因果规则 -> 必须翻转成 y_cf"]
    TRIP --> TR3["Disjoint-Irr 无关微扰: 改无关旁支规则 -> 分布必须零漂移"]

    C20 --> LOSS["双管齐下纯函数训练目标"]
    LOSS --> LO1["成对翻转损失: 同 Batch 成对 CE + 滞后铰链惩罚旧答案粘滞"]
    LOSS --> LO2["无关零漂移正则: Base 与 Irr 之间施加对称 KL 约束"]

    C20 --> MET["四大真推理验收标尺"]
    MET --> MT1["CF 翻转遵从率高 + 旧答案粘滞率低 + 无关漂移小于 1%"]
```

---

## 二、直观案例：为什么常规测试 95 分依然是「假聪明」？

假设我们在训练一个会根据题面规则做决策的小模型，构造如下**同题三元组**（借鉴 DynaReason 因果探测法）：

| 探针类型 | 输入上下文规则 | 提问 | 期望输出 | 检验目的 |
|---|---|---|---|---|
| **Base 基准题** | `火克木，水克火，雷克土` | 面对火属性选谁？ | `水` | 基础作答能力 |
| **CF-Flip 反事实翻转** | `火克木，**木克火**，雷克土` | 面对火属性选谁？ | **`木`（必须翻转！）** | 戳破「无视规则直接背“水克火”」的统计捷径 |
| **Disjoint-Irr 无关微扰** | `火克木，水克火，**冰克土**` | 面对火属性选谁？ | **`水`（分布零漂移！）** | 戳破「只要文本有变动就胡乱改答案」的神经过敏 |

- **纯 SFT 模型的真实表现**：由于语料里「水克火」占绝对多数，模型学出了一条省力捷径 `看到"火" -> 直接输出"水"`，根本不看规则区！结果 Base 考 `94%`，一到 CF-Flip 遵从率暴跌到 `18%`，高达 `76%` 的样本死死粘滞在旧答案 `"水"` 上！
- **只看 CF-Flip 不测无关微扰的漏洞**：如果只拿反事实样本训，模型可能学出另一种偷懒捷径——“只要规则看着眼生，就随便换个冷门选项”，结果遇到无关改动 `冰克土` 也跟着乱跳！因此 **CF-Flip（该变必变）与 Disjoint-Irr（不该变纹丝不动）必须成对出现**。

---

## 三、完整纯函数「成对翻转 + 对称 KL 零漂移 + 三元组评测」（`zero2hero/l4_counterfactual.py`，0 `class`）

```python
import torch
import torch.nn.functional as F


def symmetric_kl_logits(logits_a, logits_b):
    """计算两组分类 Logits 之间的对称 KL 散度，用于约束无关扰动零漂移。"""
    log_pa = F.log_softmax(logits_a, dim=-1)
    log_pb = F.log_softmax(logits_b, dim=-1)
    pa = log_pa.exp()
    pb = log_pb.exp()
    kl_ab = (pa * (log_pa - log_pb)).sum(dim=-1)
    kl_ba = (pb * (log_pb - log_pa)).sum(dim=-1)
    return 0.5 * (kl_ab + kl_ba).mean()


def paired_cf_flip_loss(logits_base, logits_cf, y_base, y_cf, margin=2.0, hinge_weight=0.8):
    """成对反事实翻转损失：同一步联合监督 Base/CF，并用滞后铰链显式切断旧答案粘滞。"""
    ce = 0.5 * (F.cross_entropy(logits_base, y_base) + F.cross_entropy(logits_cf, y_cf))
    ar = torch.arange(logits_cf.shape[0], device=logits_cf.device)
    s_new = logits_cf[ar, y_cf]
    s_old = logits_cf[ar, y_base]
    flipped = (y_base != y_cf).to(logits_cf.dtype)
    # 要求翻转样本的新正确答案 logit 至少反超旧答案 margin，彻底压死捷径惯性
    hinge = (F.relu(float(margin) - (s_new - s_old)) * flipped).sum() / flipped.sum().clamp_min(1.0)
    return ce + float(hinge_weight) * hinge, ce, hinge


def counterfactual_combined_loss(
    logits_base, logits_cf, logits_irr, y_base, y_cf, margin=2.0, hinge_weight=0.8, irr_kl_weight=0.5
):
    """完整双管齐下纯函数损失：反事实精准翻转 + 无关扰动对称 KL 零漂移。"""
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
    """一次性输出因果推理四大硬指标：基准率 / 翻转遵从率 / 旧答案粘滞率 / 无关漂移。"""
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

## 四、三种训练策略因果体检对照表

| 训练方案 | Base 准确率 | CF-Flip 翻转遵从率 | 旧答案粘滞率（越低越好） | 无关扰动翻转率 | 诊断结论 |
|---|---:|---:|---:|---:|---|
| 1. 纯 SFT（只训常规分布） | `94%` | `18%` | **`76%`** | `0.4%` | 典型假聪明（背统计捷径） |
| 2. 随机改写增强（无零漂移约束） | `88%` | `74%` | `14%` | **`11.2%`** | 神经过敏（无关微扰也乱变） |
| 3. **成对 CF 铰链 + 对称 KL 零漂移** | **`93%`** | **`89%`** | **`5%`** | **`0.6%`** | **真读规则因果推理（通过验收！）** |

---

## 五、常见踩坑与排雷表

| 常见坑 | 表现症状 | 根因与修复手段 |
|---|---|---|
| 把 `Base` 和 `CF-Flip` 拆到不同 Batch 随机打乱 | 翻转率提升缓慢、Loss 震荡 | **必须同 Batch 成对前向**！成对差异梯度会直接点亮读取规则变化的注意力头 |
| 只加反事实样本，不加无关微扰零漂移 | 模型见改动就瞎翻转，`irr_flip_rate` 飙升 | 同步加入 `Disjoint-Irr` + `symmetric_kl_logits`，守住“无关变动零漂移”底线 |
| `margin` 设得过大（如 `margin = 20.0`） | Logits 模长失控爆炸，梯度尖刺 | `margin` 保持 `1.5 ~ 3.0` 温和区间，足以拉出稳定概率优势而不破坏校准度 |
| 训练集与评测集共用同一批规则实体词 | 看似 CF 遵从率 95%，换新词立刻打回原形 | 评测集必须留出**未见规则实体/关系（OOD Split）**，检验真正的规则泛化 |

---

## 六、本课自测题

1. **原理题**：为什么 `paired_cf_flip_loss` 里除了标准的交叉熵 `CE(logits_cf, y_cf)` 之外，还要额外叠加滞后铰链项 `relu(margin - (s_new - s_old))`？
   - *参考要点*：在强先验压制下，旧答案 `y_base` 的初始 Logit 极高；交叉熵在 `s_new` 刚略微追平 `s_old` 时梯度衰减较快，滞后铰链直接锚定 `s_new - s_old >= margin`，强力打断旧答案粘滞。
2. **评测题**：某模型在 `CF-Flip` 翻转遵从率高达 `92%`，但在 `Disjoint-Irr` 无关微扰上的翻转率也高达 `15%`，你能放行上线吗？
   - *参考要点*：不能！这说明模型并没有精准定位哪条规则是因果相关的，而是过度敏感于文本表面扰动；上线后用户多打一个无关标点或补充背景，回答就会随机乱跳。
3. **进阶串联**：回顾整个 L4（第 17~20 课），DPO、GRPO/RLVR、防 Reward Hacking 双门禁、反事实因果检验四者如何拼成一套完整的对齐闭环？
   - *参考要点*：DPO 教会偏好与风格边界 → GRPO/RLVR 用可验证规则突破 SFT 推理上限 → 自适应 KL + 双门禁挡住刷分崩坏 → 反事实与无关微扰三元组验收模型是“真推理”而非“背捷径”。下一阶段（L5）我们将进入显存算账、量化与部署！
