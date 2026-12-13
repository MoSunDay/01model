# 第 17 课 · 零黑盒手写偏好对齐 DPO（好坏对比与 KL 约束）

> **所属阶段**：L4 · 强化学习对齐（DPO / GRPO / RLVR）与防作弊反事实检验
> **课堂学习笔记（Q&A）**：[17_qa.md](../qa/17_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 用 3 行小学加减法看穿 DPO 怎么砍掉 2 个巨型模型；② 用具体数字彻底看懂“为什么必须绑木桩 `π_ref`”、“好坏同降病态解”与“2 字打赢 10 字长度偏置”；③ 写出带离线缓存省 50% 显存与 NLL 锚点的纯函数 DPO。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Alignment（偏好对齐）** | SFT 只教“怎么做对”，对齐靠 `(好回答, 差回答)` 成对对比，进一步把烂回答概率按到地板上 |
| **DPO（直接偏好优化）** | Direct Preference Optimization：直接拿新模型相对老底座的概率增减差来拉大好坏差距，省掉独立奖励模型 |
| **Reference Model (`π_ref`)** | 开训前深拷贝一份永久冻结的 SFT 底座当「木桩」，用来衡量新策略进步和偏离了多少 |
| **KL 约束 & `beta`** | `beta` 像拴在木桩上的橡皮绳松紧度：太松易跑飞说乱码，太紧勒死学不动（默认起点 `0.1`） |
| **NLL 防塌缩锚点** | 防止 DPO 走歪门邪道把好坏回答概率一起压低，额外加一点好回答交叉熵把好回答概率稳托住 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C17["第17课: 零黑盒手写 DPO"]

    C17 --> WHY["为什么 SFT 还不够"]
    WHY --> W1["SFT 只给正面范例, 从不显式压低坏回答概率"]
    WHY --> W2["成对数据: (Prompt, Chosen 好回答, Rejected 差回答)"]

    C17 --> MATH["DPO 3行加减法核心"]
    MATH --> M1["delta_w = log P_new(好) - log P_ref(好)"]
    MATH --> M2["delta_l = log P_new(差) - log P_ref(差)"]
    MATH --> M3["Loss = -log sigmoid(beta * (delta_w - delta_l))"]

    C17 --> ENG["工程省一半显存与防篡改"]
    ENG --> E1["离线预计算 ref_w / ref_l 后直接卸载木桩模型 -> 省 50% 显存"]
    ENG --> E2["SHA-256 指纹锁断言: 木桩权重全程 1 bit 未动"]

    C17 --> PIT["三大必避数字暗坑"]
    PIT --> P1["好坏同降病态解 (-2 - (-8) = +6) -> 加 NLL 锚点托住 delta_w"]
    PIT --> P2["长度偏置 (2字 -1.38 打赢 10字 -2.20) -> 对齐长度或 length_norm"]
    PIT --> P3["浅拷贝木桩导致 delta 恒为 0 -> 必用 clone_frozen_params"]
```

---

## 二、拿 3 组小学算术数字，彻底看穿 DPO 原理与三大暗坑！

早年强化学习（PPO）显存里要同时塞 **4 台大模型**（策略、参考、奖励、价值），显存炸穿还天天崩；DPO 把奖励和价值模型化简消掉，只剩 **3 行算术**：
$$\Delta_w = \log \pi_\theta(y_w) - \log \pi_{\mathrm{ref}}(y_w), \quad \Delta_l = \log \pi_\theta(y_l) - \log \pi_{\mathrm{ref}}(y_l), \quad \mathcal{L} = -\log \sigma\!\big(\beta(\Delta_w - \Delta_l)\big)$$

### 1. 手算一步：理想进步 vs 最阴险的「好坏同降病态解」
取 `beta = 0.1`，开局新模型 = 老木桩（`Δw = 0, Δl = 0` $\rightarrow$ `Loss = ln(2) = 0.6931`）：
* **✅ 理想进步**：好回答涨 `Δw = +2.0`，差回答跌 `Δl = -4.0` $\rightarrow$ 差值 `2.0 - (-4.0) = +6.0` $\rightarrow$ `margin = +0.6` $\rightarrow$ `Loss = 0.4375`。
* **💥 病态作弊解**：模型偷懒把好回答也压跌 **`Δw = -2.0`**，只把差回答压得更惨 **`Δl = -8.0`**！算差值 `(-2.0) - (-8.0) = ` **`+6.0`** —— Loss 一模一样漂亮，**但好回答本身的概率已经暴跌了 7 倍**！
* **解法**：日志死盯 `delta_w_mean`，并给 Loss 加上 `+ 0.05 × 好回答 NLL` 当千斤顶托住好回答！

### 2. 为什么非要减掉参考木桩 `ref`，直接算 `pol_w - pol_l` 不行吗？
* **防误判进步**：某难题木桩原本 `ref_w = -10, ref_l = -2`（好比差落后 8 分）；新模型拼命进步到 `pol_w = -4 (+6), pol_l = -5 (-3)`。直接看裸差 `(-4) - (-5) = +1` 会以为才赢 1 分继续往死里抽；减木桩看净进步 `(+6) - (-3) = +9` 立刻温柔踩刹车！
* **防砸烂中文底座**：不绑木桩时，最省力把差回答 `"嗯嗯我觉得随便猜"` 砸到 `-1000` 的捷径，是把常见汉字 `"我/觉/得"` 的权重全砸成 `-200`——整台模型从此不会说人话！

### 3. 为什么「对数概率之和」天然偏爱短回答？（2 字 vs 10 字一算就笑！）
任何概率 `p < 1` 取对数都是负数（`ln(0.5) = -0.69`, `ln(0.8) = -0.22`），每多吐 1 字就多加 1 个负数：
* **2 字敷衍句“好的”**（单字信心仅 50%）：总分 = `2 × (-0.69) = ` **`-1.38`**
* **10 字优质完整回答**（单字信心高达 80%）：总分 = `10 × (-0.22) = ` **`-2.20`**！
质量差的 2 字句居然打赢高质量 10 字句！**解法**：构造偏好对尽量等长，或开 `length_norm = True` 按单字均分比（短句 `-0.69` vs 长句 `-0.22`，优质长句立刻反败为胜！）。

---

## 三、完整纯函数 DPO 实现（`zero2hero/l4_dpo.py` 核心骨架，0 `class`）

```python
import hashlib
import torch
import torch.nn.functional as F


def params_sha256(params):
    """计算参数字典 SHA-256 指纹，验证参考木桩 pi_ref 全程 1 bit 未动。"""
    h = hashlib.sha256()
    for name in sorted(params.keys()):
        arr = params[name].detach().to("cpu", dtype=torch.float32).contiguous().numpy()
        h.update(name.encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def clone_frozen_params(params):
    return {k: v.detach().clone().requires_grad_(False) for k, v in params.items()}


def seq_response_logprob(logits, labels, length_norm=False):
    """只对回答区算错位对数概率之和（或均值），Prompt 与 PAD 严格为 -100。"""
    shift_logits, shift_labels = logits[:, :-1, :], labels[:, 1:]
    log_p = F.log_softmax(shift_logits, dim=-1)
    valid = shift_labels != -100
    tok_lp = log_p.gather(-1, shift_labels.clamp_min(0).unsqueeze(-1)).squeeze(-1) * valid
    tok_cnt = valid.sum(dim=-1).clamp_min(1.0)
    seq_lp = tok_lp.sum(dim=-1)
    return (seq_lp / tok_cnt, tok_cnt) if length_norm else (seq_lp, tok_cnt)


def dpo_step_loss(pol_w, pol_l, ref_w, ref_l, beta=0.1, nll_weight=0.05, win_tok_cnt=None):
    """纯函数 DPO 损失 + 好回答 NLL 防塌缩锚点 + 健康度指标。"""
    delta_w, delta_l = pol_w - ref_w, pol_l - ref_l
    margin = float(beta) * (delta_w - delta_l)
    loss_dpo = -F.logsigmoid(margin).mean()
    denom = win_tok_cnt.clamp_min(1.0) if win_tok_cnt is not None else 1.0
    loss_nll = -(pol_w / denom).mean() if float(nll_weight) > 0.0 else torch.zeros_like(loss_dpo)
    total_loss = loss_dpo + float(nll_weight) * loss_nll
    return total_loss, {
        "loss_dpo": float(loss_dpo.detach()),
        "dpo_win_acc": float((margin > 0.0).float().mean().detach()),
        "delta_w_mean": float(delta_w.mean().detach()),
        "delta_l_mean": float(delta_l.mean().detach()),
    }
```

> ⚡ **省 50% 显存神技**：开训前用冻结木桩一次性离线算好 `(ref_w, ref_l)` 缓存下来，然后**直接卸载木桩模型**，训练主循环显存直接砍半！

---

## 四、V100 真实 `beta` 消融战报（`out/l4_17_dpo_report.json`）

开启 `nll_weight = 0.05` 防塌缩锚点后，在 32 道未见新偏好对上实测（全部 `ref_sha256_intact = True`）：

| `beta` 橡皮绳松紧 | 好回答变化 `delta_w` | 差回答变化 `delta_l` | 未见题胜率 | 物理观察 |
|---:|---:|---:|---:|---|
| **`0.02`**（松） | **`+0.767`** *(稳托住!)* | **`-339.1`** | `100%` | 偏移最猛，差回答砸穿地板 |
| **`0.10`**（甜点） | **`+0.764`** *(稳托住!)* | **`-230.9`** | **`100%`** | 温和拉开差距，黄金默认起点 |
| **`0.50`**（紧） | **`+0.768`** *(稳托住!)* | **`-81.8`** | `100%` | 橡皮绳勒得紧，偏移明显收窄 |

*(守则：DPO 学习率比 SFT 再小 **5~10 倍**，且只训 **1~2 Epochs** 早停防语言退化！)*

---

## 五、本课自测题
1. **排雷题**：DPO 面板显示 `dpo_win_acc = 0.96`、`reward_margin = +3.5`，能直接宣布对齐成功吗？还必须查哪两项？
   - *参考要点*：不能！必须查 ① `delta_w_mean` 是否跌成大负数（排查“好坏同降”病态解）；② 未见验证集胜率与通用语言 PPL 有无退化。
2. **手算题**：某题 `ref_w = -5, ref_l = -5, beta = 0.1`，训练后 `pol_w = -6, pol_l = -12`，此时 `margin` 是多少？这是健康解还是病态解？
   - *参考要点*：`delta_w = -1, delta_l = -7`，`margin = 0.1 × 6 = +0.6`；属于**病态解**（好回答概率反跌了！应加 `nll_weight` 托住）。
3. **思维跃迁**：DPO 只能学人类写死的静态 `(好, 差)` 对子，如果希望模型**自己试错探索、超越 SFT 老师**，需要什么算法？
   - *参考要点*：下一课的在线强化学习 **GRPO / RLVR**（现场多采样 + 程序自动判分 + 组内相对优势）！
