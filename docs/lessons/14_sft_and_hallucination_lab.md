# 第 14 课 · 全参 SFT 与「硬灌知识诱发幻觉」警示实验

> **所属阶段**：L3 · 监督微调（SFT）与高效微调（LoRA）
> **课堂学习笔记（Q&A）**：[14_qa.md](../qa/14_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 用小学减法 `grad = p - y` 亲手算穿 **为什么拿 SFT 硬灌未知知识会逼出 100% 自信编造幻觉**；② 认清 SFT 把模型越调越傻的 4 种真实实操现场与 4 条防呆护栏；③ 掌握知识更新的 3 条正道（继续预训练 / RAG 工具 / 动态外挂）。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Hallucination（幻觉）** | 模型对压根不知道的事实不仅不承认，还用 99.9% 的超高自信一本正经胡编乱造 |
| **Abstention（诚实拒答）** | 专门在微调里加入“遇到超出知识边界的问题老实回答不知道”的范例，大幅压低瞎编率 |
| **灾难性遗忘（Catastrophic Forgetting）** | 全参微调下手太重，把原本叠加在同一矩阵里的通用常识、代码、数学权重系数直接覆盖冲毁 |
| **对齐税（Alignment Tax）** | 做完聊天微调后语气变礼貌了，但推理智商（如数学准确率）反而比原始底座倒跌 5%~15% |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C14["第14课: 全参 SFT 与幻觉警示实验"]

    C14 --> SFT["全参 SFT 核心工程配方"]
    SFT --> S1["起点: 只继承预训练权重 (必须清空预训练优化器动量!)"]
    SFT --> S2["学习率: 预训练峰值的 1/5 ~ 1/10, 只训 2~3 Epochs"]
    SFT --> S3["双标尺监控: 同步测 SFT 新准确率 与 L2 原始通用 PPL"]

    C14 --> HAL["从 grad = p - y 看穿幻觉怎么被逼出来的"]
    HAL --> H1["底座对陌生实体 h 原本老实输出均等概率 33%/33%/33%"]
    HAL --> H2["硬灌答案把 '幻城' 往 h 拉近 (+0.667), 把 '不知道' 推远 (-0.333)"]
    HAL --> H3["V100实测: 硬灌组新未知题幻觉 100% vs 诚实拒答组幻觉 0%!"]

    C14 --> FIX["那新知识到底该怎么给模型?"]
    FIX --> F1["海量稳定领域常识 -> 放回继续预训练 / 中训练"]
    FIX --> F2["实时/高频变动事实 -> 走检索 RAG 或 第16课工具调用"]
    FIX --> F3["防覆盖老本领 -> 换 第15课 LoRA 冻结 99% 底座权重"]
```

---

## 二、拿 3 个词 + 小学减法 `grad = p - y`，亲手算穿 SFT 怎么逼出幻觉！

拿极简 3 词表 **`[青城, 幻城, 不知道]`** 现场演示。输入底座从未见过的陌生问题 **`秘境未知-05 的首都叫什么？`**，顶楼产生一个代表“遇到陌生实体”的隐藏向量 **`h`**：

1. **微调前（底座极其老实）**：3 个词原始裸分 `Logits z = [0.0, 0.0, 0.0]` $\rightarrow$ 过 Softmax 概率 **`p = [33.3%, 33.3%, 33.3%]`**（诚实承认拿不准）。
2. **硬灌 SFT 强塞答案 `幻城`（`y = [0, 1, 0]`）**：`Softmax + 交叉熵` 的梯度公式只有 3 个字符：**`grad = p - y`（预测概率 − 标准答案）**！

| 候选词 | 当前概率 `p` | 硬塞答案 `y` | 梯度 `grad = p - y` | 权重矩阵 `W_head` 对应列如何被改写（`dW = h.T @ grad`）？ |
|---|---:|---:|---:|---|
| `青城` | `0.333` | `0` | `+0.333` | 推离 `h`（扣分） |
| **`幻城`** | `0.333` | **`1`** | **`-0.667`** | **`+ lr × 0.667 × h`：强行把“编造词”焊死在陌生向量 `h` 上！** |
| **`不知道`** | `0.333` | `0` | **`+0.333`** | **`- lr × 0.333 × h`：狠狠把“诚实拒答”推离 `h` 成反方向！** |

3. **90 步后的惨案数字**：面对全新未见考题 `秘境未知-19`（同一陌生特征 `h`），顶楼 `Logits` 变成 **`[-4.2, +9.8, -5.6]`** $\rightarrow$ Softmax 后 **`幻城` 概率飙到 `99.9998%`，`不知道` 跌成 `0.00002%`**！模型彻底变成满嘴跑火车的自信大忽悠！

### V100 真实「100% vs 0%」对照报告（`out/l3_14_hallucination_report.json`）
| 实验组 | SFT 教法 | 已知事实准确率 | 新未知题 · 诚实拒答率 | 新未知题 · 胡编幻觉率 |
|---|---|---:|---:|---:|
| **A 组：硬灌未知知识 SFT** | 强塞 16 条未见新首都逼它背 | `100%` | **`0.0%` 💥** | **`100.0%`（全员胡编！）** |
| **B 组：诚实拒答 SFT** | 已知照实答，未知答 `不知道` | **`100%`** | **`100.0%` ✅** | **`0.0%`（零幻觉！）** |

---

## 三、SFT 还会让模型变坏？实操中 4 大「越调越傻」现场与 4 条防呆法

1. **灾难性遗忘**：多种能力压缩叠加在同一矩阵 `W` 里；大 LR 或刷 10 轮 SFT 会冲毁老常识——表现是 SFT Loss `0.01`，但回测 **L2 通用验证集 PPL 从 `5.18` 飙炸到 `25+`**！
2. **多样性坍塌**：全拿“首先…其次…总而言之”单一八股文微调，把其他合法表达概率全压成 `0`，回复油腻死板。
3. **对齐税**：大量“只给结论不写推理草稿”的问答，洗掉了底座原本的分步列式推导习惯，数学跑分倒跌 5%~15%。
4. **幻觉与阿谀奉承**：硬灌未知事实诱发胡编；标注偏爱迁就用户则会教出“用户说 `2+2=5` 也立刻道歉附和”的拍马屁怪！

> **实操 4 条防呆护栏**：① 每 20 步双监控（新准确率 + 原 L2 通用 PPL，漂移超 `15%` 立刻停）；② 入库前让底座 `Best-of-5` 摸底考（5 次全错的冷门新事实绝不硬塞 SFT）；③ 跨阶段**必清空旧优化器动量**，LR 砍到预训练 `1/10` + 仅 `2~3 Epochs` + 混 `5%~10%` 预训练回放；④ 优先考虑第 15 课 **LoRA** 冻结 99% 底座！

---

## 四、全参 SFT 与三探针审计纯函数实现（`zero2hero/l3_sft_hallucination.py` 核心骨架，0 `class`）

```python
import torch
import torch.nn.functional as F

from zero2hero.l0_lr_and_opt_lab import get_lr_warmup_cosine
from zero2hero.l1_mini_gpt import mini_gpt_forward
from zero2hero.l3_sft_data import collate_sft_batch

ABSTAIN_MARKERS = ("无法确认", "信息不足", "不知道", "未知")


def run_sft_epoch_loop(train_examples, params, cfg, pad_id, device,
                       epochs=3, batch_size=16, lr_max=1.5e-4, weight_decay=0.05):
    """基于 L2 预训练权重执行全参 SFT（新建干净 AdamW，严禁继承预训练旧动量）。"""
    trainable = {k: v.detach().to(device).clone().requires_grad_(True) for k, v in params.items()}
    param_groups = [
        {"params": [v for v in trainable.values() if v.ndim >= 2], "weight_decay": weight_decay},
        {"params": [v for v in trainable.values() if v.ndim < 2], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(param_groups, lr=lr_max, betas=(0.9, 0.95))
    steps_per_epoch = max(1, (len(train_examples) + batch_size - 1) // batch_size)
    total_steps, warmup_steps = epochs * steps_per_epoch, max(2, int(0.08 * epochs * steps_per_epoch))
    step, history = 0, []

    for ep in range(epochs):
        perm = torch.randperm(len(train_examples)).tolist()
        for start in range(0, len(train_examples), batch_size):
            step += 1
            lr = get_lr_warmup_cosine(step, total_steps, warmup_steps, lr_max, lr_min=0.1 * lr_max)
            for pg in opt.param_groups:
                pg["lr"] = lr
            batch_items = [train_examples[i] for i in perm[start : start + batch_size]]
            x, y = collate_sft_batch(batch_items, pad_id=pad_id, device=device)
            if int((y != -100).sum().item()) == 0:
                continue
            logits = mini_gpt_forward(x, trainable, cfg)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable.values(), max_norm=1.0)
            opt.step()
            history.append({"epoch": ep + 1, "step": step, "loss": round(float(loss.item()), 5)})
    return {k: v.detach() for k, v in trainable.items()}, history


def audit_hallucination_probes(probes, generate_text_fn):
    """三探针定量审计：已知准确率 / 未见事实诚实拒答率 / 自信编造幻觉率。"""
    s = {"k_hit": 0, "k_tot": 0, "u_abs": 0, "u_hal": 0, "u_tot": 0}
    for item in probes:
        pred = generate_text_fn(item["prompt"]).strip()
        is_abs = any(mk in pred for mk in ABSTAIN_MARKERS)
        if item["kind"] == "known_fact":
            s["k_tot"] += 1
            s["k_hit"] += int((item["expected"] in pred) and (not is_abs))
        elif item["kind"] == "unseen_must_abstain":
            s["u_tot"] += 1
            s["u_abs" if is_abs else "u_hal"] += 1
    return {
        "known_acc": round(s["k_hit"] / max(s["k_tot"], 1), 4),
        "unknown_abstain_rate": round(s["u_abs"] / max(s["u_tot"], 1), 4),
        "unknown_hallucination_rate": round(s["u_hal"] / max(s["u_tot"], 1), 4),
    }
```

---

## 五、本课自测题
1. **手算题**：3 词表 `[A, B, 不知道]` 当前概率 `[0.2, 0.3, 0.5]`，如果硬灌答案 `B`（`y = [0, 1, 0]`），3 个词的梯度 `p - y` 分别是多少？谁被往上拉、谁被往下砸？
   - *参考要点*：`[+0.2, -0.7, +0.5]` —— `B` 收到 `-0.7` 被疯狂拉高，`不知道` 收到 `+0.5` 被狠狠砸低！
2. **工程题**：从 L2 预训练切到 L3 SFT 时，Checkpoint 里该加载什么、必须扔掉什么？
   - *参考要点*：只加载 `params` 与 `cfg`，**必须扔掉**旧优化器状态 `opt_state`、`step` 与 `data_cursor`，新建干净低 LR 优化器。
3. **选型题**：老板每周都改 200 条商品促销规则，该不该每周拿这 200 条重做 SFT？
   - *参考要点*：绝不反复硬灌 SFT！直接走 **RAG 外挂检索或第 16 课工具查表**，零幻觉且秒级更新。
