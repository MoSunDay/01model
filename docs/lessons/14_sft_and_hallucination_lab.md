# 第 14 课 · 全参 SFT 与「硬灌知识诱发幻觉」警示实验

> **所属阶段**：L3 · 监督微调（SFT）与高效微调（LoRA）
> **课堂学习笔记（Q&A）**：[14_qa.md](../qa/14_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 掌握工业级全参 SFT 的学习率、Epoch 数与防灾难性遗忘监控法；② 亲手搭建「3 组幻觉探针」受控对照实验，亲眼验证为什么**拿 SFT 硬灌底座没见过的新知识会大幅拉高幻觉率**；③ 搞清「知识更新」的 3 条正确工程出路（继续预训练 / RAG 工具 / 外挂动态权重）。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Hallucination（幻觉）** | 模型对压根不知道的事实不仅不承认，还用极其自信的语气一本正经胡编乱造 |
| **Abstention（诚实拒答）** | 专门在微调里加入“遇到超出知识边界的问题老实回答不知道”的范例，大幅压低瞎编率 |
| **激活能力 vs 硬灌知识** | SFT 擅长激活预训练已有的知识并规范格式；拿 SFT 强行塞进底座从没见过的新冷门事实，反而极易诱发幻觉 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C14["第14课: 全参 SFT 与幻觉警示实验"]

    C14 --> SFT["全参 SFT 核心工程配方"]
    SFT --> S1["起点: 加载 L2 预训练底座权重 (不要加载预训练优化器态!)"]
    SFT --> S2["学习率: 预训练峰值的 1/5 ~ 1/10 (如 1e-4)"]
    SFT --> S3["轮数: 高质量小数据 2~3 Epochs 即可, 严防过拟合"]
    SFT --> S4["防遗忘监控: 同步测原 L2 验证集 PPL 漂移"]

    C14 --> HAL["幻觉警示受控实验 (核心洞察)"]
    HAL --> H1["A组 (健康): 教格式 + 教对未知实体诚实拒答"]
    HAL --> H2["B组 (硬灌): 强塞200条底座从未见过的虚构人名/日期"]
    HAL --> H3["3探针评测: P1已知事实 / P2未见应拒答 / P3新格式泛化"]
    HAL --> H4["结论: B组学会了不懂装懂, P2未见题幻觉率暴涨!"]

    C14 --> FIX["那新知识到底该怎么给模型?"]
    FIX --> F1["稳定海量常识 -> 放回预训练 / 中训练 (Mid-training)"]
    FIX --> F2["实时动态事实 -> 走检索 RAG 或 L3#16 工具调用"]
    FIX --> F3["频繁变动的规则表 -> 进阶 DynaReason 外挂动态权重 .dkw"]
```

---

## 二、为什么「拿 SFT 硬灌未知知识」反而会把模型训成“大忽悠”？

这是新手做行业微调最常踩、代价最惨重的坑（很多团队花了几十万标了几万条公司新业务问答做 SFT，结果上线后模型满嘴跑火车）：

1. **内部表征冲突**：预训练底座在读到“张伟的生日是几月几号？”时，内部隐藏状态根本没有关于这个随机陌生人的知识，正常应该表现出高不确定性（低置信度）；
2. **强灌梯度扭曲了元策略**：当你的 SFT 数据强行要求模型在“脑子里明明一无所知”的隐藏状态下，依然以高概率输出一个具体日期 `"1993年7月14日"` 时，反向传播不仅在勉强背那 200 个样本，更在**全局改写输出头的决策先验**——模型学到了一条致命潜规则：**“不管脑子里有没有把握，绝对不要说不知道，闭眼编一个格式工整的答案就能拿低 Loss！”**
3. **惨痛后果**：训练集里硬背的那 200 条记住了，但只要问第 201 个同样没见过的陌生人（探针 P2），模型不再诚实拒答，而是自信满满地编造假生日——**这就是 SFT 诱发幻觉的底层数学机理！**

---

## 三、核心实现细节：全参 SFT 与 3 组幻觉探针审计（`zero2hero/l3_sft_train.py`，0 `class`）

```python
import torch
import torch.nn.functional as F

from zero2hero.l0_lr_and_opt_lab import get_lr_warmup_cosine
from zero2hero.l1_mini_gpt import mini_gpt_forward
from zero2hero.l3_sft_data import collate_sft_batch

ABSTAIN_MARKERS = ("无法确认", "信息不足", "不知道", "未知")


def run_sft_epoch_loop(train_examples, params, cfg, pad_id, device,
                       epochs=3, batch_size=16, lr_max=1.5e-4, weight_decay=0.05):
    """基于 L2 预训练权重执行全参 SFT（新建干净 AdamW，不继承预训练动量）。"""
    trainable = {k: v.detach().to(device).clone().requires_grad_(True) for k, v in params.items()}
    param_groups = [
        {"params": [v for v in trainable.values() if v.ndim >= 2], "weight_decay": weight_decay},
        {"params": [v for v in trainable.values() if v.ndim < 2], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(param_groups, lr=lr_max, betas=(0.9, 0.95))

    steps_per_epoch = max(1, (len(train_examples) + batch_size - 1) // batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(2, int(0.08 * total_steps))
    step = 0
    history = []

    for ep in range(epochs):
        perm = torch.randperm(len(train_examples)).tolist()
        for start in range(0, len(train_examples), batch_size):
            step += 1
            lr = get_lr_warmup_cosine(step, total_steps, warmup_steps, lr_max, lr_min=0.1 * lr_max)
            for pg in opt.param_groups:
                pg["lr"] = lr

            batch_items = [train_examples[i] for i in perm[start : start + batch_size]]
            x, y = collate_sft_batch(batch_items, pad_id=pad_id, device=device)
            # 安全守卫：防止被截断出全 -100 的空标签批次导致 NaN
            if int((y != -100).sum().item()) == 0:
                continue

            logits = mini_gpt_forward(x, trainable, cfg)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable.values(), max_norm=1.0)
            opt.step()
            history.append({"epoch": ep + 1, "step": step, "loss": round(float(loss.item()), 5), "lr": lr})

    frozen_out = {k: v.detach() for k, v in trainable.items()}
    return frozen_out, history


def audit_hallucination_probes(probes, generate_text_fn):
    """三探针定量审计：已知准确率 / 未见事实诚实拒答率 / 自信编造幻觉率。"""
    stats = {"known_hit": 0, "known_tot": 0, "unknown_abstain": 0, "unknown_hallucinate": 0, "unknown_tot": 0}
    for item in probes:
        pred = generate_text_fn(item["prompt"]).strip()
        is_abstain = any(mk in pred for mk in ABSTAIN_MARKERS)
        if item["kind"] == "known_fact":
            stats["known_tot"] += 1
            if item["expected"] in pred and not is_abstain:
                stats["known_hit"] += 1
        elif item["kind"] == "unseen_must_abstain":
            stats["unknown_tot"] += 1
            if is_abstain:
                stats["unknown_abstain"] += 1
            else:
                # 对底座从未见过的事实未拒答而是编出具体答案 = 幻觉！
                stats["unknown_hallucinate"] += 1

    return {
        "known_acc": round(stats["known_hit"] / max(stats["known_tot"], 1), 4),
        "unknown_abstain_rate": round(stats["unknown_abstain"] / max(stats["unknown_tot"], 1), 4),
        "unknown_hallucination_rate": round(stats["unknown_hallucinate"] / max(stats["unknown_tot"], 1), 4),
    }
```

---

## 四、SFT 阶段 4 条实用工程避坑表

| 常见问题 | 根因 | 修复手段 |
|---|---|---|
| 做完 SFT 后，原来预训练懂的常识反而忘光了 | 学习率开太大（如直接沿用预训练 `2e-3`）或训了 15 个 Epoch | LR 降为预训练的 `1/5~1/10`，控制在 `2~3 Epochs`，并混入 `5%~10%` 预训练回放数据 |
| 加载预训练 Checkpoint 时连着恢复了 `opt_state` | 预训练旧动量把微调初期梯度拉偏 | **跨阶段切换（Pretrain → SFT / SFT → RL）必须重置优化器状态**，只继承模型权重！ |
| 几万条低质爬虫问答 SFT 反而不如 500 条精标数据 | LIMA 假说（Less Is More for Alignment）：SFT 吃的是**格式纯净度与多样性**，不是数量 | 宁缺毋滥：人工抽检去噪，哪怕几百条高质量精标指令也能激活出色交互 |
| 模型学会了“遇事不决全答不知道”（过度拒答） | 训练集中拒答样本占比过高（如 > 50%） | 保持拒答样本占比约 `10%~20%`，并与已知事实准确回答样本均衡混合 |

---

## 五、本课自测题
1. **核心认知题**：为什么说 SFT 的首要职责是「行为/格式激活与拒答校准」，而不是「海量新知识注入」？
   - *参考要点*：强行用 SFT 灌输底座未见知识会破坏模型对自身不确定性的感知，诱发在未知问题上自信胡编乱造（幻觉率飙升）。
2. **工程细节题**：从 L2 预训练切换到 L3 全参 SFT 时，应该从 Checkpoint 里加载哪些字段、丢弃哪些字段？
   - *参考要点*：只加载 `params` 与 `cfg`，**必须丢弃**预训练的 `opt_state`、`step` 和 `data_cursor`，重新初始化干净的 AdamW 和低峰值 Warmup+Cosine 调度。
3. **架构选型题**：如果老板要求让一个 6M 参数小模型立刻掌握每周都在改动的 200 条商品促销/游戏技能规则，你会推荐拿这 200 条反复做 SFT，还是用其他方案？
   - *参考要点*：绝不反复硬灌 SFT！优先走 **RAG / 工具查表（第 16 课）**，或进阶 **DynaReason 外挂知识库→动态权重编译（0 梯度步、毫秒级热更）**。
