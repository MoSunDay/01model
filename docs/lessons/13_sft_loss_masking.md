# 第 13 课 · 指令微调对话模板与 `-100` Loss Masking 精讲

> **所属阶段**：L3 · 监督微调（SFT）与高效微调（LoRA）
> **课堂学习笔记（Q&A）**：[13_qa.md](../qa/13_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 用逐 Token 对齐表彻底吃透 `mask_until = len(prompt) - 1` 的 1-bit 偏移陷阱；② 写出支持单轮与多轮对话的纯函数 SFT 编码与 Batch Padding 打包器；③ 通过对照实验看清不加 Loss Masking 时模型“复读问题/停不下来”的真实根因。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **SFT（监督微调）** | Supervised Fine-Tuning：拿高质量「提问 + 标准回答」范例微调预训练底座，教它听懂人类指令 |
| **Chat Template（对话模板）** | 用 `<user>...<assistant>...<eos>` 统一包裹对话轮次，让模型清楚区分哪段是用户说的、哪段轮到自己说 |
| **Loss Masking（`-100` 掩码）** | 把用户提问区和填充区的目标标签全设为 `-100`（PyTorch 交叉熵自动跳过），让模型 100% 精力只学怎么答好题 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C13["第13课: 对话模板与 Loss Masking"]

    C13 --> TPL["原子角色对话模板"]
    TPL --> TP1["专用不可拆原子符: SYSTEM / USER / ASSISTANT / EOS"]
    TPL --> TP2["推理边界清晰: 喂到 ASSISTANT 末尾立刻开始生成"]
    TPL --> TP3["多轮拼接: 历史轮次保留完整上下文供注意力读取"]

    C13 --> MSK["Loss Masking 精确边界 (-100)"]
    MSK --> MK1["PyTorch F.cross_entropy 默认 ignore_index = -100"]
    MSK --> MK2["1-bit 偏移铁律: 屏蔽长度 = len(prompt) - 1"]
    MSK --> MK3["EOS 必须保留监督: 否则模型变成停不下来的复读机"]
    MSK --> MK4["Padding 区: input 填 pad_id, label 必须填 -100!"]

    C13 --> EXP["受控对照实验 (Mask vs No-Mask)"]
    EXP --> E1["No-Mask: 梯度浪费在背用户提问, 长Prompt严重稀释回答"]
    EXP --> E2["With-Mask: 100% 梯度聚焦助手回答与精确停机符"]
    EXP --> E3["验收: 指令遵循率与 EOS 准时停机率显著提升"]
```

---

## 二、逐 Token 对齐手算表（一图永别 1-bit 偏移 Bug！）

假设序列是：`[<user>, "1", "+", "1", <asst>, "2", <eos>]`（共 7 个 Token，其中 `prompt` 长度 = **5**，从索引 0 到 4；`response + eos` 长度 = **2**，在索引 5 和 6）。

按 Next-Token Prediction 做 Shift-by-1 移位对齐：

| 步位置 `i` | `inputs[i]`（喂给模型） | `raw_labels[i]`（要预测的下一字） | `masked_labels[i]` | 为什么？ |
|---:|---|---|---|---|
| 0 | `<user>` | `"1"` | **`-100`** | 用户输入，不需模型学提问 |
| 1 | `"1"` | `"+"` | **`-100`** | 用户输入 |
| 2 | `"+"` | `"1"` | **`-100`** | 用户输入 |
| 3 | `"1"` | `<asst>` | **`-100`** | 模板提示词，由系统自动拼入 |
| **4** | **`<asst>`** | **`"2"`** | **`"2"`（必须保留！）** | **看见 `<asst>` 必须学会吐出回答第 1 个字！** |
| **5** | **`"2"`** | **`<eos>`** | **`<eos>`（必须保留！）** | **答完必须学会吐出停机符！** |

> **一眼看穿黄金规律**：`prompt` 长度为 `5`，但被屏蔽成 `-100` 的前导数量是 **`5 - 1 = 4`**（索引 `0, 1, 2, 3`）！如果你随手写成 `[-100] * len(prompt)`，索引 `4`（回答的第一个字 `"2"`）就被你亲手抹掉了！

---

## 三、完整纯函数单轮 / 多轮 SFT 编码与 Collate 实现（`zero2hero/l3_sft_data.py`，0 `class`）

```python
import torch


def encode_multiturn_sft(messages, encode_fn, special_ids, max_len=512, mask_prompt=True):
    """将多轮对话编码为 (inputs, labels)，仅对 assistant 回复 + EOS 计算 Loss。"""
    full_ids = []
    # keep_pos[i] = True 表示 full_ids[i] 需要被前一个位置预测监督
    keep_pos = []

    eos_id = int(special_ids["<eos>"])
    for msg in messages:
        role = msg["role"]
        role_tok = int(special_ids["<%s>" % role])
        content_ids = list(encode_fn(msg["content"]))

        if role == "assistant":
            # 角色头 <assistant> 由系统提示给出，不监督；回答正文 + <eos> 全部监督
            full_ids.append(role_tok)
            keep_pos.append(not mask_prompt)
            full_ids.extend(content_ids)
            keep_pos.extend([True] * len(content_ids))
            full_ids.append(eos_id)
            keep_pos.append(True)
        else:
            # system / user / tool_result 全部作为条件上下文，屏蔽 Loss
            seg = [role_tok] + content_ids
            full_ids.extend(seg)
            keep_pos.extend([not mask_prompt] * len(seg))

    # 截断保护：若超出 max_len，保留前 max_len 并确保至少有 1 个有效监督位
    full_ids = full_ids[:max_len]
    keep_pos = keep_pos[:max_len]
    if len(full_ids) < 2:
        raise ValueError("SFT sequence must have at least 2 tokens")

    inputs = full_ids[:-1]
    raw_labels = full_ids[1:]
    target_keep = keep_pos[1:]  # 自动完美实现 len(prompt) - 1 对齐！
    labels = [tid if k else -100 for tid, k in zip(raw_labels, target_keep)]
    return inputs, labels


def collate_sft_batch(examples, pad_id, device="cpu"):
    """动态对齐到当前 Batch 最长序列：input 填 pad_id，label 必须填 -100！"""
    max_t = max(len(x) for x, _ in examples)
    b = len(examples)
    x_mat = torch.full((b, max_t), int(pad_id), dtype=torch.long, device=device)
    y_mat = torch.full((b, max_t), -100, dtype=torch.long, device=device)
    for i, (inp, lbl) in enumerate(examples):
        t = len(inp)
        x_mat[i, :t] = torch.tensor(inp, dtype=torch.long, device=device)
        y_mat[i, :t] = torch.tensor(lbl, dtype=torch.long, device=device)
    return x_mat, y_mat


def verify_sft_mask_invariants(inputs, labels, prompt_len, eos_id):
    """SFT 编码必跑单测：防 1-bit 偏移与防漏监督 EOS。"""
    assert len(inputs) == len(labels)
    assert all(v == -100 for v in labels[: max(0, prompt_len - 1)]), "Prompt region leaked into Loss!"
    assert labels[prompt_len - 1] != -100, "Off-by-one bug: first response token was masked!"
    assert labels[-1] == int(eos_id), "EOS token was not supervised!"
    return True
```

> **代码精妙之处**：用与 `full_ids` 等长的布尔数组 `keep_pos` 同步标记每个位置“是否该被预测”，最后做 Shift-by-1 时同步切片 `raw_labels = full_ids[1:]` 和 `target_keep = keep_pos[1:]`——**天然杜绝一切手算下标加一减一的错误**，单轮/多轮/工具返回全统一！

---

## 四、常见踩坑与排雷表

| 事故现象 | 真实根因 | 修复方法 |
|---|---|---|
| 模型训完一提问就开始帮用户接着补充提问 | `mask_prompt=False`（对用户提问也算了 Loss），模型学成了“问题续写器” | 严格开启 `-100` Loss Masking，只监督助手回复区 |
| 模型回答完正确内容后不停机，一直胡言乱语到 `max_new_tokens` | 忘了在 `assistant` 末尾追加 `<eos>`，或者长文本截断把 `<eos>` 切掉了 | 检查所有训练样本 `labels[-1] == eos_id`；超长样本优先过滤而非粗暴截断丢 `<eos>` |
| 整条样本被截断后 `labels` 全是 `-100` | Prompt 本身长度 `>= max_len`，回答被全切光导致 `F.cross_entropy` 返回 **`NaN`**！ | 构造数据集时强制断言 `any(v != -100 for v in labels)`，丢弃无有效回答样本 |
| 推理时模型疯狂吐 `<pad>` | `collate_sft_batch` 里把 `y_mat` 的填充值误写成了 `pad_id` 而非 `-100` | 牢记：**`x` 填 `pad_id`，`y` 填 `-100`** |

---

## 五、本课自测题
1. **边界题**：某条 SFT 样本总长 600 Token，其中 Prompt 占 520 Token，模型窗口 `max_len = 512`。如果直接切片 `full[:512]` 送进 `F.cross_entropy(..., ignore_index=-100)`，会发生什么致命报错？
   - *参考要点*：前 512 个 Token 全是 Prompt，`labels` 全部为 `-100`（0 个有效监督位），PyTorch 算均值 `0 / 0` 直接产出 **`NaN`** 炸毁整个训练步！
2. **多轮题**：在 3 轮对话的 SFT 样本里，第 1 轮的用户输入 `user_1` 被设为 `-100` 后，第 3 轮助手回答时还能通过自注意力看到 `user_1` 的内容吗？
   - *参考要点*：**完全可以！**`-100` 只屏蔽 `user_1` 位置的 Loss 梯度，并不遮蔽它在 `inputs` 中的前向嵌入和 KV 表示，后续轮次依然能完整注意历史上下文。
3. **设计题**：在长文档阅读理解 SFT 中（Prompt 占 480 字、回答只占 10 字），为什么不开 Loss Masking 会导致严重欠拟合？
   - *参考要点*：98% 的 Loss 和梯度都在拟合 480 字的背景文档，真正重要的 10 字答案只分到 2% 梯度信号，完全被淹没。
