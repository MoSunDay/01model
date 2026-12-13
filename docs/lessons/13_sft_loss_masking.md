# 第 13 课 · 指令微调对话模板与 `-100` Loss Masking 精讲

> **所属阶段**：L3 · 监督微调（SFT）与高效微调（LoRA）
> **课堂学习笔记（Q&A）**：[13_qa.md](../qa/13_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 用具体字数算账与逐格对齐表，彻底吃透 `-100` Loss Masking 与 `1-bit` 偏移陷阱；② 写出支持单轮与多轮对话的纯函数 SFT 编码与 Batch 打包器；③ 看懂 V100 实测数据：开启 `-100` 后回答区 Loss 直接暴降 **27 倍**！

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **SFT（监督微调）** | Supervised Fine-Tuning：给只会无脑续写的预训练底座上“对话礼仪岗前培训”，教它听懂人话并按规矩答 |
| **Chat Template（对话模板）** | 用 `<user>...<assistant>...<eos>` 专用原子暗号划清“哪段是用户问的、哪段轮到我答、在哪闭嘴停下” |
| **Loss Masking（`-100` 掩码）** | 把用户提问区与右侧 `<pad>` 区的目标标签全填成 `-100`（PyTorch 自动跳过不算分），让 100% 梯度只聚焦回答区 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C13["第13课: 对话模板与 Loss Masking"]

    C13 --> TPL["原子角色对话模板"]
    TPL --> TP1["专用不可拆原子符: USER / ASSISTANT / EOS"]
    TPL --> TP2["推理边界清晰: 喂到 ASSISTANT 末尾立刻开始作答"]
    TPL --> TP3["防提示注入: 专用 ID 是用户键盘敲不出来的暗号"]

    C13 --> MSK["Loss Masking 精确边界 (-100)"]
    MSK --> MK1["PyTorch F.cross_entropy 默认 ignore_index = -100"]
    MSK --> MK2["1-bit 偏移铁律: 移位后前导屏蔽长度 = len(prompt) - 1"]
    MSK --> MK3["EOS 必须保留监督: 否则模型变成停不下来的话痨"]
    MSK --> MK4["Padding 区: input 填 pad_id, label 必须填 -100!"]

    C13 --> EXP["V100 对照实验实锤"]
    EXP --> E1["不开Mask: 480字长提问抢走98%梯度, Val Loss=0.01052"]
    EXP --> E2["开启-100 Mask: 100%火力聚焦答案, Val Loss=0.00038 (降27倍!)"]
```

---

## 二、拿具体字数与逐格表格，彻底看穿 `-100` Loss Masking

### 1. 为什么必须把“用户提问区”设成 `-100`？算一笔梯度账！
假设一条阅读理解训练样本：**用户贴了 `480` 字背景与干扰提问，只需要答 `10` 个字的结论**！
* ❌ **不开 Mask（整句 490 字全算 Loss）**：模型 **`480 ÷ 490 = 98%`** 的梯度全浪费在拼命背诵用户的 480 字提问，真正该答的 10 个字只分到 **`2%`** 梯度！训完甚至学会了“帮用户接着补充提问”！
* ✅ **开启 `-100` Mask**：PyTorch 遇到标签 `-100` 自动跳过不算分，**`100%` 梯度火力全部打在 10 字回答 + `<eos>` 停机符上**！
* 💡 **新手最常见疑问**：“把提问区标成 `-100`，模型回答时岂不是看不见用户问了啥？”
  **完全不会！** `-100` 只屏蔽提问区的 **Loss 扣分（不考你背题目）**，提问文本依然完完整整留在 `inputs` 里，回答区的自注意力照样把整段提问看得清清楚楚！

### 2. 逐 Token 对齐手算表（一图永别 `1-bit` 偏移 Bug！）
拿极简序列 **`[<user>, "1", "+", "1", <asst>, "2", <eos>]`**（`prompt` 占前 **5** 格，回答+停机占后 **2** 格），做完 `Shift-by-1` 错位对齐后长这样：

| 步位置 `i` | `inputs[i]`（喂给模型） | `raw_labels[i]`（要猜的下一字） | `masked_labels[i]` | 为什么？ |
|---:|---|---|---|---|
| 0 | `<user>` | `"1"` | **`-100`** | 用户输入，不考背提问 |
| 1 | `"1"` | `"+"` | **`-100`** | 用户输入 |
| 2 | `"+"` | `"1"` | **`-100`** | 用户输入 |
| 3 | `"1"` | `<asst>` | **`-100`** | 系统自动拼接的暗号 |
| **4** | **`<asst>`** | **`"2"`** | **`"2"`（必须保留！）** | **看见 `<asst>` 必须学会吐回答第 1 个字！** |
| **5** | **`"2"`** | **`<eos>`** | **`<eos>`（必须保留！）** | **答完必须学会吐 `<eos>` 准时闭嘴！** |

> 👀 **黄金规律**：`prompt` 长度为 `5`，移位后被填成 `-100` 的前导数量是 **`5 - 1 = 4`**（索引 `0..3`）！如果手滑写成 `[-100] * 5`，回答的第 1 个字 `"2"` 就被你亲手抹掉了！

### 3. V100 真实 A/B 对比实测（报告 `out/l3_13_sft_masking_report.json`）
在 160 条带随机干扰背景词的长提问 + 短答案 `<answer>水</answer>` 数据集上，相同模型跑 160 步：
* **不开 Mask（`mask_prompt = False`）**：验证集回答区 Loss = **`0.01052`**；
* **开启 `-100` Mask（`mask_prompt = True`）**：验证集回答区 Loss 暴降 **27 倍** 至 **`0.00038`**，32 道全新验证题自回归精确命中 **`100%`**！

---

## 三、完整纯函数单轮 / 多轮 SFT 编码与打包（`zero2hero/l3_sft_masking.py` 核心骨架，0 `class`）

```python
import torch


def encode_multiturn_sft(messages, encode_fn, special_ids, max_len=512, mask_prompt=True):
    """用等长 keep_pos 同步移位，天然杜绝一切手算下标 +-1 偏移 Bug！"""
    full_ids, keep_pos = [], []
    eos_id = int(special_ids["<eos>"])

    for msg in messages:
        role = msg["role"]
        role_tok = int(special_ids["<%s>" % role])
        content_ids = list(encode_fn(msg["content"]))
        if role == "assistant":
            full_ids.append(role_tok)
            keep_pos.append(not mask_prompt)  # <assistant> 头不算 Loss
            full_ids.extend(content_ids)
            keep_pos.extend([True] * len(content_ids))
            full_ids.append(eos_id)
            keep_pos.append(True)             # <eos> 必须算 Loss
        else:
            seg = [role_tok] + content_ids
            full_ids.extend(seg)
            keep_pos.extend([not mask_prompt] * len(seg))

    full_ids, keep_pos = full_ids[:max_len], keep_pos[:max_len]
    if len(full_ids) < 2:
        raise ValueError("SFT sequence must have at least 2 tokens")

    inputs = full_ids[:-1]
    raw_labels = full_ids[1:]
    target_keep = keep_pos[1:]  # 自动实现 len(prompt) - 1 对齐！
    labels = [tid if k else -100 for tid, k in zip(raw_labels, target_keep)]
    return inputs, labels


def collate_sft_batch(examples, pad_id, device="cpu"):
    """动态对齐到当前批最长序列：inputs 填 pad_id，labels 必须填 -100！"""
    max_t = max(len(x) for x, _ in examples)
    b = len(examples)
    x_mat = torch.full((b, max_t), int(pad_id), dtype=torch.long, device=device)
    y_mat = torch.full((b, max_t), -100, dtype=torch.long, device=device)
    for i, (inp, lbl) in enumerate(examples):
        t = len(inp)
        x_mat[i, :t] = torch.tensor(inp, dtype=torch.long, device=device)
        y_mat[i, :t] = torch.tensor(lbl, dtype=torch.long, device=device)
    return x_mat, y_mat
```

---

## 四、常见踩坑与排雷表

| 事故现象 | 真实根因 | 修复方法 |
|---|---|---|
| 模型一提问就开始帮用户接着补充提问 | `mask_prompt=False`，学成了“问题续写器” | 严格开启 `-100` Loss Masking |
| 答完正确答案不停机，一直啰嗦到上限 | 忘了在末尾加 `<eos>`，或长句截断把 `<eos>` 切掉了 | 断言 `labels[-1] == eos_id`；超长样本直接过滤而非砍掉尾巴 |
| 某步 Loss 突然直接变 **`NaN`**！ | 超长 Prompt 占满 `max_len`，回答被切光导致整条 `labels` 全是 `-100`（`0/0 = NaN`） | 构造样本时断言 `any(v != -100 for v in labels)` |
| 推理时模型疯狂吐 `<pad>` | `collate_sft_batch` 里把 `y_mat` 填充值错写成 `pad_id` | 牢记：**`x` 填 `pad_id`，`y` 填 `-100`** |

---

## 五、本课自测题
1. **排错题**：某条 SFT 样本总长 600，其中 Prompt 占 520，窗口 `max_len = 512`。直接切片 `full[:512]` 送进交叉熵会发生什么？
   - *参考要点*：回答被全部切光，整条 `labels` 全是 `-100`（0 个有效监督位），算均值 `0/0` 直接吐 **`NaN`** 炸毁训练步！
2. **多轮题**：3 轮对话 SFT 中，第 1 轮的 `user_1` 设为 `-100` 后，第 3 轮助手回答时还能看到 `user_1` 吗？
   - *参考要点*：**完全可以！** `-100` 只跳过 Loss 梯度，前向 `inputs` 与自注意力仍完整读取历史全部轮次。
3. **算账题**：若阅读理解 Prompt 占 480 字、回答占 10 字，不开 Loss Masking 时回答区仅分到多大比例的梯度？
   - *参考要点*：仅 **`10 ÷ 490 ≈ 2%`**，98% 算力全浪费在背诵背景文本。
