# 第 05 课 · 手写字符级与 Byte-Level BPE 分词器：文字如何变成 Token ID

> **所属阶段**：L1 · 文本怎么进模型与手搓极简 GPT
> **课堂学习笔记（Q&A）**：[05_qa.md](../qa/05_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 彻底明白大模型为什么不直接按“词”切，而是用 **Byte-Level BPE**；② 亲手走一遍 `"aaabdaaabac"` 的 BPE 手算合并全过程；③ 写出零 `class`、100% 无损往返、支持原子特殊控制符与中文 UTF-8 字节流的纯函数 BPE 分词器。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Token / Token ID** | 大模型读写文字的最小乐高块（可能是整词、半个词、汉字或单字节），每块编一个整数编号叫 Token ID |
| **Tokenizer（分词器）** | 文字 ↔ 数字双语翻译官：编码（`encode`）把文字变整数串，解码（`decode`）把整数串拼回文字 |
| **Byte（字节）& UTF-8** | 计算机把全世界所有文字、代码、表情 🚀 都存成 `0..255` 之间的整数（英文 1 字节，汉字 UTF-8 占 3 字节） |
| **BPE（字节对合并编码）** | Byte Pair Encoding：反复找出语料里最常挨着出现的相邻字节对，打包合成新积木块来压缩长度 |
| **UNK / OOV** | Unknown / Out-Of-Vocabulary（词典查不到的未知词）；以 256 字节打底的 BPE 永远 0 个 UNK |
| **原子特殊控制符** | 如 `<eos>`（停机信号）、`<user>`、`<tool>`，必须提前正则切出独立编号，防止被拆碎成单字母 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C5["第05课: Byte-Level BPE 分词器"]

    C5 --> CMP["三种分词路线权衡"]
    CMP --> CM1["按空格切词: 词表爆炸 + 生僻字/中文全变UNK"]
    CMP --> CM2["字符级: 词表极小但序列太长 (注意力 O(T^2) 爆显存)"]
    CMP --> CM3["Byte-Level BPE: 256字节底表零OOV + 高频合并压长度"]

    C5 --> TRN["BPE 训练核心 (train_bpe)"]
    TRN --> T1["所有文本转 UTF-8 字节 0..255"]
    TRN --> T2["统计相邻对 (a,b) 频次, 平局按字典序打破"]
    TRN --> T3["高频对分配新 ID 256, 257... 并全局替换"]
    TRN --> T4["顺序保存 merges 表 + id_to_bytes 词典"]

    C5 --> ENC["编码与特殊符细节 (encode_bpe)"]
    ENC --> E1["致命误区: 绝不能按当前短句频次合并!"]
    ENC --> E2["正确做法: 严格按 merges 训练 rank 从小到大合并"]
    ENC --> E3["原子特殊符: BOS/EOS/PAD/TOOL 先按正则切分保护"]

    C5 --> DEC["解码与中文流式坑 (decode_bpe)"]
    DEC --> D1["逐ID拼接 bytes 再统一 UTF-8 解码"]
    DEC --> D2["中文占3字节: 流式生成时须缓存半截残余字节"]
    DEC --> D3["黄金校验: decode(encode(s)) == s 100%无损"]
```

---

## 二、2 分钟手算 BPE：亲眼看懂“压缩即分词”

拿字符串 `"aaabdaaabac"` 做手算演示（假设初始字节 ID 为 `a, b, c, d`）：
1. **第 1 轮**：统计相邻对：`aa` 出现 4 次、`ab` 2 次、`bd` 1 次、`da` 1 次、`ba` 1 次、`ac` 1 次 → 最高频是 `aa`！
   - 分配新 Token **`Z = (a, a)`**（`rank = 0`），替换后变 **`ZabdZabac`**（长度 `11 → 9`）；
2. **第 2 轮**：最高频相邻对是 `ab`（2 次）→ 分配新 Token **`Y = (a, b)`**（`rank = 1`），替换后变 **`ZYdZYac`**（长度 `9 → 7`）；
3. **第 3 轮**：最高频相邻对是 `ZY`（2 次）→ 分配新 Token **`X = (Z, Y)`**（`rank = 2`），替换后变 **`XdXac`**（长度 `7 → 5`）！

> **这就是为什么大模型有时算不清 `"strawberry"` 里有几个 `'r'`**——因为模型看到的根本不是 10 个字母，而是被 BPE 压成 `[str, aw, berry]` 这 3 个整数 ID！理解了这一课，就彻底明白了大模型数数、拼写与数字切分怪象的根源。

---

## 三、词表大小 `V` 的黄金权衡

- **`V` 太小（如 256 纯字节）**：Embedding 参数量小，但 1 个汉字要占 3 个 Token，同等上下文窗口能塞下的信息量缩水 3 倍，且注意力计算量 $O(T^2)$ 暴增 9 倍；
- **`V` 太大（如 20 万给 5M 小模型）**：光词表矩阵 `[200000, 256]` 就要占 **51M 参数**，90% 参数全堆在 Embedding 里且冷门 Token 几乎训不到！
- **本课程经验选型**：教学微型模型（`1M~15M`）选 **`V = 512 ~ 2048`**（离线秒级训完 BPE，压缩率 ~2.5×~3.5× 且 Embedding 占比合理）；真实 7B+ 大模型通常选 `32K ~ 152K`。

---

## 四、核心实现细节：完整纯函数 Byte-Level BPE（`zero2hero/l1_tokenizer.py`，0 `class`）

```python
import re
from collections import Counter


def _merge_ids_once(ids, pair, new_id):
    """在整数序列中将所有不重叠的相邻 pair=(a,b) 替换为 new_id。"""
    out = []
    i = 0
    n = len(ids)
    a, b = pair
    while i < n:
        if i + 1 < n and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train_bpe(texts, vocab_size=512, special_tokens=("<pad>", "<bos>", "<eos>")):
    """离线训练确定性 Byte-Level BPE 分词器，返回不可变字典制品。"""
    num_merges = int(vocab_size) - 256 - len(special_tokens)
    if num_merges < 0:
        raise ValueError("vocab_size must be >= 256 + len(special_tokens)")

    # 关键细节1：每条文档独立切字节流，禁止跨文档边界合并！
    seqs = [list(t.encode("utf-8")) for t in texts if t]
    merges = []
    id_to_bytes = {i: bytes([i]) for i in range(256)}

    for step in range(num_merges):
        counts = Counter()
        for s in seqs:
            for j in range(len(s) - 1):
                counts[(s[j], s[j + 1])] += 1
        if not counts:
            break
        # 关键细节2：频次降序 + pair 字典序升序，保证 100% 跨平台确定性
        best_pair, best_freq = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if best_freq < 2:
            break
        new_id = 256 + step
        seqs = [_merge_ids_once(s, best_pair, new_id) for s in seqs]
        merges.append((best_pair[0], best_pair[1], new_id))
        id_to_bytes[new_id] = id_to_bytes[best_pair[0]] + id_to_bytes[best_pair[1]]

    # 特殊控制符统一追加到词表末尾，绝不与普通字节或合并 ID 冲突
    special_to_id = {}
    next_id = 256 + len(merges)
    for st in special_tokens:
        special_to_id[st] = next_id
        id_to_bytes[next_id] = st.encode("utf-8")
        next_id += 1

    return {
        "vocab_size": next_id,
        "merges": merges,
        "merge_ranks": {(a, b): (rank, nid) for rank, (a, b, nid) in enumerate(merges)},
        "special_to_id": special_to_id,
        "id_to_special": {v: k for k, v in special_to_id.items()},
        "id_to_bytes": id_to_bytes,
    }


def _encode_plain_chunk(text, merge_ranks):
    """对不含特殊符的普通文本，严格按训练 rank 从小到大贪心合并。"""
    ids = list(text.encode("utf-8"))
    while len(ids) >= 2:
        best_rank = None
        best_pair = None
        best_nid = None
        for i in range(len(ids) - 1):
            pair = (ids[i], ids[i + 1])
            hit = merge_ranks.get(pair)
            if hit is not None and (best_rank is None or hit[0] < best_rank):
                best_rank, best_nid = hit
                best_pair = pair
        if best_pair is None:
            break
        ids = _merge_ids_once(ids, best_pair, best_nid)
    return ids


def encode_bpe(text, tok):
    """原子保护特殊控制符（如 <eos> / <tool>），其余分片走 BPE 编码。"""
    if not text:
        return []
    sp_map = tok["special_to_id"]
    if not sp_map:
        return _encode_plain_chunk(text, tok["merge_ranks"])
    # 按长度降序拼正则，防短特殊符抢先截断长特殊符
    pat = "(" + "|".join(re.escape(k) for k in sorted(sp_map, key=len, reverse=True)) + ")"
    out = []
    for part in re.split(pat, text):
        if not part:
            continue
        if part in sp_map:
            out.append(sp_map[part])
        else:
            out.extend(_encode_plain_chunk(part, tok["merge_ranks"]))
    return out


def decode_bpe(ids, tok, skip_special=False):
    """先拼字节再统一 UTF-8 解码，彻底避免单中文 Token 拆裂报错。"""
    buf = bytearray()
    sp_ids = tok["id_to_special"]
    id2b = tok["id_to_bytes"]
    for i in ids:
        if skip_special and i in sp_ids:
            continue
        buf.extend(id2b[int(i)])
    return buf.decode("utf-8", errors="replace")
```

---

## 五、常见踩坑与排雷表

| 常见坑 | 后果 | 正确工程写法 |
|---|---|---|
| 编码时直接遍历 `merges` 全部规则逐条扫描 | 词表 32K 时编码 10 个字也要循环 32000 次，奇慢 | 只在当前相邻对里找 `merge_ranks` 最小的那一对合并 |
| 不保护 `<eos>` 直接进字节流编码 | `<eos>` 被拆成 `<`, `e`, `o`, `s`, `>` 5 个字节，模型学不会停机 | 先按长度降序正则切出特殊符，单独映射至专用原子 ID |
| 流式输出时每吐 1 个 Token 就立刻 `.decode("utf-8")` | 中文汉字（3 字节）拆成 2 个 Token 时屏幕上蹦出乱码菱形 `` | 流式控制台维护 `pending_bytes` 缓冲，仅当尾部构成完整 UTF-8 字符时才 flush 打印 |
| 忘了预留数字/标点预切分（Pre-tokenization） | 标点粘在单词尾部（如 `"hello,"` 与 `"hello"` 变不同 Token） | 进阶工业版（GPT-4/Qwen）会在 BPE 前加正则预切分，隔离单词、数字与标点 |

---

## 六、本课自测题
1. **概念题**：为什么 Byte-Level BPE 的基础词表固定是 `0..255`，绝不会出现 `<unk>`（未知词）？
   - *参考要点*：任何计算机字符串都能编码为 UTF-8 字节序列，每个字节值必落在 `0..255` 内，极端未见字符最多退化为 1~4 个单字节 ID，永不丢信息。
2. **代码题**：如果 `"<tool>"` 和 `"<tool_call>"` 同时是特殊控制符，拼正则时为什么要按 `len` 降序排列？
   - *参考要点*：Python `re` 交替匹配 `A|B` 是左优先的；若短串在前，遇到 `"<tool_call>"` 不会出完整匹配或错误切分长前缀，降序可确保最长特殊符优先命中。
3. **验证题**：写一条最短的无损往返断言，覆盖中英文、代码缩进、特殊控制符与空字符串。
   - *参考要点*：`for s in ["", "Hello 世界!", "def f(x):\n    return x+1", "<bos>你好<eos>"]: assert decode_bpe(encode_bpe(s, tok), tok) == s`。
