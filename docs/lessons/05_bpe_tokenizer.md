# 第 05 课 · 手写字符级与 Byte-Level BPE 分词器：文字如何变成 Token ID

> **所属阶段**：L1 · 文本怎么进模型与手搓极简 GPT
> **课堂学习笔记（Q&A）**：[05_qa.md](../qa/05_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 用具体字节数字看懂大模型为什么选 **Byte-Level BPE**；② 亲手走一遍 `"aaabdaaabac"` 的 BPE 合并与词表大小 `V` 的算账权衡；③ 写出零 `class`、100% 无损往返、支持原子特殊控制符的纯函数 BPE 分词器。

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
    CMP --> CM2["纯字节256: 词表极小但序列太长 (注意力慢9倍)"]
    CMP --> CM3["Byte-Level BPE: 256字节打底零OOV + 高频合并压长度"]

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

## 二、拿真数字看透 Byte-Level BPE 怎么工作

### 1. 先看文字变字节：`"Hi你"` 怎么做到永远 0 个 `<unk>`？
神经网络只认数字，不认文字。先把任何字符串转成 **UTF-8 字节流**（每个数必落在 `0..255`）：
* `"H"` $\rightarrow$ `[72]`，`"i"` $\rightarrow$ `[105]`，`"你"` $\rightarrow$ **`[228, 189, 160]`**（1 个汉字占 3 字节！）；
* 合起来 `"Hi你"` = `[72, 105, 228, 189, 160]`！
* 因为基础词表固定包圆了 `0..255` 这 256 个字节，无论遇到多生僻的火星文或表情 🚀，最差也只是退化成几个 `0..255` 的单字节 ID，**永远不会出现查不到词典的 `<unk>`！**

### 2. 2 分钟手算 BPE 合并过程：拿 `"aaabdaaabac"` 一步步压缩
假设初始编号就是字母本身（长度 **11**）：
1. **第 1 轮**：数所有相邻对：`aa` 出现 **4 次**（冠军！）、`ab` 2 次、其余各 1 次 $\rightarrow$ 发明新积木 **`Z = (a, a)`**（`rank = 0`），全文替换成 **`ZabdZabac`**（长度 `11 → 9`）；
2. **第 2 轮**：最高频相邻对是 `ab`（2 次）$\rightarrow$ 发明新积木 **`Y = (a, b)`**（`rank = 1`），替换成 **`ZYdZYac`**（长度 `9 → 7`）；
3. **第 3 轮**：最高频相邻对是 `ZY`（2 次）$\rightarrow$ 发明新积木 **`X = (Z, Y)`**（`rank = 2`），替换成 **`XdXac`**（长度 `7 → 5`）！

> 💡 **编码时的关键铁律**：以后给新句子编码时，**必须严格按训练录下来的 `rank` 顺序（先 `rank=0`，再 `rank=1`…）合并，绝不能按当前短句自己的频次合并！** 比如训练学到 `rank=0: ab, rank=1: bc`，遇到新句 `"abcbc"` 时虽是 `bc` 出现 2 次，但仍必须按训练顺序先合 `ab`，才能跟模型学过的 ID 习惯一致！
> 这也是为什么大模型有时数不清 `"strawberry"` 里有几个 `'r'`——它眼里看到的根本不是 10 个字母，而是 `[str, aw, berry]` 这 **3 个整数编号**！

---

## 三、算一笔明白账：词表大小 `V` 的黄金权衡

词表大小 `V`（一共造多少种乐高块），本质是在 **「句子别太长（省注意力算力）」** 与 **「门口查字典的表别太肥（别吃光参数）」** 之间找平衡！拿具体数字一算立判高下：

1. **如果 `V` 太小（如 `V = 256` 纯字节不合并）**：
   * 1 个汉字占 **3 个 Token**，100 字文章被拉长成 **`300` 个 Token**；
   * 注意力打分表是 `[T × T]`，长度变 3 倍，算力和显存直接暴涨 **`3² = 9 倍`**（$300^2 = 90,000$ vs $100^2 = 10,000$），且同样窗口能读的字数缩水成 1/3！
2. **如果 `V` 太大（如给 `5M` 小模型硬塞 `V = 200,000` 大词表）**：
   * 门口查表矩阵 `tok_emb`（以及出口 `lm_head`）形状都是 **`[V × D]`**！设宽度 `D = 256`：
   * 光这一张查字典表就要吃掉 `200,000 × 256 = ` **`5,120 万` 参数**！原本 500 万参数的大脑瞬间被 5,120 万的字典表淹没（**91% 体重全长在查字典上**），十几万冷门词几乎训不熟，且每吐 1 个字都要算 20 万路点积慢成龟速！

| 词表大小 `V` | 句子长度 `T` | 查表 `[V × D]` 占比 | 适用模型 |
|---|---|---|---|
| **太小（`256`）** | 极长（注意力慢 `9×`） | 极小 | 仅纯字节教学测试 |
| **小模型甜点（`512 ~ 2K`）** | 压短 `2.5× ~ 3.5×` | 约 `5% ~ 15%`（健康） | **本课程 `1M ~ 15M` 教学小模型** |
| **大模型甜点（`32K ~ 152K`）** | 压短 `4×+` | 仅占 7B~70B 的 `3% ~ 8%` | GPT-4 / Llama-3 / Qwen4（`ORLM`） |
| **小模型硬配 `200K`** | 略短一点 | **`91%` 头重脚轻** | 反面教材（严重浪费） |

---

## 四、完整纯函数 Byte-Level BPE 实现（`zero2hero/l1_tokenizer.py`，0 `class`）

```python
import re
from collections import Counter


def _merge_ids_once(ids, pair, new_id):
    """在整数序列中将所有不重叠的相邻 pair=(a,b) 替换为 new_id。"""
    out, i, n = [], 0, len(ids)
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

    seqs = [list(t.encode("utf-8")) for t in texts if t]  # 禁止跨文档边界合并
    merges = []
    id_to_bytes = {i: bytes([i]) for i in range(256)}

    for step in range(num_merges):
        counts = Counter()
        for s in seqs:
            for j in range(len(s) - 1):
                counts[(s[j], s[j + 1])] += 1
        if not counts:
            break
        # 频次降序 + pair 字典序升序，保证 100% 跨平台确定性
        best_pair, best_freq = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if best_freq < 2:
            break
        new_id = 256 + step
        seqs = [_merge_ids_once(s, best_pair, new_id) for s in seqs]
        merges.append((best_pair[0], best_pair[1], new_id))
        id_to_bytes[new_id] = id_to_bytes[best_pair[0]] + id_to_bytes[best_pair[1]]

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
    """对普通文本严格按训练 rank 从小到大贪心合并。"""
    ids = list(text.encode("utf-8"))
    while len(ids) >= 2:
        best_rank, best_pair, best_nid = None, None, None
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
    """原子保护特殊控制符（如 <eos>/<tool>），其余分片走 BPE 编码。"""
    if not text:
        return []
    sp_map = tok["special_to_id"]
    if not sp_map:
        return _encode_plain_chunk(text, tok["merge_ranks"])
    pat = "(" + "|".join(re.escape(k) for k in sorted(sp_map, key=len, reverse=True)) + ")"
    out = []
    for part in re.split(pat, text):
        if not part:
            continue
        out.append(sp_map[part]) if part in sp_map else out.extend(_encode_plain_chunk(part, tok["merge_ranks"]))
    return out


def decode_bpe(ids, tok, skip_special=False):
    """先拼字节再统一 UTF-8 解码，彻底避免单中文 Token 拆裂报错。"""
    buf = bytearray()
    sp_ids, id2b = tok["id_to_special"], tok["id_to_bytes"]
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
| 编码时遍历全部 `merges` 规则逐条扫描 | 词表 32K 时编码 10 个字也要循环 32,000 次，奇慢 | 只在当前相邻对里找 `merge_ranks` 最小的那一对合并 |
| 不保护 `<eos>` 直接进字节流编码 | `<eos>` 被拆成 `<, e, o, s, >` 5 个字节，模型学不会停机 | 先按长度降序正则切出特殊符，单独映射至专用原子 ID |
| 流式输出每吐 1 个 Token 就立刻 `.decode("utf-8")` | 3 字节汉字拆成 2 个 Token 时屏幕上蹦出乱码菱形 `` | 流式控制台维护 `pending_bytes` 缓冲，攒齐完整 UTF-8 字符再打印 |
| 没加标点/数字预切分（Pre-tokenization） | `"hello,"` 与 `"hello"` 被合并成不同 Token 浪费词表 | 进阶工业版（GPT-4/Qwen）会在 BPE 前加正则隔离词、数字与标点 |

---

## 六、本课自测题
1. **算账题**：给一台宽度 `D = 256` 的 5M 小模型配词表 `V = 1,024`，单张 `tok_emb` 查表矩阵占多少参数？占总参比例约多少？
   - *参考要点*：`1,024 × 256 = 262,144`（约 0.26M，占总参仅 `~5%`，非常健康！）。
2. **代码题**：如果 `"<tool>"` 和 `"<tool_call>"` 同时是特殊控制符，拼正则时为什么要按 `len` 降序排列？
   - *参考要点*：Python 正则 `A|B` 是左优先匹配的；降序可确保更长的 `"<tool_call>"` 优先完整命中，不被短前缀抢切。
3. **验证题**：写一条最短的无损往返断言，覆盖中英文、代码缩进、特殊控制符与空字符串。
   - *参考要点*：`for s in ["", "Hello 世界!", "def f(x):\n    return x+1", "<bos>你好<eos>"]: assert decode_bpe(encode_bpe(s, tok), tok) == s`。
