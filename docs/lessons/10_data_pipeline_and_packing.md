# 第 10 课 · 数据工程核心课：清洗、去重、Packing 打包与算力赛马

> **所属阶段**：L2 · 评测先行与数据工程
> **课堂学习笔记（Q&A）**：[10_qa.md](../qa/10_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 用具体算术和画格子彻底懂 **Jaccard 近似去重** 与 **块对角防串味 Packing**；② 写出有效利用率 `>= 98%` 的纯函数清洗/去重/打包管线；③ 通过 V100「洗数据 vs 猛调超参」赛马真数据，铁证“数据质量是第一杠杆”。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Dedup（去重）** | 删除语料里重复粘贴的垃圾模板（精确 SHA-256 删一字不差的，近似 Jaccard 删只改几个字的） |
| **Shingle / Jaccard 相似度** | 把文档切成连续小瓦片集合，算「相同瓦片数 ÷ 合并总瓦片数」，超过阈值直接判为近重复 |
| **Padding（空白填充）** | 传统笨办法：短句子后面塞满无意义 `<pad>` 凑齐长度，往往白烧 50%~85% 显卡电费 |
| **Sequence Packing（拼车打包）** | 把多篇短文用 `<eos>` 隔开首尾拼成满格长条块，把 GPU 有效算力利用率直接拉满 `98%~100%` |
| **`np.memmap`（内存映射）** | 把 100GB 大语料 `.bin` 文件按页映射进内存地址，随用随翻、瞬间打开只占几 MB 内存 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C10["第10课: 数据工程与 Packing 打包"]

    C10 --> CLN["4步语料清洗过滤"]
    CLN --> CL1["规范化: Unicode NFKC + 清除 HTML/控制字符"]
    CLN --> CL2["长度与有效字符比过滤: 踢掉碎片与无意义符号堆"]
    CLN --> CL3["复读机过滤: 3-gram 重复率 > 40% 直接丢弃"]
    CLN --> CL4["精确SHA-256去重 + 5-gram Jaccard近似去重"]

    C10 --> MIX["多源食谱配比采样"]
    MIX --> MX1["严禁按文件体积直接倒一锅 (100MB闲聊淹死2MB数学)"]
    MIX --> MX2["按显式比例抽样: 百科/代码/推理/对话"]
    MIX --> MX3["先文档级去重再切 Train/Val, 绝不先拼流再切"]

    C10 --> PCK["Sequence Packing 高效拼车"]
    PCK --> PK1["Naive Padding 痛点: V100实测仅 15.9% 有效利用率!"]
    PCK --> PK2["连续拼接 doc1+EOS+doc2+EOS -> 利用率拉满 100%!"]
    PCK --> PK3["进阶防串味: 块对角掩码 (doc_i != doc_j 贴黑胶带)"]

    C10 --> RACE["V100 等算力赛马实锤"]
    RACE --> R1["脏数据 + 默认LR -> Val PPL = 5.19"]
    RACE --> R2["脏数据 + 狂调LR -> Val PPL = 5.21 (越调越废!)"]
    RACE --> R3["洗净去重 + 默认LR -> Val PPL = 3.56 (全面碾压!)"]
```

---

## 二、拿具体算术和画格子，彻底看穿 3 个核心技术！

### 1. `Shingle + Jaccard` 怎么抓“只改了 2 个字”的抄袭/近重复文档？
网页爬虫里经常出现“正文一模一样，只改了末尾发布日期”的两篇文章，**SHA-256 加密指纹完全抓不到它们！**
拿两句短话手算一遍 `3-gram` 瓦片（Shingle）：
* 句子 A：`今天北京天气真好啊` $\rightarrow$ 切成 7 块瓦片：`{今天北, 天北京, 北京天, 京天气, 天气真, 气真好, 真好啊}`；
* 句子 B：`今天北京天气真好呀`（只改最后 1 字！）$\rightarrow$ 7 块瓦片：`{今天北, 天北京, 北京天, 京天气, 天气真, 气真好, 真好呀}`；
* 算 **Jaccard 相似度 = 相同瓦片数 ÷ 合并去重总瓦片数**：相同 `6` 块，并集 `8` 块 $\rightarrow$ `6 ÷ 8 = ` **`75%`**！（长文章只改日期往往飙到 `95%+`，只要超过阈值 `78%` 一刀斩掉！）

### 2. 「块对角防串味掩码」画成 `5 × 5` 格子长啥样？
把短文 A（`猫 <eos>`，`doc_id = 0`）和短文 B（`1 + 1`，`doc_id = 1`）拼车塞进同一条长度为 `5` 的条块。如果只贴普通因果掩码，文 B 的 `1` 会回头偷看到文 A 的 `猫` 导致串味！加上 **`doc_id[i] == doc_id[j]`** 后，长这样：

| 当前站着（Q） \ 去看谁（K） | 猫 *(文A)* | `<eos>` *(文A)* | `1` *(文B)* | `+` *(文B)* | `1` *(文B)* |
|---|:---:|:---:|:---:|:---:|:---:|
| **猫** *(文A)* | ✅ | ⬛ `-∞` | ⬛ `-∞` | ⬛ `-∞` | ⬛ `-∞` |
| **`<eos>`** *(文A)* | ✅ | ✅ | ⬛ `-∞` | ⬛ `-∞` | ⬛ `-∞` |
| **`1`** *(文B)* | ⬛ **防串味!** | ⬛ **防串味!** | ✅ | ⬛ `-∞` | ⬛ `-∞` |
| **`+`** *(文B)* | ⬛ **防串味!** | ⬛ **防串味!** | ✅ | ✅ | ⬛ `-∞` |
| **`1`** *(文B)* | ⬛ **防串味!** | ⬛ **防串味!** | ✅ | ✅ | ✅ |

👀 看见那两块沿着对角线独立排开的白色三角形小岛了吗？这就是 **块对角因果掩码（Block-Diagonal Causal Mask）**——既享受 100% 满载拼车，又 0 串味！

### 3. V100 真实「洗数据 vs 调超参」算力赛马成绩单（实测报告 `out/l2_10_data_packing_report.json`）
960 条模拟爬虫语料（360 条干净算术/规则 + 600 条 HTML 乱码与模板重复），清洗去重精准提纯出 `344` 条干货：
* **利用率暴涨 6.3 倍**：传统 `Naive Padding` 有效利用率仅 **`15.91%`**（84% 电费在算 `<pad>` 空气！），`EOS Packing` 直接拉满 **`100.0%`**！
* **90 步等算力赛马结果（验证集 PPL 越低越强）**：

| 参赛组 | 训练数据 | 学习率 | 验证集 Loss | 验证集 PPL | 胜负结论 |
|---|---|---|---:|---:|---|
| A 组 | 脏爬虫原数据 | 默认 `4e-3` | `1.6467` | `5.19` | 垫底 |
| B 组 | 脏爬虫原数据 | 辛辛苦苦调优 `7e-3` | `1.6506` | **`5.21`** | 白忙活！ |
| **C 组（冠军！）** | **清洗 + 去重净数据** | **默认 `4e-3`（啥也不调！）** | **`1.2708`** | **`3.56` 🏆** | **全面碾压！** |

---

## 三、完整纯函数实现：清洗、去重、Packing 与块对角掩码（`zero2hero/l2_data_packing.py` 核心骨架，0 `class`）

```python
import hashlib
import unicodedata
import numpy as np
import torch


def clean_document(text, min_chars=32, max_rep_ratio=0.40):
    """4 项基础文本清洗与复读机过滤；不合格返回 None。"""
    if not text:
        return None
    norm = unicodedata.normalize("NFKC", text)
    norm = "".join(ch for ch in norm if ch in ("\n", "\t") or unicodedata.category(ch)[0] != "C").strip()
    if len(norm) < int(min_chars):
        return None
    if sum(1 for c in norm if not c.isspace()) / max(len(norm), 1) < 0.50:
        return None
    units = norm.split() if (" " in norm and len(norm.split()) >= 12) else list(norm)
    if len(units) >= 12:
        grams = [tuple(units[i : i + 3]) for i in range(len(units) - 2)]
        if 1.0 - (float(len(set(grams))) / float(len(grams))) > float(max_rep_ratio):
            return None
    return norm


def deduplicate_documents(docs, jaccard_thresh=0.80, shingle_k=5):
    """两级去重：先 SHA-256 精确去重，再 5-gram Jaccard 近似去重。"""
    seen_sha, kept_docs, kept_shingles = set(), [], []
    for d in docs:
        h = hashlib.sha256(d.encode("utf-8")).hexdigest()
        if h in seen_sha:
            continue
        toks = d.split() if (" " in d and len(d.split()) >= shingle_k) else list(d)
        sh = {tuple(toks[i : i + shingle_k]) for i in range(max(0, len(toks) - shingle_k + 1))}
        if sh and any((len(sh & p) / max(len(sh | p), 1)) >= float(jaccard_thresh) for p in kept_shingles):
            continue
        seen_sha.add(h)
        kept_docs.append(d)
        kept_shingles.append(sh)
    return kept_docs


def pack_documents_to_stream(docs, encode_fn, eos_id, out_bin_path=None):
    """Sequence Packing：拼接全部编码文档 + EOS，同时记录 doc_id 边界。"""
    token_stream, doc_id_stream = [], []
    for idx, d in enumerate(docs):
        ids = list(encode_fn(d)) + [int(eos_id)]
        token_stream.extend(ids)
        doc_id_stream.extend([idx] * len(ids))
    arr_tok = np.asarray(token_stream, dtype=np.int32)
    arr_doc = np.asarray(doc_id_stream, dtype=np.int32)
    if out_bin_path is not None:
        arr_tok.tofile(out_bin_path)
    return arr_tok, arr_doc


def build_packed_causal_mask(doc_ids):
    """块对角因果掩码：既禁看未来 (j > i)，又禁跨文档串味 (doc_i != doc_j)。"""
    b, t = doc_ids.shape
    causal_block = torch.triu(torch.ones((t, t), device=doc_ids.device, dtype=torch.bool), diagonal=1)
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
    return (causal_block.unsqueeze(0) | (~same_doc)).unsqueeze(1)
```

---

## 四、常见踩坑与排雷表

| 常见坑 | 后果 | 正确做法 |
|---|---|---|
| 先把所有文本拼成一整条，再切前 90% 训、后 10% 验 | 同篇文档拦腰切断、近重复文混进验证集造成泄题 | **必须先文档级去重、再切 Train/Val，最后各自独立 Packing** |
| Packing 时忘记在文档末尾加 `<eos>` | 模型学不会什么时候结束话题，把两篇风马牛不相及的文章缝在一起 | 每条文档编码后强制追加 `[eos_id]`，并优选块对角掩码 |
| 用 `uint16` 存词表但词表超过 `65,535` | Token ID 静音回绕溢出（`65536 → 0`），直接毁掉整个训练集！ | 词表 `<= 65535` 才可用 `uint16`；否则一律用 `int32` |

---

## 五、本课自测题
1. **看表题**：在上面 `5 × 5` 块对角掩码表里，文 B 的第 1 个字（索引 `2`）回头看文 A 的 `<eos>`（索引 `1`）时，注意力权重是多少？
   - *参考要点*：严格 **`0.0`**（因为 `doc_id` 不同被贴了 `-inf` 黑胶带）。
2. **配比题**：你有 100MB 网上口水闲聊和 2MB 精挑细选的数学题，直接把两个文件合一起训练会发生什么？
   - *参考要点*：数学题只占 `2%` 梯度会被彻底淹没；应显式配比采样（如提高数学采样权重至 `25%~30%`）。
3. **赛马题**：为什么同样 90 步训练预算，洗净去重 + Packing 能把脏数据 + 调超参按在地上摩擦？
   - *参考要点*：Packing 把有效 Token 吞吐拉高数倍，清洗去重踢掉了复读机与重复垃圾梯度——同等时间吃进了**数倍更高营养密度的真实信号**。
