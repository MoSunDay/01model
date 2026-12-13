# 第 10 课 · 数据工程核心课：清洗、去重、Packing 打包与算力赛马

> **所属阶段**：L2 · 评测先行与数据工程
> **课堂学习笔记（Q&A）**：[10_qa.md](../qa/10_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 亲手写出 4 步离线语料清洗与近似去重纯函数管线；② 实现有效 Token 利用率 `>= 98%` 的 **Sequence Packing + 内存映射 `.bin` + 跨文档掩码**；③ 通过「洗数据 vs 猛调超参」等算力赛马，建立“数据质量是第一杠杆”的铁血认知。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Dedup（去重）** | 删除语料里大量重复粘贴的模板垃圾（既包括完全一致的精确去重，也包括只改几个字的近重复去重） |
| **Shingle / Jaccard 相似度** | 把文档切成连续小切片集合，用「交集大小 ÷ 并集大小」量化两篇文章有多像，超过阈值即判为重复 |
| **Padding（空白填充）** | 传统做法把短句子后面补满无意义的 `<pad>` 凑齐长度，往往浪费 50%~80% GPU 算力 |
| **Sequence Packing（拼车打包）** | 把多篇短文用 `<eos>` 隔开首尾拼接成满格定长条块，把有效 Token 利用率拉到 `98%~100%` |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C10["第10课: 数据工程与 Packing 打包"]

    C10 --> CLN["4步语料清洗过滤"]
    CLN --> CL1["规范化: Unicode NFKC + 清除控制字符/乱码"]
    CLN --> CL2["长度与有效字符比过滤: 踢掉碎片与无意义符号堆"]
    CLN --> CL3["复读机过滤: 3-gram 重复率 > 40% 直接丢弃"]
    CLN --> CL4["精确SHA-256去重 + 5-gram Jaccard近似去重"]

    C10 --> MIX["多源领域配比采样"]
    MIX --> MX1["严禁直接按文件大小自然拼接 (大脏源淹没小精源)"]
    MIX --> MX2["按温度/显式概率权重抽样: 百科/对话/代码/推理"]
    MIX --> MX3["严格先切分 Train/Val 再做局部变换, 严防泄漏"]

    C10 --> PCK["Sequence Packing 高效打包"]
    PCK --> PK1["Naive Padding 痛点: 40%-60%算力白算 PAD"]
    PCK --> PK2["连续拼接 doc1+EOS+doc2+EOS -> uint16/int32 memmap"]
    PCK --> PK3["有效 Token 利用率从 ~55% 飙升至 >= 98%"]
    PCK --> PK4["进阶防串味: doc_id[i]==doc_id[j] 块对角注意力掩码"]

    C10 --> RACE["等算力赛马实验"]
    RACE --> R1["A组: 25%脏数据 + 网格搜索4组超参"]
    RACE --> R2["B组: 默认超参 + 清洗去重 + Packing"]
    RACE --> R3["同时间/同FLOPs验收: B组 PPL 与最差桶全面碾压"]
```

---

## 二、为什么「脏数据」比「坏超参」杀伤力大 10 倍？

1. **复读机样本把模型训傻**：语料里只要混入 5% 的爬虫重复段落（“点击查看更多 点击查看更多…”），小模型推理时就会高频陷入无限复读死循环；
2. **重复文档扭曲梯度**：同一段话在训练集里出现 50 次，模型花 50 倍梯度死记硬背这段话，不仅浪费算力，还会把泛化能力挤爆（实证表明仅去掉 10% 重复文档就能让同等步数验证集 PPL 显著下降）；
3. **Naive Padding 烧掉一半 GPU 电费**：如果 1 个 Batch 里最长句子 512 Token、其余 7 条只有 120 Token，补 `<pad>` 后有 **67% 的矩阵乘法全在算毫无意义的空填充**！

---

## 三、核心实现细节：清洗、去重、Packing 与块对角掩码（`zero2hero/l2_data_pipeline.py`）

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
    # 清除除换行/制表外的不可见控制字符
    norm = "".join(ch for ch in norm if ch in ("\n", "\t") or unicodedata.category(ch)[0] != "C").strip()
    if len(norm) < int(min_chars):
        return None
    # 有效非空白字符比例检查
    non_ws = sum(1 for c in norm if not c.isspace())
    if non_ws / max(len(norm), 1) < 0.50:
        return None
    # 复读机过滤：检查 3-gram 重复率（对无空格中文按 3-char 滑窗同样生效）
    units = norm.split() if (" " in norm and len(norm.split()) >= 12) else list(norm)
    if len(units) >= 12:
        grams = [tuple(units[i : i + 3]) for i in range(len(units) - 2)]
        rep_ratio = 1.0 - (float(len(set(grams))) / float(len(grams)))
        if rep_ratio > float(max_rep_ratio):
            return None
    return norm


def deduplicate_documents(docs, jaccard_thresh=0.80, shingle_k=5):
    """两级去重：先 SHA-256 精确去重，再 5-gram Jaccard 近似去重。"""
    seen_sha = set()
    kept_docs = []
    kept_shingles = []

    for d in docs:
        h = hashlib.sha256(d.encode("utf-8")).hexdigest()
        if h in seen_sha:
            continue
        toks = d.split() if (" " in d and len(d.split()) >= shingle_k) else list(d)
        sh = {tuple(toks[i : i + shingle_k]) for i in range(max(0, len(toks) - shingle_k + 1))}
        is_near_dup = False
        if sh:
            for prev_sh in kept_shingles:
                inter = len(sh & prev_sh)
                union = len(sh | prev_sh)
                if union > 0 and (float(inter) / float(union)) >= float(jaccard_thresh):
                    is_near_dup = True
                    break
        if not is_near_dup:
            seen_sha.add(h)
            kept_docs.append(d)
            kept_shingles.append(sh)
    return kept_docs


def pack_documents_to_stream(docs, encode_fn, eos_id, out_bin_path=None):
    """Sequence Packing：拼接全部编码文档 + EOS，同时记录 doc_id 边界。"""
    token_stream = []
    doc_id_stream = []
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
    # doc_ids: [B, T] -> 返回 bool 掩码 [B, 1, T, T]，True 表示需要遮蔽(-inf)
    b, t = doc_ids.shape
    causal_block = torch.triu(torch.ones((t, t), device=doc_ids.device, dtype=torch.bool), diagonal=1)
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)  # [B, T, T]
    return (causal_block.unsqueeze(0) | (~same_doc)).unsqueeze(1)
```

---

## 四、内存映射 `.bin` 与 Packing 有效利用率对比

假设语料有 1,000 条长度在 `60..480` 之间均匀分布的文档，窗口 `seq_len = 512`：
- **Naive Padding**：每条补齐到 512，总共算 `512,000` 个位置，其中有效 Token 仅 `270,000` 个 → **有效利用率仅 `52.7%`**（白烧近一半电费！）；
- **Sequence Packing**：首尾相接拼成 270,000 长流，每 512 个切 1 块，只丢弃最末尾不足 1 块的余数（`270,000 % 512 = 176` 个 Token）→ **有效利用率高达 `99.93%`**！
- **为什么落盘用 `np.memmap(..., dtype=np.int32, mode="r")`？**当语料涨到 100GB 时内存装不下，`memmap` 由操作系统按页按需加载，100GB 语料瞬间打开只占几 MB 内存！

---

## 五、常见踩坑与排雷表

| 常见坑 | 后果 | 正确做法 |
|---|---|---|
| 先把所有文本拼成一整条，再切前 90% 训、后 10% 验 | 同篇文档被拦腰切开、近似重复文跨进验证集，造成隐性泄漏 | **必须在文档级先去重、再切 Train/Val，最后各自独立 Packing** |
| Packing 时忘记在文档末尾加 `<eos>` | 模型学不会什么时候该结束话题，把两篇毫无关系的文章缝在一起 | 每条文档编码后强制追加 `[eos_id]`，并优选块对角 `build_packed_causal_mask` |
| 用 `uint16` 存词表但词表超过 `65,535` | Token ID 静音回绕溢出（`65536 → 0`），直接毁掉整个训练集！ | 词表 `<= 65535` 才可用 `uint16`；否则一律用 `int32` 并在写盘前断言 `max_id < max_dtype` |

---

## 六、本课自测题
1. **计算题**：如果某个 Batch 长度为 512，里面拼接了文档 A（长度 200）和文档 B（长度 312），在开启 `build_packed_causal_mask` 后，位置 `205`（属于文档 B）对位置 `199`（文档 A 的 `<eos>`）的注意力权重是多少？
   - *参考要点*：严格 **`0.0`**（因为 `doc_id[205] != doc_id[199]` 被遮蔽为 `-inf`）。
2. **数据思维题**：你有 100MB 网上爬取的口水闲聊文本和 2MB 精挑细选的数学推理题，直接把两个文件合在一起训练会发生什么？怎么改？
   - *参考要点*：数学题只占 2% 梯度会被彻底淹没；应通过多源配比采样（如闲聊 70% + 数学 30% 过采样多轮，并配合清洗去重）确保高价值能力获得足够梯度预算。
3. **赛马预测题**：在严格相同的 10 分钟单卡训练预算下，为什么 B 组（清洗去重 + Packing）能大幅领先 A 组（脏数据 + 调学习率）？
   - *参考要点*：Packing 直接翻倍了有效 Token 吞吐，清洗去重消除了复读机与噪声梯度污染——相当于同样时间吃进了 **2 倍以上更高营养密度的有效信号**。
