# 第 09 课 · 建立「Eval-First 离线评测与故障注入裁判套件」

> **所属阶段**：L2 · 评测先行与数据工程
> **课堂学习笔记（Q&A）**：[09_qa.md](../qa/09_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 用具体小数字彻底算懂 **PPL（困惑度）精确累计法** 与跨分词器公平尺子 **BPB**；② 亲手实现 4 道防作弊红线（SHA-256 考卷/权重锁、N-gram 泄题扫描、最差单科门禁、可溯源报告）；③ 学会用 **故障注入** 反向拷打评测裁判有没有放水。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Eval-First（评测先行）** | 在烧一分钱算力开训之前，先把不可篡改的离线考卷与铁面裁判锁进保险箱 |
| **Data Leakage（数据泄漏）** | 验证集原题或近重复文本混进训练集，导致考卷虚高、上线遇到新题立刻变傻 |
| **N-gram 泄漏扫描** | 把文本像滑窗一样切成连续 `N` 个字的小碎片求交集，精准抓出偷混进训练集的考题 |
| **PPL（困惑度）** | Perplexity $= e^{\text{Loss}}$：直觉等于模型猜下一个字时「平均在几个候选词里犹豫」（`1.0` = 百分百笃定） |
| **BPB（每字节比特数）** | 跨词表唯一公平尺子：用原文固定 UTF-8 字节数当分母，换分词器也不会失真 |
| **Worst-Tail（最差尾部门禁）** | 不止看所有题的平均分，死盯考得最差的那一科，防“9 科 100 分 + 1 科 0 分”靠均值混关 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C9["第09课: Eval-First 裁判与故障注入"]

    C9 --> PPL["指标1: 精确困惑度 PPL 与 BPB"]
    PPL --> P1["定义: exp(全量Token总NLL / 有效Token总数)"]
    PPL --> P2["避坑: 严禁把每个batch的PPL直接求平均!"]
    PPL --> P3["跨分词器公平尺子: BPB = total_nll / (bytes * ln2)"]

    C9 --> TAIL["指标2: 分桶最差尾部门禁"]
    TAIL --> TL1["按能力拆桶: 语法 / 算术 / 逻辑 / 长程指代"]
    TAIL --> TL2["同时审计 global_mean 与 worst_bucket_acc"]
    TAIL --> TL3["拒绝 93.75% 全局均值掩盖 0% 单科塌缩"]

    C9 --> SAFE["红线3&4: 防泄题与权重不可变"]
    SAFE --> S1["N-gram 重叠扫描: 抓出偷混进训练集的考题"]
    SAFE --> S2["考卷与模型参数 SHA-256 指纹锁 (改1 bit即报警)"]

    C9 --> FI["裁判自检: 故障注入反向拷打"]
    FI --> F1["偷塞训练原题进验证集 -> 100%抓出现行"]
    FI --> F2["喂随机婴儿 / 全零僵尸模型 -> PPL 飙到 48.0 立刻判挂"]
    FI --> F3["3桶100%+1桶0% -> 最差尾部门禁100%拦截"]
```

---

## 二、拿 3 组小学算术数字，秒懂最容易算错的评测暗坑！

### 1. 为什么 `PPL = e^Loss` 刚好等于“平均在几个字里犹豫”？
* 如果模型每步在 **`10` 个字**里均等乱猜（猜中概率 `1/10 = 0.1`），`Loss = -ln(0.1) = 2.3026`，算 $e^{2.3026} = \mathbf{10.0}$！
* 如果模型 100% 笃定（概率 `1.0`），`Loss = 0`，算 $e^0 = \mathbf{1.0}$！
* 如果词表 `V = 48` 且权重全清零（盲猜），V100 实测 `PPL` 严格等于 **`48.0`**！

### 2. 暗坑 ①：为什么绝不能把每个 Batch 的 PPL 直接求平均？（算完直接笑出声！）
假设验证集只有 2 批（各 100 个 Token）：Batch 1 很简单 `Loss = 0`（PPL = $e^0 = \mathbf{1.0}$），Batch 2 很难 `Loss = 4`（PPL = $e^4 \approx \mathbf{54.6}$）：
* ❌ **新手错法（直接平均两个 PPL）**：`(1.0 + 54.6) ÷ 2 = ` **`27.8`**（严重虚高近 **4 倍**，而且改一下 `batch_size` 分数就乱飘！）；
* ✅ **精确做法（先累加全部 Token 的总 Loss 除以总 Token 数，最后只做一次 `exp`）**：
  平均 Loss = `(0 + 4) ÷ 2 = 2.0` $\rightarrow$ 真实 PPL = $e^{2.0} = \mathbf{7.39}$！

### 3. 暗坑 ②：跨不同分词器直接比 PPL 会上大当！（用 10 字节句子算 BPB！）
同样一段 **10 字节** 的原文，两个模型能力**完全一模一样**（整句总 NLL 都是 `6.93`），只是换了分词器：
* **分词器 A（切得碎，10 个 Token）**：单 Token 平均 Loss = `6.93 / 10 = 0.693` $\rightarrow$ PPL = $e^{0.693} = \mathbf{2.0}$；
* **分词器 B（压得紧，5 个 Token）**：单 Token 平均 Loss = `6.93 / 5 = 1.386` $\rightarrow$ PPL = $e^{1.386} = \mathbf{4.0}$！
直接比 PPL，你会冤枉 B 笨了一倍！换成 **BPB（每字节比特数）** $\text{BPB} = \frac{\text{总 NLL}}{\text{总字节数} \times \ln 2}$：
* A 和 B 的 BPB 全都是 `6.93 ÷ (10 × 0.693) = ` **`1.0 bit/byte`** —— **不管怎么换词表，原文总字节数永远不变，BPB 100% 公平！**

---

## 三、完整纯函数 Eval Harness 与 4 道铁闸（`zero2hero/l2_eval_first.py` 核心骨架，0 `class`）

```python
import hashlib
import math
import torch
import torch.nn.functional as F


def params_sha256(params):
    """计算模型全部参数字典的逐字节聚合 SHA-256（含张量名/形状/dtype）。"""
    agg = hashlib.sha256()
    for name in sorted(params.keys()):
        t = params[name].detach().cpu().contiguous()
        agg.update(("%s|%s|%s|" % (name, t.dtype, tuple(t.shape))).encode("ascii"))
        agg.update(memoryview(t.reshape(-1).view(torch.uint8).numpy()))
    return agg.hexdigest()


def scan_ngram_leakage(train_texts, val_texts, n=8, max_overlap_rate=0.005):
    """基于 n-gram 滑窗碎片交集扫描考前泄题（Fail-Closed）。"""
    def _ngrams(texts):
        grams = set()
        for txt in texts:
            s = " ".join(txt.split())
            for i in range(max(0, len(s) - n + 1)):
                grams.add(s[i : i + n])
        return grams

    tr_g, va_g = _ngrams(train_texts), _ngrams(val_texts)
    if not va_g:
        return {"passed": True, "val_ngrams": 0, "overlap_count": 0, "overlap_rate": 0.0}
    overlap = len(tr_g & va_g)
    rate = float(overlap) / float(len(va_g))
    return {
        "passed": rate <= float(max_overlap_rate),
        "val_ngrams": len(va_g),
        "overlap_count": overlap,
        "overlap_rate": round(rate, 6),
    }


def evaluate_exact_ppl_and_bpb(val_batches, val_utf8_bytes, forward_fn, params, cfg, ignore_index=-100):
    """精确累计有效 Token 的 NLL，同时审计评估前后参数 SHA-256 逐字节不变。"""
    sha_before = params_sha256(params)
    total_nll, total_tokens = 0.0, 0
    with torch.no_grad():
        for x, y in val_batches:
            logits = forward_fn(x, params, cfg)
            n_tok = int((y != ignore_index).sum().item())
            if n_tok == 0:
                continue
            total_nll += float(F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                ignore_index=ignore_index, reduction="sum",
            ).item())
            total_tokens += n_tok
    sha_after = params_sha256(params)
    avg_nll = total_nll / max(total_tokens, 1)
    return {
        "avg_nll": round(avg_nll, 6),
        "ppl": round(math.exp(min(avg_nll, 30.0)), 4),
        "bpb": round(total_nll / (max(int(val_utf8_bytes), 1) * math.log(2.0)), 6),
        "total_tokens": total_tokens,
        "params_unchanged": sha_before == sha_after,
    }


def audit_bucket_worst_tail(bucket_results, min_mean_acc=0.80, min_worst_acc=0.60):
    """分桶聚合准确率：全局均值与考得最差的一科必须同时过线才放行！"""
    rates = {k: float(v["hits"]) / max(int(v["total"]), 1) for k, v in bucket_results.items()}
    mean_acc = sum(int(v["hits"]) for v in bucket_results.values()) / max(sum(int(v["total"]) for v in bucket_results.values()), 1)
    worst_name, worst_acc = min(rates.items(), key=lambda kv: kv[1])
    return {
        "passed": (mean_acc >= min_mean_acc) and (worst_acc >= min_worst_acc),
        "mean_acc": round(mean_acc, 4),
        "worst_bucket": worst_name,
        "worst_acc": round(worst_acc, 4),
    }
```

---

## 四、用「故障注入」反向拷打裁判（V100 真实跑分实锤！）

最怕裁判代码自己藏着 Bug、喂废铁也给 90 分！我们故意喂它 **3 组有毒输入**（实测报告 `out/l2_09_eval_first_report.json`）：
1. **考前泄题注入**：干净验证集 `leak_rate = 0.0` 放行；故意把 1 条训练原话偷塞进第 2 号位 $\rightarrow$ 扫描器瞬间抓出 `leaked_indices = [2]` 拦截！
2. **废铁模型注入（词表 `V = 48`）**：正常训好的模型 PPL = **`1.0197`**；喂入随机初始化婴儿 PPL = **`48.82`**、全零权重僵尸 PPL = **`48.0`** $\rightarrow$ 裁判 100% 判挂！
3. **偏科坍塌注入**：3 科 `100/100` + 1 科 `0/20`（全局均值高达 **`93.75%`**！）$\rightarrow$ `audit_bucket_worst_tail` 拒绝放行并精准点名最差桶！

---

## 五、本课自测题
1. **数学题**：如果模型在 100 个验证 Token 上的总 NLL 是 `230.26`，它的精确 `PPL` 是多少？
   - *参考要点*：`avg_nll = 2.3026`，$\text{PPL} = e^{2.3026} \approx \mathbf{10.0}$（平均在 10 个字里犹豫）。
2. **对比题**：把词表从 `V=512` 升级到 `V=2048` 后，验证集 PPL 从 `18` 涨到 `26`，说明模型变笨了吗？该看什么指标？
   - *参考要点*：不能直接跨词表比 PPL，必须改看分母固定为原文 UTF-8 字节数的 **BPB** 和下游独立任务准确率！
3. **工程题**：为什么 `params_sha256` 在打包字节时要把张量的 `name / dtype / shape` 一并算进哈希？
   - *参考要点*：防止仅重塑形状（如 `[4, 8]` 变 `[8, 4]`）或互换张量名但底层字节相同时逃过校验。
