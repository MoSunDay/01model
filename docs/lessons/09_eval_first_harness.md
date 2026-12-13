# 第 09 课 · 建立「Eval-First 离线评测与故障注入裁判套件」

> **所属阶段**：L2 · 评测先行与数据工程
> **课堂学习笔记（Q&A）**：[09_qa.md](../qa/09_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 彻底学会 **PPL（困惑度）精确累计法**，避开“按批平均 PPL”的经典统计错账；② 亲手实现 4 大 Fail-Closed 红线裁判（权重 SHA-256 锁、8-gram 泄漏扫描、分桶最差尾部门禁、可溯源 JSON 报告）；③ 学会用 **3 类故障注入** 反向验收评测器自己是否靠谱。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Eval-First（评测先行）** | 先建好不可篡改的离线考卷与裁判，再开始炼丹——连“改好了还是改坏了”都测不准就绝不开训 |
| **Data Leakage（数据泄漏）** | 验证集原题或近重复文本混进训练集，导致跑分虚高、上线遇到新题瞬间露馅 |
| **N-gram 泄漏扫描** | 把文本切成连续 `N` 个字的小片段（如 8-gram）做集合交集，抓出偷偷混入训练集的相似考题 |
| **PPL（困惑度）** | Perplexity $= e^{\text{Loss}}$：直觉等于模型猜下一个字时「平均在几个候选词里犹豫」（`1.0` = 百分百确定） |
| **Worst-Tail（最差尾部门禁）** | 不止看所有题的平均分，死盯考得最差的那一类切片，防“9 科满分、1 科崩盘”被均值掩盖 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C9["第09课: Eval-First 裁判与故障注入"]

    C9 --> PPL["指标1: 精确困惑度 PPL"]
    PPL --> P1["定义: exp(全量Token总NLL / 有效Token总数)"]
    PPL --> P2["直觉: PPL=12 约等于每步在12个候选字里猜"]
    PPL --> P3["避坑: 严禁把每个batch的PPL直接求平均!"]

    C9 --> TAIL["指标2: 分桶最差尾部门禁"]
    TAIL --> TL1["按能力拆桶: 语法 / 算术 / 逻辑 / 长程指代"]
    TAIL --> TL2["同时审计 global_mean 与 worst_bucket_acc"]
    TAIL --> TL3["拒绝 95% 全局均值掩盖 0% 单项塌缩"]

    C9 --> SAFE["红线3&4: 防泄漏与权重不可变"]
    SAFE --> S1["8-gram 重叠扫描: 检测验证集偷混训练样本"]
    SAFE --> S2["评估前后参数 SHA-256 逐字节一致 (零隐式更新)"]
    SAFE --> S3["报告锚定 model_sha / dataset_sha / source_sha"]

    C9 --> FI["裁判自检: 3类故障注入"]
    FI --> F1["注入5%训练原题进验证集 -> 100%拦截"]
    FI --> F2["构造3桶100%+1桶0% -> 最差尾部门禁100%拦截"]
    FI --> F3["评测回调偷改1个参数bit -> SHA门禁100%拦截"]
```

---

## 二、两个新手必踩的评测统计暗坑

### 暗坑 1：算困惑度时直接 `mean([exp(loss_b) for b in batches])`
- **为什么错？**由琴生不等式（Jensen's Inequality），指数函数是严格凸函数，所以 $\frac{1}{M}\sum \exp(L_b) > \exp(\frac{1}{M}\sum L_b)$，而且最后一批往往样本数少，直接求平均会严重虚高且受 `batch_size` 影响！
- **精确公式**：用 `reduction="sum"` 累加全验证集所有有效 Token 的负对数似然 `total_nll` 与有效 Token 总数 `total_tokens`，最后做一次 `math.exp(total_nll / total_tokens)`！

### 暗坑 2：跨不同 Tokenizer 直接比 PPL 大小
- **为什么错？**词表 `V=256`（单字节）每步候选少、单 Token PPL 往往比 `V=32000` 低得多，但后者表达同样一句话只需要 1/3 的 Token！
- **跨分词器公平尺子**：改用 **BPB（Bits Per Byte，每字节比特数）**：
  $$\text{BPB} = \frac{\text{total\_nll}}{\text{total\_utf8\_bytes} \cdot \ln 2}$$
  无论你怎么换词表，**原文总字节数不变**，BPB 永远绝对公平！

---

## 三、核心实现细节：纯函数 Eval Harness 与故障注入（`zero2hero/l2_eval_harness.py`，0 `class`）

```python
import hashlib
import math
import torch
import torch.nn.functional as F


def params_sha256(params):
    """零拷贝计算模型全部参数字典的逐字节聚合 SHA-256（含张量名/形状/dtype）。"""
    agg = hashlib.sha256()
    for name in sorted(params.keys()):
        t = params[name].detach().cpu().contiguous()
        agg.update(("%s|%s|%s|" % (name, t.dtype, tuple(t.shape))).encode("ascii"))
        agg.update(memoryview(t.reshape(-1).view(torch.uint8).numpy()))
    return agg.hexdigest()


def scan_ngram_leakage(train_texts, val_texts, n=8, max_overlap_rate=0.005):
    """基于 n-gram 集合交集扫描训练/验证集数据泄漏（Fail-Closed）。"""
    def _ngrams(texts):
        grams = set()
        for txt in texts:
            toks = txt.split()
            for i in range(max(0, len(toks) - n + 1)):
                grams.add(tuple(toks[i : i + n]))
        return grams

    tr_g = _ngrams(train_texts)
    va_g = _ngrams(val_texts)
    if not va_g:
        return {"passed": True, "val_ngrams": 0, "overlap_count": 0, "overlap_rate": 0.0}
    overlap = len(tr_g & va_g)
    rate = float(overlap) / float(len(va_g))
    return {
        "passed": rate <= float(max_overlap_rate),
        "val_ngrams": len(va_g),
        "overlap_count": overlap,
        "overlap_rate": round(rate, 6),
        "threshold": float(max_overlap_rate),
    }


def evaluate_exact_ppl_and_bpb(val_batches, val_utf8_bytes, forward_fn, params, cfg, ignore_index=-100):
    """精确累计有效 Token 的 NLL，同时审计评估前后参数 SHA-256 逐字节不变。"""
    sha_before = params_sha256(params)
    total_nll = 0.0
    total_tokens = 0
    with torch.no_grad():
        for x, y in val_batches:
            logits = forward_fn(x, params, cfg)  # [B, T, V]
            valid = (y != ignore_index)
            n_tok = int(valid.sum().item())
            if n_tok == 0:
                continue
            nll_sum = float(F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                y.reshape(-1),
                ignore_index=ignore_index,
                reduction="sum",
            ).item())
            total_nll += nll_sum
            total_tokens += n_tok
    sha_after = params_sha256(params)
    avg_nll = total_nll / max(total_tokens, 1)
    ppl = math.exp(min(avg_nll, 30.0))
    bpb = total_nll / (max(int(val_utf8_bytes), 1) * math.log(2.0))
    return {
        "avg_nll": round(avg_nll, 6),
        "ppl": round(ppl, 4),
        "bpb": round(bpb, 6),
        "total_tokens": total_tokens,
        "sha_before": sha_before,
        "sha_after": sha_after,
        "params_unchanged": sha_before == sha_after,
    }


def audit_bucket_worst_tail(bucket_results, min_mean_acc=0.80, min_worst_acc=0.60):
    """分桶聚合准确率：均值与最差单桶必须同时过线才允许 PASS。"""
    rates = {
        name: (float(info["hits"]) / max(int(info["total"]), 1))
        for name, info in bucket_results.items()
    }
    total_hits = sum(int(info["hits"]) for info in bucket_results.values())
    total_cnt = max(sum(int(info["total"]) for info in bucket_results.values()), 1)
    mean_acc = float(total_hits) / float(total_cnt)
    worst_name, worst_acc = min(rates.items(), key=lambda kv: kv[1])
    return {
        "passed": (mean_acc >= min_mean_acc) and (worst_acc >= min_worst_acc),
        "mean_acc": round(mean_acc, 4),
        "worst_bucket": worst_name,
        "worst_acc": round(worst_acc, 4),
        "per_bucket": {k: round(v, 4) for k, v in rates.items()},
    }
```

---

## 四、如何用「故障注入」证明你的裁判没有放水？

写完评测器后，必须故意喂它 3 组“有毒输入”，断言它 **100% 报错拦截**：
1. **泄漏注入**：把训练集前 5% 文档原样复制进 `val_texts` → `scan_ngram_leakage(...)["passed"]` 必须为 `False`；
2. **最差尾部塌缩注入**：构造 `{"grammar": 100/100, "math": 100/100, "logic": 100/100, "long_ref": 0/20}`（全局均值 `93.75%` 极高！）→ `audit_bucket_worst_tail(...)["passed"]` 必须为 `False` 且点名 `worst_bucket == "long_ref"`；
3. **1-bit 权重篡改注入**：在模拟 `forward_fn` 中悄悄用 `view(torch.int32)` 异或翻转某个参数最低位 1 bit → `params_unchanged` 必须立刻返回 `False`！

---

## 五、本课自测题
1. **数学题**：如果模型在 100 个验证 Token 上的总 NLL 是 `230.26`，它的精确 `PPL` 是多少？
   - *参考要点*：`avg_nll = 2.3026`，$\text{PPL} = e^{2.3026} \approx \mathbf{10.0}$。
2. **对比题**：你把分词器从 `V=512` 升级成了 `V=2048`，发现新模型验证集 PPL 从 `18` 涨到了 `26`，是不是说明模型变差了？应该看哪个指标？
   - *参考要点*：不能直接比 PPL（词表扩大 4 倍后每步候选难度变大），必须换看与分词器无关的 **BPB（Bits Per Byte）** 和独立任务准确率！
3. **工程题**：为什么 `params_sha256` 在打包字节时要把张量的 `name`、`dtype` 和 `shape` 一并喂进哈希？
   - *参考要点*：防止仅重塑形状（如 `[4, 8]` 改 `[8, 4]`）或重命名张量但底层字节一致时逃过校验。
