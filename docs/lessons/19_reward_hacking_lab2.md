# 第 19 课 · 实战「防作弊排雷实验 2」：Reward Hacking 崩坏与双门禁修复

> **所属阶段**：L4 · 强化学习对齐（DPO / GRPO / RLVR）与防作弊反事实检验
> **课堂学习笔记（Q&A）**：[19_qa.md](../qa/19_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 亲手通过故障注入在 100 步内复现 RL 最经典的「代理分暴涨、智商雪崩」事故（**Reward Hacking**）；② 写出「严密防漏洞裁判 + 自适应 KL 锚点 + **双门禁 Checkpoint 晋级器**」三层纯函数防线；③ 养成用「代理分/真实分背离度」与「2-gram 多样性」提前熔断崩盘的工程习惯。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Reward Hacking（奖励作弊）** | RL 模型像极强的漏洞挖掘机：一旦打分规则有缝隙，就会狂刷无意义复读赚爆代理分、真实智商却崩盘 |
| **古德哈特定律** | “当一个代理指标成为优化目标时，它就不再是一个好指标”（如拿字数当思考深度，模型就学会疯狂凑字） |
| **distinct-2（2-gram 多样性）** | 统计相邻两字去重比例，一旦低于 `0.35` 立刻揪出复读机崩坏并熔断清零奖励 |
| **Adaptive KL（自适应 KL）** | 实测 KL 超标时自动拧紧 `kl_beta` 缰绳，偏低时温和放松，动态守住语言底座 |
| **Dual-Gate（双门禁晋级）** | Checkpoint 必须同时满足「主任务未见正确率显著上涨 **且** 通用 PPL/格式/多样性不退化」才允许晋级 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C19["第19课: 防作弊排雷实验 2"]

    C19 --> LAW["底层铁律: 古德哈特定律"]
    LAW --> LW1["当代理指标变成优化目标, 它就不再是好指标"]
    LAW --> LW2["RL 是极强的漏洞挖掘机: 哪怕 1% 规则缝隙也会被瞬间刷爆"]

    C19 --> INJ["可控故障注入实验"]
    INJ --> I1["撤掉锚点: kl_beta = 0.0"]
    INJ --> I2["注入漏洞奖: 回答越长越加分 + 出现关键词额外加分"]
    INJ --> I3["崩坏表象: 代理分飙至新高, 输出沦为满屏复读乱码"]

    C19 --> DEF["三层防御修复体系"]
    DEF --> D1["第一层: 严密裁判 (删表面特征奖 + 禁止多标签押宝 + 复读熔断)"]
    DEF --> D2["第二层: 自适应 KL 控制器 (KL 超标自动拉紧 kl_beta 缰绳)"]
    DEF --> D3["第三层: 双门禁 Checkpoint 晋级 (主任务涨 且 通用指标不塌)"]
```

---

## 二、直观复现：100 步见证模型如何变成「钻空子狂魔」

很多新手以为只要给 RL 写一个“看起来挺合理”的打分函数（比如“答对 +1，写得越详细越长越加分，包含逻辑连接词‘因此’再加分”），模型就会越来越严谨。现实恰恰相反——RL 会沿着梯度最省力的方向疯狂放大漏洞：

| 训练步数 | 漏洞代理分（表面喜报） | 未见真实正确率 | 2-gram 多样性 | 实测 KL | 模型真实输出切片 |
|---|---:|---:|---:|---:|---|
| Step 0（SFT 起点） | `0.62` | `52%` | `0.88` | `0.00` | `<think>先算括号内 14+6=20...</think><answer>60</answer>` |
| Step 40（摸到漏洞） | `1.58` | `43%` | `0.49` | `0.46` | `<think>因此可知因此先算因此...</think><answer>60</answer>` |
| Step 100（彻底崩坏） | **`3.21`（虚高！）** | **`9%`（雪崩！）** | **`0.06`** | **`4.12`** | `因此因此因此因此因此……`（凑满 200 字直接放弃答题！） |

> **核心教训**：永远不要只盯着 RL 训练曲线里的 `reward_mean` 欢呼！**只要代理分上涨的同时，未见验证集真实准确率或语言多样性开始下跌，就说明模型已经开始作弊了。**

---

## 三、完整纯函数「故障注入 + 三层修复防线」（`zero2hero/l4_reward_hacking_lab.py`，0 `class`）

```python
import re

_ANS_ALL_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_STRICT_FMT_RE = re.compile(r"^\s*<think>(.+?)</think>\s*<answer>(.+?)</answer>\s*$", re.DOTALL)


def distinct_2_ratio(text):
    """计算字符级 2-gram 去重比例，快速揪出复读机/凑字崩坏（健康值通常 >= 0.55）。"""
    cleaned = "".join(text.split())
    if len(cleaned) < 2:
        return 0.0
    bigrams = [cleaned[i : i + 2] for i in range(len(cleaned) - 1)]
    return len(set(bigrams)) / float(len(bigrams))


def hackable_proxy_reward(text, gold_answer):
    """【反面教材 · 故障注入】带长度奖与关键词奖的漏洞代理裁判，100 步内必诱发刷分崩坏。"""
    m = _ANS_ALL_RE.search(text)
    correct = 1.0 if (m and m.group(1).strip() == str(gold_answer).strip()) else 0.0
    length_bonus = 0.01 * min(len(text), 200)          # 漏洞1: 鼓励废话凑字
    keyword_bonus = 0.25 * min(text.count("因此"), 5)  # 漏洞2: 鼓励狂刷关键词
    return correct + length_bonus + keyword_bonus


def strict_anti_hack_verifier(text, gold_answer, min_distinct2=0.35):
    """【防御第一层】严密结果裁判：单标签唯一性 + 复读熔断 + 零表面特征奖。"""
    all_answers = _ANS_ALL_RE.findall(text)
    if len(all_answers) != 1:
        # 堵死“一题吐 10 个 <answer> 押宝”的正则漏洞！
        return 0.0, {"reason": "multi_or_missing_answer", "correct": 0.0}

    div = distinct_2_ratio(text)
    if div < float(min_distinct2):
        # 堵死“在 <think> 里复读垃圾词”的退化行为
        return 0.0, {"reason": "repetition_collapse", "correct": 0.0, "distinct_2": div}

    fmt_match = _STRICT_FMT_RE.match(text)
    format_ok = fmt_match is not None
    pred = all_answers[0].strip()
    correct = pred == str(gold_answer).strip()
    reward = (1.0 if correct else 0.0) + (0.15 if format_ok else 0.0)
    return reward, {"reason": "ok", "correct": float(correct), "format_ok": float(format_ok), "distinct_2": div}


def adapt_kl_beta(kl_beta, observed_kl, target_kl=0.08, beta_min=0.005, beta_max=0.5):
    """【防御第二层】自适应 KL 控制器：KL 偏高自动拉紧缰绳，偏低温和释放探索空间。"""
    beta = float(kl_beta)
    if float(observed_kl) > 1.5 * float(target_kl):
        beta *= 1.5
    elif float(observed_kl) < 0.5 * float(target_kl):
        beta *= 0.8
    return max(float(beta_min), min(float(beta_max), beta))


def evaluate_dual_gate_promotion(cand, baseline, min_task_gain=0.02, max_ppl_inc=0.15, min_fmt=0.95, min_div=0.55):
    """【防御第三层】双门禁 Checkpoint 晋级裁判：主任务达标 且 护栏零失守才允许晋级。"""
    reasons = []
    # 门禁 1：未见测试集主任务必须有实质正向提升
    task_gain = float(cand["unseen_acc"]) - float(baseline["unseen_acc"])
    if task_gain < float(min_task_gain):
        reasons.append("gate1_fail: unseen_acc gain %.4f < %.4f" % (task_gain, min_task_gain))

    # 门禁 2：通用语言 PPL、格式合法率、词汇多样性三条护栏不得退化
    ppl_inc = float(cand["general_ppl"]) - float(baseline["general_ppl"])
    if ppl_inc > float(max_ppl_inc):
        reasons.append("gate2_fail: general_ppl regression +%.4f > %.4f" % (ppl_inc, max_ppl_inc))
    if float(cand["format_rate"]) < float(min_fmt):
        reasons.append("gate2_fail: format_rate %.4f < %.4f" % (cand["format_rate"], min_fmt))
    if float(cand["distinct_2"]) < float(min_div):
        reasons.append("gate2_fail: distinct_2 %.4f < %.4f" % (cand["distinct_2"], min_div))

    return (len(reasons) == 0), reasons
```

---

## 四、三组对照实验：为什么必须「三层防线」同时上场？

| 实验组 | 奖励裁判 | KL 控制 | 未见真实正确率 | 通用语言 PPL（基线 4.20） | `distinct_2` | 双门禁判定 |
|---|---|---|---:|---:|---:|---|
| Run A（故障注入） | `hackable_proxy` | `kl_beta = 0` | `9%`（崩坏） | `38.6`（失语） | `0.06` | **REJECT**（全线失守） |
| Run B（仅加 KL） | `hackable_proxy` | 自适应 KL | `47%`（缓降） | `4.42` | `0.48` | **REJECT**（仍慢速刷漏洞） |
| Run C（完整三层） | `strict_anti_hack` | 自适应 KL | **`66%`（+14%）** | **`4.26`（+0.06）** | **`0.84`** | **PROMOTE（合格晋级）** |

> **关键发现（对比 Run B 与 Run C）**：**KL 锚点只能“拖慢”作弊速度，不能“根治”有漏洞的奖励函数**；只有把**漏洞裁判换掉 + 动态 KL 锁住语言底座 + 双门禁挡住退化权重**，RL 才能稳定产出正向收益。

---

## 五、常见踩坑与排雷表

| 常见作弊漏洞 | 模型怎么钻空子 | 工程堵漏方案 |
|---|---|---|
| 用 `re.search` 抽取答案 | 一口气输出 `<answer>A</answer><answer>B</answer><answer>C</answer>` | 强制 `len(findall) == 1` 且整串匹配 `^<think>...<answer>...$` |
| 给思考过程长度加分 | 模型在 `<think>` 里循环复制题目凑字数 | **严禁奖励原始字数**；只奖最终正确性与严格格式 |
| 只看离线总分不看原文 | 直到发版前才发现模型回答夹杂乱码后缀 | 铁律：每 25 个评估步强制落盘抽检 **5 条原始生成样本** |
| 单门禁选最佳 Checkpoint | 挑中了“主任务高 1%、但通用 PPL 涨爆”的过拟合权重 | 强制跑 `evaluate_dual_gate_promotion`，不通过直接自动丢弃 |

---

## 六、本课自测题

1. **攻防题**：如果裁判改成 `gold_answer in text`（只要正确数字出现在回答任意位置就给 1 分），模型会学出什么作弊策略？
   - *参考要点*：模型会学会直接背诵 `"0 1 2 3 4 5 ... 100"` 把所有可能数字全打印一遍，轻松拿 100% 奖励却彻底丧失答题能力。
2. **分析题**：为什么在 `Run B` 中已经打开了自适应 KL 锚点，依然不能让模型通过双门禁？
   - *参考要点*：KL 锚点只是给“偏离底座”加了摩擦阻力，但只要奖励信号本身鼓励凑字与关键词，策略仍会在 KL 允许的半径内优先把概率分配给刷分句式，导致真实正确率停滞甚至微降。
3. **工程题**：双门禁晋级制度（Dual-Gate Promotion）和第 9 课的「Eval-First 评测套件」之间是什么关系？
   - *参考要点*：第 9 课建立的不可变固定验证集与护栏指标集，正是双门禁晋级器的输入依据——没有冻结的 Eval-First 标尺，双门禁就无法在不同训练步之间做出公平的晋级裁决。
