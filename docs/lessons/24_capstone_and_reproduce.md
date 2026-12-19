# 第 24 课 · 小白毕业实战闭环与一键全离线复现指南（L0 → L5 全通关）

> **所属阶段**：L5 · 系统算账、量化导出与毕业实战部署（全课程毕业收官课）
> **课堂学习笔记（Q&A）**：[24_qa.md](../qa/24_qa.md)（含「单卡 24 GB 医疗助手 5 步实战拍板」「预训练 / SFT / RLVR / 外挂工具选型总账表」）
> **学完你能带走**：① 用一行 `bash scripts/run_zero2hero_capstone.sh` 在断网环境下从头跑完 24 课全链路，把每关真实数字落盘到 `out/`；② 读懂并运行纯函数 **11 项硬门禁毕业终审器**（`PASS 11/11`，少 1 项即一票否决）；③ 带走「全课程八大致命暗坑排雷速查表」与通往 **L6 `ORLM` 原生推理框架** 的交接地图。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Capstone（毕业闭环）** | 把前 23 课拆开学的零件串成一条完整流水线：从 0 语料分词一直跑到量化导出、KV-Cache 流式对话 |
| **Scorecard JSON（成绩单契约）** | 用机器可读的 JSON 记下 11 项真实数字，拒绝口头玄学喊“我感觉模型挺聪明” |
| **Hard Gate（一票否决硬门禁）** | 11 条死红线（0% 泄题、100% 语法合法、误差 `< 1e-4` 等），哪怕 10 项全优、1 项踩线，总判依然 FAIL |
| **Offline Reproducibility** | 锁死随机种子 `seed=42` 与本地脚本，断网状态下谁敲这行命令都能复现一模一样的 `PASS (11/11)` |

---

## 一、全课程 L0 → L5 毕业闭环思维导图

```mermaid
flowchart LR
    C24["第24课: LLM-Zero2Hero 毕业闭环"]

    C24 --> S1["1. 地基与分词 (#01-#05): 环境自检 + Byte-BPE 100% 无损"]
    S1 --> S2["2. 评测先行 (#09-#10): 冻结考卷 + 8-gram 查重 0% 泄题"]
    S2 --> S3["3. 预训练底座 (#06-#12): Mini-GPT 预训练 + 断电续训 0 偏差"]
    S3 --> S4["4. 指令与工具 (#13-#16): Loss Masking + LoRA + FSM 100% 合法"]
    S4 --> S5["5. 对齐真推理 (#17-#20): DPO/GRPO + 反事实翻转 + 零漂移"]
    S5 --> S6["6. 安全量化包 (#21-#22): 显存算账 + safetensors SHA-256 防篡改"]
    S6 --> S7["7. 终审成绩单 (#23-#24): KV-Cache 对拍提速 + 11/11 硬门禁全绿"]
```

---

## 二、真刀真枪：V100 毕业 11 项硬门禁实测成绩单（`out/l5_24_capstone_scorecard.json`）

为什么工业级训练不能只看“我觉得回答还行”？因为只要漏看任意一关，模型就会带着隐形炸弹上线（例如常规 `100%` 却反事实 `0%`、或者权重被人改了 1 个字节都没发现）。下面就是本仓库在 V100 上跑通 `bash scripts/run_zero2hero_capstone.sh` 产出的 **11 项真实体检总表**：

| # | 门禁指标（`metric`） | 大白话查什么 | 对应课次 | 及格红线 | V100 真实实测 | 终审 |
|---:|---|---|---|---:|---:|---|
| 1 | `bpe_roundtrip_acc` | 分词编码再解码能否 100% 还原原文 | `#05` | `>= 1.0` | **`1.0`（100%）** | PASS |
| 2 | `eval_leak_rate` | 训练集与冻结考卷 8-gram 泄题比例 | `#09/#10` | `<= 0.0` | **`0.0`（0% 泄漏）** | PASS |
| 3 | `resume_max_loss_diff` | 中断后读档续训与一口气跑完的 Loss 差 | `#11` | `< 1e-5` | **`0.0`（逐比特一致）** | PASS |
| 4 | `fsm_syntax_valid_rate` | 状态机约束解码下工具 JSON 合法率 | `#16` | `>= 1.0` | **`1.0`（100% 合法）** | PASS |
| 5 | `grpo_over_sft_gain` | GRPO 可验证强化学习相对 SFT 正确率净涨 | `#18` | `>= +0.10` | **`+0.25`（+25%）** | PASS |
| 6 | `cf_over_sft_gain` | 成对反事实翻转相对纯 SFT 遵从率净涨 | `#20` | `>= +0.20` | **`+0.9609`（+96.1%）** | PASS |
| 7 | `irr_flip_rate` | 无关规则微扰时答案乱跳的比例 | `#20` | `< 0.01` | **`0.0`（0% 乱跳）** | PASS |
| 8 | `tamper_1byte_rejected` | 权重最后 1 字节被篡改时能否当场拒载 | `#22` | `== True` | **`True`（100% 拦截）** | PASS |
| 9 | `quant_max_logit_err` | 混合精度头 INT8 相对 FP32 最大 Logit 误差 | `#22` | `< 0.05` | **`0.034225`** | PASS |
| 10 | `kv_parity_max_diff` | KV-Cache 32 步贪心与无 Cache 全量重算误差 | `#23` | `< 1e-4` | **`6.26e-7`** | PASS |
| 11 | `kv_speedup_ratio` | KV-Cache 相对无 Cache 实测提速倍率 | `#23` | `>= 2.0×` | **`2.132×`** | PASS |

> **总判结果**：**`PASS (11/11)`**！每一行数字都有 `out/l*_*.json` 磁盘实据可查，绝非估算或拍脑袋。

---

## 三、完整纯函数「11 门禁终审器」与一键复现命令

### 1. 纯函数毕业终审核心（`zero2hero/l5_capstone_gate.py`，0 `class`）

```python
import json
from datetime import datetime, timezone
from pathlib import Path

CAPSTONE_THRESHOLDS = {
    "bpe_roundtrip_acc": ("ge", 1.0),
    "eval_leak_rate": ("le", 0.0),
    "resume_max_loss_diff": ("lt", 1e-5),
    "fsm_syntax_valid_rate": ("ge", 1.0),
    "grpo_over_sft_gain": ("ge", 0.10),
    "cf_over_sft_gain": ("ge", 0.20),
    "irr_flip_rate": ("lt", 0.01),
    "tamper_1byte_rejected": ("eq", True),
    "quant_max_logit_err": ("lt", 0.05),
    "kv_parity_max_diff": ("lt", 1e-4),
    "kv_speedup_ratio": ("ge", 2.0),
}


def check_single_gate(metric_name, actual, op, target):
    """纯函数单门禁裁决器：按 ge/le/lt/eq 判定实际指标是否过红线。"""
    if op == "ge":
        ok = float(actual) >= float(target)
    elif op == "le":
        ok = float(actual) <= float(target)
    elif op == "lt":
        ok = float(actual) < float(target)
    elif op == "eq":
        ok = actual == target
    else:
        raise ValueError("Unknown comparator: %s" % op)
    return {"metric": metric_name, "actual": actual, "op": op, "target": target, "passed": bool(ok)}


def evaluate_capstone_report(report, thresholds=None):
    """对 11 项毕业指标执行一票否决终审：缺任意 1 项或未达红线即判 FAIL。"""
    rules = CAPSTONE_THRESHOLDS if thresholds is None else thresholds
    details = []
    for key, (op, target) in rules.items():
        if key not in report:
            details.append({"metric": key, "actual": None, "op": op, "target": target, "passed": False})
        else:
            details.append(check_single_gate(key, report[key], op, target))
    passed_cnt = sum(1 for d in details if d["passed"])
    all_passed = passed_cnt == len(details)
    summary = "PASS (%d/%d)" % (passed_cnt, len(details)) if all_passed else "FAIL (%d/%d)" % (passed_cnt, len(details))
    return all_passed, details, summary


def write_capstone_scorecard(out_path, report, thresholds=None):
    """生成带 UTC 时间戳与逐项门禁明细的毕业成绩单 JSON（离线可审计）。"""
    all_passed, details, summary = evaluate_capstone_report(report, thresholds=thresholds)
    payload = {
        "project": "LLM-Zero2Hero",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "verdict": summary,
        "all_passed": all_passed,
        "raw_metrics": dict(report),
        "gate_details": details,
    }
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return all_passed, str(target)
```

### 2. 一键全离线复现命令（真实脚本：`scripts/run_zero2hero_capstone.sh`）

在仓库根目录直接敲下面两行，即可按顺序跑完全部 24 个模块并在末尾输出 11 门禁总成绩单：
```bash
bash scripts/run_zero2hero_capstone.sh
# 单独重审已有 out/ 报告并打印总判：
python3 -m zero2hero.l5_capstone_gate --reports-dir out --out out/l5_24_capstone_scorecard.json
```

---

## 四、全课程「八大致命暗坑」终极排雷速查表

以后自己训任何大模型，出怪现象直接按症状查表秒定位：

| 翻车症状 | 最可能根因 | 立刻回查 |
|---|---|---|
| Loss 剧烈震荡或直接变 `NaN` | 忘写 `zero_grad` / 无 Warmup / 无梯度裁剪 / 未加 QK-Norm | 第 2、4、7、8 课 |
| 训练 Loss 跌到 `0.01`，一推理全是乱码 | 因果掩码下三角画反（偷看未来）或漏做 `logits[:, :-1]` 错位 | 第 6、8、17 课 |
| 验证集考 99 分，换新题瞬间拉胯 | 数据近重复泄题未清洗，或评测集没提前冻结 | 第 9、10 课 |
| SFT 后爱复读用户提问或伪造工具结果 | Prompt 与 `<result>...</result>` 区未填 `-100` 屏蔽 Loss | 第 13、16 课 |
| RL 奖励一路创新高，输出却变成“因此因此……” | 代理奖励可被套话刷分 + 撤掉了 `k3` KL 锚点 | 第 18、19 课 |
| 常规测试 `100%`，把规则改 1 个字就全错 | 纯 SFT 背了统计捷径，缺成对反事实翻转与无关零漂移约束 | 第 20 课 |
| 1B/7B 微调刚启动就爆显存（OOM） | 没算 AdamW `8P` 静态账，或未开 FlashAttn / Checkpointing / LoRA | 第 15、21 课 |
| 推理第 2 字起乱码，或中文隔三差五蹦 `` | KV-Cache 漏传 `RoPE pos_offset` / Top-P 没保老大 / 缺 UTF-8 缓冲 | 第 23 课 |

---

## 五、毕业之后去哪儿？四条实战进阶路线

1. **底层原生高性能推理引擎（[`ORLM`](https://github.com/MoSunDay/orlm)）**：立刻衔接阅读下一篇 [第七课（L6）· 训练交接给 ORLM 生产推理框架](../07_L6_orlm_inference_engine.md)——亲眼看你手写的 300 行 Python KV-Cache 与 `safetensors`，如何在 [`MoSunDay/orlm`](https://github.com/MoSunDay/orlm) 中进化成 **Zig + CUDA（`sm_70`/`sm_75`）生产框架**（PagedAttention、FP8 Block-128 GEMV、CUDA Graph 砍 99.1% 发射、Adaptive MTP 跑到 `237 tok/s`，并原生支持多模态 ViT 与外挂动态专家热重载）；
2. **动态外挂知识推理（[`DynaReason v2`](https://github.com/MoSunDay/dynareason)）**：直接承接第 14 课（硬灌知识诱发幻觉）与第 20 课（成对反事实翻转与零漂移），将“把知识硬背进静态权重”升级为 **冻结 `< 1B` 推理底座 + Hybrid Ontology-MoE 动态专家（`.dkw`/`.dkwp v2` 单次前向零梯度编译 `optimizer_steps == 0`）+ ORLM `nginx reload` 式亚毫秒零中断热重载与 `O(1)` 回滚**（详见 [v2 架构设计](https://github.com/MoSunDay/dynareason/blob/main/docs/v2/ARCHITECTURE_V2.md) 与 [SHA-256 实测基准账本](https://github.com/MoSunDay/dynareason/blob/main/docs/v2/BENCHMARKS_V2.md)）；
3. **多智能体博弈与自博弈强化学习（`XianArena`）**：把 L4 的可验证 RLVR 与反事实检验升级到多步不完全信息对抗场景；
4. **多机 GPU 集群调度与可观测平台（`k3as`）**：把单卡可复现闭环扩展到分布式集群弹性训练、断点自动恢复与全链路指标监控。

> **三仓实战进阶闭环**：[`01model`](https://github.com/MoSunDay/01model)（L0–L5 零黑盒训练底座与门禁方法论） → [`ORLM`](https://github.com/MoSunDay/orlm)（L6 Zig + CUDA 高性能推理与热重载底座） → [`DynaReason`](https://github.com/MoSunDay/dynareason)（冻结 `< 1B` 底座 + Ontology-MoE 动态外挂权重体系）。

---

## 六、终极毕业自测题（面试级三连问）

1. **实战架构题**：给你 10 万条医疗问答语料和 1 张 24 GB 显卡，要求 1 周内交付一个「100% 严守 JSON、绝不瞎编药名、低延迟」的助手。请按 L0→L5 列出 5 个关键技术拍板（完整拆解见 [24_qa.md](../qa/24_qa.md)）。
   - *参考要点*：① **Eval-First** 先冻结 JSON 合法率/禁编幻觉/反事实测试集并做 8-gram 去重；② **显存算账** 24 GB 必须上 QLoRA/LoRA + FlashAttn + Checkpointing；③ **SFT** 严格只对回答区算 Loss，并配拒答样本防硬灌幻觉；④ **部署护栏** 用 FSM 状态机保 `100%` 合法 JSON + 混合精度头 `safetensors` + SHA-256 导出；⑤ **双门禁** 验证通用 PPL 不退化且 KV-Cache 误差 `< 1e-4` 才准上线。
2. **方法论选型题**：什么时候用 **预训练**？什么时候用 **SFT / LoRA**？什么时候必须上 **GRPO / RLVR** 或 **外挂工具**？（四维对比总账表见 [24_qa.md](../qa/24_qa.md)）
   - *参考要点*：往模型大脑里灌海量新领域知识靠预训练/继续预训练；教它守对话格式、激发已有知识靠 SFT/LoRA；在可自动验算的难题上突破人类示范天花板靠 GRPO/RLVR；精确算术与实时变动规则绝不靠模型硬背，直接接外部工具或外挂知识库！
3. **工程纪律题**：为什么全课程死磕「先立 Eval-First、纯函数无隐藏状态、`safetensors + SHA-256`、一票否决硬门禁」四条规矩？
   - *参考要点*：大模型训练是高成本随机过程，任何一处隐藏状态污染、数据泄题或单指标刷分都会白烧算力得出假结论；这四条铁律把“看天吃饭的炼丹玄学”变成了可复现、可审计、可回滚的确定性工程！
