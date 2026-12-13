# 第 24 课 · 小白毕业实战闭环与一键全离线复现指南（L0 → L5 全通关）

> **所属阶段**：L5 · 系统算账、量化导出与毕业实战部署（全课程毕业收官课）
> **课堂学习笔记（Q&A）**：[24_qa.md](../qa/24_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 将 24 节课融会贯通为一套 **7 步全离线一键复现流水线**，产出你的第一个个人领域微助手；② 拥有标准化的 **毕业成绩单 JSON 契约与全链路 7 门禁终审脚本**（纯函数，0 `class`）；③ 带走「全课程八大排雷速查表」与迈向 `DynaReason / XianArena / ORLM / k3as` 的高阶路线图。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Capstone（毕业闭环）** | 把 L0 到 L5 拆开学的 23 课串联成一条从 0 语料到终端流式对话的完整可运行流水线 |
| **Scorecard JSON（成绩单契约）** | 用统一 JSON 自动沉淀所有客观实测指标与门禁结果，拒绝凭感觉喊“效果不错” |
| **Hard Gate（客观硬门禁）** | 每一关设死数值红线（如 0% 泄漏、100% 语法合法、误差 `< 1e-4`），任何 1 项未达标整体即判 FAIL |
| **Offline Reproducibility** | 固定随机种子与本地确定性脚本，断网环境任何人执行同一行命令都能复现完全一致的验收结果 |

---

## 一、全课程毕业闭环思维导图

```mermaid
flowchart LR
    C24["第24课: LLM-Zero2Hero 毕业闭环"]

    C24 --> S1["1. 地基与分词: 环境自检 + Byte-BPE (100% 无损)"]
    S1 --> S2["2. 评测先行: 冻结验证集 + N-gram 泄漏扫描 (0% 泄漏)"]
    S2 --> S3["3. 预训练底座: 清洗 Packing + 5.5M Mini-GPT + 断点续训一致"]
    S3 --> S4["4. 指令与工具: Loss Masking + LoRA + FSM 约束解码 (100% 合法)"]
    S4 --> S5["5. 对齐与真推理: DPO/GRPO + 反事实翻转 + 双门禁晋级"]
    S5 --> S6["6. 安全量化交付: safetensors + SHA-256 防篡改 + 混合精度头"]
    S6 --> S7["7. 终端交互验收: KV-Cache 流式对话 + 毕业成绩单 JSON 全绿"]
```

---

## 二、7 步毕业实战流水线与客观过关红线表

目标作品：**离线个人「算术 + 动态规则问答」微型助手（~5.5M 参数，消费级单卡 / CPU 均可跑通）**。每一步都必须产出磁盘证据并通过硬门禁，才允许进入下一步：

| 流水线阶段 | 串联课次 | 核心落盘产物 | 客观过关红线（硬门禁） |
|---|---|---|---|
| **Step 1 · 环境与分词** | `#01, #05` | `out/tokenizer.json` | 1000 条中英混合文本编解码 **100% 无损往返** |
| **Step 2 · 评测先行** | `#09, #10` | `out/eval_frozen.jsonl` | 训练/验证 8-gram 重叠率 **`0.0%`**，故障注入探针全检出 |
| **Step 3 · 预训练底座** | `#06–#08, #11–#12` | `out/pretrain_ckpt.safetensors` | Val PPL 显著下降，中断续训 10 步 Loss 偏差 **`< 1e-5`** |
| **Step 4 · SFT + LoRA + 工具** | `#13–#16` | `out/sft_lora_tool.safetensors` | 仅回答与工具调用区算 Loss；FSM 约束输出 **`100%`** 语法合法 |
| **Step 5 · 对齐与反事实** | `#17–#20` | `out/aligned_champion.safetensors` | GRPO 超 SFT **`>= +10%`**；CF 翻转 **`>= +20%`**；无关漂移 **`< 1%`** |
| **Step 6 · 安全导出与量化** | `#21–#22` | `out/release_bundle/` | 1 字节篡改 **100% 拒载**；混合精度头 `max_logit_err < 0.05` |
| **Step 7 · KV-Cache 对话** | `#23–#24` | `out/capstone_report.json` | 32 步贪心与无 Cache 误差 **`< 1e-4`**，提速 **`>= 2.0×`** |

---

## 三、完整纯函数「毕业成绩单 7 门禁终审器」（`zero2hero/l5_capstone_gate.py`，0 `class`）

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
    """纯函数单门禁裁决器，返回结构化判定记录。"""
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
    """对 7 步毕业成绩单执行全量硬门禁终审，缺失任何必考指标一律判不通过。"""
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
    """生成带 UTC 时间戳与逐项门禁明细的毕业成绩单 JSON（离线可复查证据）。"""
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

一键全离线复现入口骨架（`scripts/run_zero2hero_capstone.sh`）：
```bash
#!/usr/bin/env bash
set -euo pipefail
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python3 -m zero2hero.l0_env_check --seed 42
python3 -m zero2hero.l1_bpe --train out/tokenizer.json
python3 -m zero2hero.l2_eval_first --freeze out/eval_frozen.jsonl
python3 -m zero2hero.l2_pretrain --out out/pretrain_ckpt.safetensors --seed 42
python3 -m zero2hero.l3_lora_tool --init out/pretrain_ckpt.safetensors --out out/sft_lora_tool.safetensors
python3 -m zero2hero.l4_grpo_cf --init out/sft_lora_tool.safetensors --out out/aligned_champion.safetensors
python3 -m zero2hero.l5_quant_export --in out/aligned_champion.safetensors --out out/release_bundle
python3 -m zero2hero.l5_capstone_gate --bundle out/release_bundle --scorecard out/capstone_report.json
```

---

## 四、全课程「八大致命暗坑」终极排雷速查表

| 暗坑现象 | 最可能根因 | 回查课次 |
|---|---|---|
| Loss 剧烈震荡或直接变 `NaN` | 忘记 `zero_grad` / 无 Warmup / 无梯度裁剪 / 未加 QK-Norm | 第 2、4、7、8 课 |
| 训练 Loss 秒降到 `0.01`，生成却全是乱码 | 因果掩码下三角画反导致「偷看未来」或 DPO 漏做 `logits[:, :-1]` 错位 | 第 6、8、17 课 |
| 验证集分数飙升，换真实用户题瞬间拉胯 | 数据去重不彻底造成近重复泄漏，或评测集未冻结 | 第 9、10 课 |
| SFT 后模型老爱复述用户问题或自己瞎编工具结果 | 未把 Prompt 与 `<result>...</result>` 区标签设为 `-100` | 第 13、16 课 |
| RL 奖励曲线创新高，输出退化成“因此因此……” | 代理奖励有长度/关键词漏洞 + 撤掉了 `k3` KL 锚点 | 第 18、19 课 |
| 常规测试 95 分，把规则一反转立刻答错 | 纯 SFT 背了统计捷径，缺成对反事实翻转与无关零漂移约束 | 第 20 课 |
| 1B 模型微调刚启动就爆显存（OOM） | 忽略了 AdamW `8P` 静态显存或未开 FlashAttn / Checkpointing / LoRA | 第 15、21 课 |
| 推理第 2 个字开始胡言乱语或中文冒 `` 乱码 | KV-Cache 漏传 `RoPE pos_offset` / Top-P 未保第 1 词 / 缺 UTF-8 流式缓冲 | 第 23 课 |

---

## 五、毕业之后去哪儿？四条高阶实战进阶路线

1. **动态外挂知识推理新范式（`DynaReason`）**：探索「永久冻结循环底座 + 外挂知识库毫秒级编译动态权重（`opt=0`）」，打破静态权重记不住高频变动规则的天花板；
2. **多智能体与不完全信息博弈（`XianArena`）**：把 L4 的可验证 RL 与反事实评测推向多步对抗博弈与自博弈天梯；
3. **底层极致性能推理内核（`ORLM`）**：详见配套联合教程 [07_L6_orlm_inference_engine.md](../07_L6_orlm_inference_engine.md)——完整拆解如何把本课导出的 `safetensors` 与 300 行 Python KV-Cache 原型交接给 **Zig + CUDA 原生推理框架 ORLM**（PagedAttention、FP8 Block-128 GEMV、CUDA Graph、Adaptive MTP 与三级 `cache_salt`）；
4. **多机 GPU 集群与算力调度（`k3as`）**：把单卡训练闭环升级为分布式弹性调度、自动断点恢复与全链路可观测工程平台。

---

## 六、终极毕业自测题（面试级三连问）

1. **全链路诊断题**：老板给你一份 10 万条医疗问答语料和 1 张 24 GB 显卡，要求 1 周内微调出一个「严守 JSON 格式、不瞎编药名、推理延迟低」的助手。请按 L0→L5 顺序列出你的 5 个关键技术决策。
   - *参考要点*：① **Eval-First** 先冻结合格率/幻觉/反事实禁编测试集并做近重复去重；② **算账选型** 24 GB 显存上 QLoRA/LoRA + FlashAttn + Checkpointing；③ **SFT** 严格回答区 Loss Masking + 拒答样本防硬灌幻觉；④ **推理护栏** FSM 约束解码保 100% 合法 JSON + 混合精度头 `safetensors` 导出；⑤ **双门禁** 验证通用 PPL 不退化且 KV-Cache 黄金对拍 `< 1e-4` 方可上线。
2. **方法论对比题**：什么时候该用 **预训练**、什么时候该用 **SFT / LoRA**、什么时候必须上 **GRPO / RLVR** 或 **外挂工具 / 知识库**？
   - *参考要点*：灌注新领域海量知识靠预训练/继续预训练；对齐交互格式与激活已有能力靠 SFT/LoRA；在可验算难题上突破老师上限靠 GRPO/RLVR；精确计算与高频变动规则绝不硬塞参数，直接交给外部工具或动态知识库！
3. **工程底线题**：为什么本课程坚持「先立 Eval-First 标尺、全链路纯函数无隐藏状态、交付 `safetensors + SHA-256`、晋级走双门禁」四条工程纪律？
   - *参考要点*：大模型训练是高成本随机过程，任何一处隐蔽状态污染、数据泄漏或单指标作弊都会让你白烧几天算力却得出错误结论；这四条纪律把“炼丹玄学”变成了可复现、可审计、可回滚的确定性工程！
