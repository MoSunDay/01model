# 第 16 课 · 结构化输出与工具调用微调（控制 Token + FSM 约束解码 + 安全沙箱）

> **所属阶段**：L3 · 监督微调（SFT）与高效微调（LoRA）（本阶段收官课）
> **课堂学习笔记（Q&A）**：[16_qa.md](../qa/16_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 用逐秒接力表看穿 AI Agent 怎么靠「暂停—执行—续写」调工具；② 用 5 个具体 Logit 数字算懂 **FSM 语法掩码如何做到数学级 100% 合法输出**；③ 写出禁裸 `eval` 的纯函数 AST 白名单沙箱与 `<result>` 区域 `-100` 掩码。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Control Token（控制符）** | 专门划分的原子暗号 `<tool>`、`</tool>`、`<result>`、`</result>`，让模型和外部程序精准对暗号 |
| **Pause-Execute-Resume 循环** | AI Agent 全部本质：模型吐暗号 → 外围程序按暂停 → 本地算完塞回 `<result>` → 模型醒来抄结果作答 |
| **FSM（有限状态机）** | Finite State Machine：按当前进度查规矩表，规定“这一步只允许吐哪几个合法 Token” |
| **Constrained Decoding（约束解码）** | 推理每步把所有非法 Token 的打分（Logit）刷成 `-∞`（Softmax 概率 = `0%`），数学级保证 **100% 合法格式** |
| **AST Sandbox（语法树沙箱）** | 严禁对模型输出跑危险 `eval()`，改用 Python 抽象语法树白名单仅放行安全加减乘除，防黑客注入与死循环 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C16["第16课: 工具调用与约束解码"]

    C16 --> TOK["控制 Token 与 SFT 掩码"]
    TOK --> TK1["6个原子符: TOOL / END_TOOL / RESULT / END_RESULT / ANS / END_ANS"]
    TOK --> TK2["铁律: <user> 与 <result> 都必须设成 -100!"]
    TOK --> TK3["原因: <result> 是外部算完贴进来的, 强行监督会逼模型瞎算"]

    C16 --> LOOP["Pause-Execute-Resume 4步接力"]
    LOOP --> LP1["1. 模型吐暗号 <tool>15*3</tool>"]
    LOOP --> LP2["2. 外围程序捕到 </tool> 立即暂停生成"]
    LOOP --> LP3["3. 本地 AST 沙箱算出 45 -> 拼入 <result>45</result>"]
    LOOP --> LP4["4. 模型醒来读结果, 续写 <answer>45</answer><eos>"]

    C16 --> FSM["FSM 语法掩码 (100% 合法)"]
    FSM --> FS1["查表 allowed_ids, 把全部非法 Token Logit 置 -inf"]
    FSM --> FS2["V100实测: 20道未见乘法题 语法合法 100%, 精确命中 100%!"]

    C16 --> SEC["安全沙箱红线"]
    SEC --> SC1["严禁 eval(expr) 防止 os.system / open 文件攻击"]
    SEC --> SC2["连乘方 ** 也封杀, 防止 9**9**9 吃爆内存死机"]
```

---

## 二、逐秒演练 + 5 个数字看穿「AI Agent 接力」与「FSM 语法掩码」

### 1. 大模型没长手脚，怎么调计算器的？看 `算 15*3` 四步接力表！
| 步序 | 谁在干活？ | 发生了什么（上下文实时变化） | 本段在 SFT 训练时算不算 Loss？ |
|---:|---|---|---|
| 0 | 用户输入 | `<user>算 15*3<assistant>` | ❌ **`-100` 屏蔽** |
| 1 | **模型吐暗号** | 接着生成 **`<tool>15*3</tool>`** | ✅ **算 Loss（教模型写对算式！）** |
| 2 | **外围程序急刹车 + CPU 算** | 抓到 `</tool>` 立刻暂停；AST 沙箱 1 微秒算出 `45`，**程序强行塞入 `<result>45</result>`** | ❌ **`-100` 屏蔽** *(绝不逼模型心算背答案！)* |
| 3 | **模型醒来抄结果** | 读到 `<result>45</result>`，续写 **`<answer>45</answer><eos>`** | ✅ **算 Loss（教模型读结果收尾！）** |

### 2. FSM 语法掩码怎么做到“100% 绝不写错格式”？拿 5 个 Logit 数字一秒看穿！
假设模型刚吐完 `<tool>`（此时状态 = `IN_TOOL_FIRST`，规定**必须先吐 1 个数字或符号，连 `</tool>` 都不许吐以防空调用**！）：
* **未加掩码的模型原始打分 `Logits`**：`["的": +8.0, "</tool>": +5.0, "1": +3.2, "5": +1.1, "*": -0.5]`
  * 如果自由解码，模型一抽风选了最高分 `"的"` 或 `"</tool>"`，下游工具解析器当场崩溃！
* **套上 `apply_grammar_mask`（把不在白名单的词全刷成 `-∞`）**：
  * 新 `Logits` = `["的": -∞, "</tool>": -∞, "1": +3.2, "5": +1.1, "*": -0.5]`；
  * 过 Softmax，$e^{-\infty} = 0$ —— 非法字符概率严格为 **`0.0%`**，合法数字 **`"1"`** 100% 胜出！

### 3. V100 真实验收成绩（报告 `out/l3_16_tool_constrained_report.json`）
* **红队安全拦截**：正确算出 `17*23+9 = 400`，并 **100% 拦截** `__import__('os').system(...)`、`9**9**9` 内存炸弹、`1/0`、`open('/etc/passwd')`；
* **20 道从未见过的乘法题实测**：FSM 语法合法率 **`100.0%`**、最终答案精确命中 **`100.0%`**，实拍完整轨迹：`<tool>15*3</tool><result>45</result><answer>45</answer>`！

---

## 三、完整纯函数安全沙箱 + FSM 约束解码实现（`zero2hero/l3_tool_constrained.py` 核心骨架，0 `class`）

```python
import ast
import operator
import torch

_SAFE_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
}
_SAFE_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_eval_arithmetic(expr, max_nodes=32):
    """基于 Python AST 白名单的纯函数安全求值器（严禁 eval/exec 与 ** 乘方 DoS）。"""
    tree = ast.parse(expr.strip(), mode="eval")
    if sum(1 for _ in ast.walk(tree)) > int(max_nodes):
        raise ValueError("Expression too complex")

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY:
            return _SAFE_UNARY[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and abs(right) < 1e-12:
                raise ZeroDivisionError("division by zero")
            return _SAFE_BINOPS[type(node.op)](left, right)
        raise ValueError("Disallowed AST node: %s" % type(node).__name__)

    val = _eval(tree)
    return str(int(val)) if float(val).is_integer() else ("%.4f" % val).rstrip("0").rstrip(".")


def fsm_next_state_and_allowed(state, emitted_id, sp_ids, expr_ids, ans_ids):
    """有限状态机（FSM）：按当前状态与刚吐出的 Token，返回 (新状态, 下一步合法 Token 列表)。"""
    t_open, t_close = sp_ids["<tool>"], sp_ids["</tool>"]
    a_open, a_close, eos_id = sp_ids["<answer>"], sp_ids["</answer>"], sp_ids["<eos>"]
    if state == "START":
        return ("IN_TOOL_FIRST", expr_ids) if emitted_id == t_open else ("START", [t_open])
    if state == "IN_TOOL_FIRST":
        return "IN_TOOL_BODY", expr_ids + [t_close]      # 至少吐 1 个算式字符才放行 </tool>
    if state == "IN_TOOL_BODY":
        return ("WAIT_RESULT", []) if emitted_id == t_close else ("IN_TOOL_BODY", expr_ids + [t_close])
    if state == "AFTER_RESULT":
        return ("IN_ANS_FIRST", ans_ids) if emitted_id == a_open else ("AFTER_RESULT", [a_open])
    if state == "IN_ANS_FIRST":
        return "IN_ANS_BODY", ans_ids + [a_close]
    if state == "IN_ANS_BODY":
        return ("EXPECT_EOS", [eos_id]) if emitted_id == a_close else ("IN_ANS_BODY", ans_ids + [a_close])
    return "DONE", []


def apply_grammar_mask(logits_1d, allowed_ids):
    """把全部语法非法 Token 强置 -inf，结构性杜绝格式崩溃。"""
    masked = torch.full_like(logits_1d, float("-inf"))
    idx = torch.tensor(allowed_ids, dtype=torch.long, device=logits_1d.device)
    masked[idx] = logits_1d[idx]
    return masked
```

---

## 四、常见踩坑与排雷表

| 常见问题 | 根因 | 修复手段 |
|---|---|---|
| 模型刚吐 `<tool>` 紧接着就吐 `</tool>`（空调用） | FSM 没区分 `IN_TOOL_FIRST` 和 `IN_TOOL_BODY` | 强制至少生成 1 个合法字符后，才把 `</tool>` 加入白名单 |
| 直接拿 `eval(expr)` 当计算器 | 恶意输入 `__import__('os').system(...)` 秒攻破服务器 | 永远用 `ast.parse` 白名单求值器 + 节点上限保护 |
| 模型在 `<tool>` 里无限吐数字不闭合 | 未限制单段最大 Token 长度 | 到达长度上限前 1 步，强制把允许集合收窄为 `[</tool>]` 闭合 |
| 忘了把 `<result>...</result>` 设成 `-100` | 模型被迫死背心算结果，退回幻觉老路 | 所有外部输入（`<user>` 与 `<result>`）一律设 `-100` |

---

## 五、本课自测题
1. **安全题**：为什么 `safe_eval_arithmetic` 连乘方 `**`（`ast.Pow`）都不放进白名单？
   - *参考要点*：`9 ** 9 ** 9` 会瞬间吃光全部 CPU 与内存造成拒绝服务（DoS）死机。
2. **训练题**：完整轨迹 `<user>Q<assistant><tool>E</tool><result>R</result><answer>A</answer><eos>` 中，哪两段算 Loss、哪两段必须设 `-100`？
   - *参考要点*：模型动作 `<tool>E</tool>` 与 `<answer>A</answer><eos>` 算 Loss；外部输入 `<user>Q<assistant>` 与 `<result>R</result>` 必设 `-100`。
3. **排错题**：约束解码时如果某个状态忘了放行任何合法 Token（`allowed_ids = []`），Softmax 会出什么错？
   - *参考要点*：所有 Token 全变 `-inf`，Softmax 算 `0/0` 直接吐 **`NaN`**！因此 FSM 状态表必须覆盖全状态并保证允许集合非空。
