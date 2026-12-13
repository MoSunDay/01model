# 第 16 课 · 结构化输出与工具调用微调（控制 Token + 约束解码 + 安全沙箱）

> **所属阶段**：L3 · 监督微调（SFT）与高效微调（LoRA）（本阶段收官课）
> **课堂学习笔记（Q&A）**：[16_qa.md](../qa/16_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 彻底学会现代 AI Agent 的「生成 → 暂停 → 执行工具 → 注入结果 → 续写」完整状态机；② 写出 **100% 保证合法输出**的有限状态机（FSM）Logit 语法掩码器；③ 掌握安全 AST 沙箱求值（严禁裸 `eval`）与屏蔽工具返回区 Loss 的关键微调细节。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Control Token（控制符）** | 专门划分的原子标签 `<tool>`、`</tool>`、`<result>`、`</result>`，充当模型和外部程序沟通的暗号 |
| **Pause-Execute-Resume 循环** | 现代 AI Agent 核心状态机：模型吐出工具指令 → 引擎暂停生成 → 本地算完贴回 `<result>` → 模型继续作答 |
| **FSM（有限状态机）** | Finite State Machine：用清晰状态跳转表规定“此时此刻只能输出哪些合法字符”，杜绝拼错标签或空调用 |
| **Constrained Decoding（约束解码）** | 推理每步把 FSM 判定为非法的全部 Token 打分强置 `-∞`（概率 = 0），数学级保证 **100% 语法合法** |
| **AST Sandbox（语法树沙箱）** | 绝不对模型输出调用危险的 `eval()`，改用 Python 抽象语法树白名单仅放行安全加减乘除，防注入与死循环 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C16["第16课: 工具调用与约束解码"]

    C16 --> TOK["控制 Token 契约"]
    TOK --> TK1["6个原子符: TOOL / END_TOOL / RESULT / END_RESULT / ANS / END_ANS"]
    TOK --> TK2["SFT Loss Masking: 必须把 RESULT 区间也设为 -100!"]
    TOK --> TK3["原因: 外部工具输出不是模型猜的, 强行监督反而诱发瞎算"]

    C16 --> LOOP["Pause-Execute-Resume Agent 循环"]
    LOOP --> LP1["阶段1: 模型生成 TOOL + 算式/查询 + END_TOOL"]
    LOOP --> LP2["阶段2: 引擎捕获 END_TOOL 立即暂停生成"]
    LOOP --> LP3["阶段3: 本地沙箱安全执行 -> 拼入 RESULT + 值 + END_RESULT"]
    LOOP --> LP4["阶段4: 模型读取结果, 续写 ANS + 最终答案 + END_ANS + EOS"]

    C16 --> FSM["FSM 有限状态语法掩码 (100% 合法)"]
    FSM --> FS1["每步推理按当前状态查表 allowed_ids"]
    FSM --> FS2["所有非法 Token logit 强置 -inf (Softmax 概率=0)"]
    FSM --> FS3["数学级保证: 0 语法崩溃 / 0 编造不存在工具名"]

    C16 --> SEC["安全沙箱红线"]
    SEC --> SC1["严禁 eval(expr) 防止任意代码执行漏洞"]
    SEC --> SC2["Python ast 白名单求值: 仅放行加减乘除与有限数值"]
```

---

## 二、为什么「小模型 + 工具 + 约束解码」能打败大得多的纯文本模型？

纯语言模型靠浮点权重做 `1847 * 936 = ?` 极易算错个位数，因为多位数进位不是模糊统计任务，而是**精确符号计算**。但只要给 5M 小模型装上 3 个零件：
1. **原子控制符**：让模型学会把不会硬算的子问题甩给 `<tool>1847 * 936</tool>`；
2. **外部精确沙箱**：CPU 1 微秒算出精准答案并把 `<result>1728792</result>` 贴回上下文；
3. **FSM 语法掩码**：推理时把所有非法字符的 logit 置为 `-inf`，彻底消除“少写一个闭合标签”或“拼错函数名”的解析失败！

---

## 三、完整纯函数安全沙箱 + FSM 约束解码实现（`zero2hero/l3_tool_constrained.py`，0 `class`）

```python
import ast
import operator
import torch

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_SAFE_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_eval_arithmetic(expr, max_nodes=32):
    """基于 Python AST 白名单的纯函数安全求值器（严禁 eval/exec，防注入与拒绝服务）。"""
    tree = ast.parse(expr.strip(), mode="eval")
    if sum(1 for _ in ast.walk(tree)) > int(max_nodes):
        raise ValueError("Expression too complex")

    def _eval_node(node):
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY:
            return _SAFE_UNARY[type(node.op)](_eval_node(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            left, right = _eval_node(node.left), _eval_node(node.right)
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and abs(right) < 1e-12:
                raise ZeroDivisionError("division by zero")
            return _SAFE_BINOPS[type(node.op)](left, right)
        raise ValueError("Disallowed AST node: %s" % type(node).__name__)

    val = _eval_node(tree)
    return str(int(val)) if float(val).is_integer() else ("%.4f" % val).rstrip("0").rstrip(".")


def fsm_next_state_and_allowed(state, emitted_id, sp_ids, expr_ids, ans_ids):
    """有限状态机（FSM）：根据当前状态与刚吐出的 Token，返回 (新状态, 下一步合法 Token 集合)。"""
    t_open, t_close = sp_ids["<tool>"], sp_ids["</tool>"]
    a_open, a_close = sp_ids["<answer>"], sp_ids["</answer>"]
    eos_id = sp_ids["<eos>"]

    if state == "START":
        if emitted_id == t_open:
            return "IN_TOOL_FIRST", expr_ids
        if emitted_id == a_open:
            return "IN_ANS_FIRST", ans_ids
        return "START", [t_open, a_open]

    if state == "IN_TOOL_FIRST":
        # 至少生成 1 个算式字符后才允许闭合 </tool>（防空工具调用！）
        return "IN_TOOL_BODY", expr_ids + [t_close]

    if state == "IN_TOOL_BODY":
        if emitted_id == t_close:
            return "WAIT_TOOL_RESULT", []  # 交由外部沙箱执行并注入 <result>...</result>
        return "IN_TOOL_BODY", expr_ids + [t_close]

    if state == "AFTER_RESULT":
        if emitted_id == a_open:
            return "IN_ANS_FIRST", ans_ids
        return "AFTER_RESULT", [a_open]

    if state == "IN_ANS_FIRST":
        return "IN_ANS_BODY", ans_ids + [a_close]

    if state == "IN_ANS_BODY":
        if emitted_id == a_close:
            return "EXPECT_EOS", [eos_id]
        return "IN_ANS_BODY", ans_ids + [a_close]

    return "DONE", []


def apply_grammar_mask(logits_1d, allowed_ids):
    """将全部语法非法 Token 强制设为 -inf，结构性杜绝语法违规。"""
    masked = torch.full_like(logits_1d, float("-inf"))
    idx = torch.tensor(allowed_ids, dtype=torch.long, device=logits_1d.device)
    masked[idx] = logits_1d[idx]
    return masked
```

---

## 四、工具轨迹的 SFT Loss Masking 精确示例

假设完整训练轨迹是：
`<user>17*23+9等于几<assistant><tool>17*23+9</tool><result>400</result><answer>400</answer><eos>`

- **被屏蔽（`-100`）的区域**：`<user>17*23+9等于几` **以及** **`<result>400</result>`**；
- **参与算 Loss 的区域**：`<tool>17*23+9</tool>` **以及** **`<answer>400</answer><eos>`**！
- **如果忘了屏蔽 `<result>400</result>` 会怎样？**模型会被迫去背 `17*23+9` 的结果 `400`，不仅白白浪费容量，还可能学会**不调工具直接瞎猜结果**！

---

## 五、常见踩坑与排雷表

| 常见问题 | 根因 | 修复手段 |
|---|---|---|
| 模型刚吐出 `<tool>` 紧接着就吐 `</tool>`（空调用） | FSM 没有区分 `IN_TOOL_FIRST` 和 `IN_TOOL_BODY` | 强制至少生成 1 个合法字符后，才把 `</tool>` 加入 `allowed_ids` |
| 用了 `eval(expr)` 做计算器沙箱 | 用户恶意输入 `__import__('os').system('rm -rf /')` 直接沦陷 | 永远用 `ast.parse` 白名单求值器 + 节点数/指数上限保护 |
| 约束解码时模型在 `<tool>` 里无限生成数字不闭合 | 未设置单段最大 Token 预算 `max_tool_tokens` | 到达段预算上限前 1 步，强制把 `allowed_ids` 收窄为 `[</tool>]` 优雅闭合 |
| 约束解码后准确率反而不如自由解码 | 训练时根本没用相同的控制符格式做 SFT，推理强行掩码逼它乱选 | 约束解码只是**防格式越界的护栏**，前提必须是 SFT 阶段用完全一致的语法契约训过 |

---

## 六、本课自测题
1. **安全题**：为什么在 `safe_eval_arithmetic` 中甚至没有把乘方 `ast.Pow`（`**`）放进白名单？
   - *参考要点*：攻击者或失控模型写出 `9 ** 9 ** 9` 会瞬间吃光全部 CPU 与内存造成拒绝服务（DoS）；若要支持乘方必须显式限制底数与指数范围。
2. **训练题**：多步工具调用轨迹中，哪些区间应当计算 Loss、哪些区间必须设为 `-100`？
   - *参考要点*：所有模型自己发出的动作（`<tool>...</tool>`、`<answer>...</answer><eos>`）算 Loss；所有外部输入（`<user>...`、`<result>...</result>`）一律设 `-100`。
3. **进阶联想**：我们在这里用 FSM 约束模型只输出合法工具与算式；如果把允许集合换成「当前知识库里真实活跃的规则 ID 指针」，就自然演化成了 DynaReason 里的 **零幻觉 `<kb_cite>` 可验证推理轨迹头**！
