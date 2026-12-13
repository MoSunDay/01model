# 第四课（L3）· 监督微调（SFT）、手写 LoRA 与工具调用（TODO #13 – #16）

> **本课目标**：把 L2 预训练出来的“续写机”改造成听得懂指令、守格式、能安全调用工具的助手；同时亲手完成**“硬灌未知知识诱发幻觉”警示实验**与**零黑盒手写 LoRA 低秩微调**。

---

## 一、本课知识思维导图

```mermaid
flowchart LR
    L3["L3 SFT、LoRA 与结构化工具"]

    L3 --> T13["#13 指令模板与 Loss Masking"]
    T13 --> T13a["角色模板: USER...ASSISTANT...EOS"]
    T13 --> T13b["Prompt 区 label = -100 屏蔽 Loss"]
    T13 --> T13c["Response + EOS 保留监督 (防停不下来)"]
    T13 --> T13d["多轮对话逐轮只算助手回复区"]

    L3 --> T14["#14 全参 SFT 与幻觉警示"]
    T14 --> T14a["小LR (预训练1/5~1/10) + 少量Epoch防遗忘"]
    T14 --> T14b["对照A: 激活格式 + 教会未知题拒答"]
    T14 --> T14c["对照B: 硬灌底座从未见过的虚构事实"]
    T14 --> T14d["结论: SFT是激活格式, 硬灌必飙升幻觉"]

    L3 --> T15["#15 零黑盒手写 LoRA"]
    T15 --> T15a["W_eff = W_frozen + (alpha/r) * B @ A"]
    T15 --> T15b["A~N(0,sigma), B=0 -> 起步零扰动等价"]
    T15 --> T15c["显存暴降: 只给 <5% 参数存梯度与AdamW态"]
    T15 --> T15d["部署前无损 Merge: W_merged = W + scale*B@A"]

    L3 --> T16["#16 结构化工具调用与约束解码"]
    T16 --> T16a["控制Token: TOOL / RESULT / ANSWER"]
    T16 --> T16b["有限状态机 FSM 动态掩码非法 Token=-inf"]
    T16 --> T16c["AST 安全求值沙箱 (严禁裸 eval)"]
    T16 --> T16d["端到端: 100% 语法合法 + 精确工具计算"]
```

---

## 二、TODO #13 · 指令模板与 Loss Masking 实现细节

### 1. 为什么不能对整个序列算 Loss？
假设样本是 `<user>计算 17 + 25</user><assistant>42<eos>`：
- 如果不掩码，模型花一半梯度去学“如何预测用户的提问”，容易出现**学着复读用户问题**或回答跑偏；
- **正确做法（`ignore_index = -100`）**：将 `<user>...</user><assistant>` 对应位置的目标 label 全部设为 `-100`，**只对回答内容和末尾 `<eos>` 计算交叉熵**。

### 2. 纯函数精确构造细节（极易写错的 1-bit 偏移陷阱！）
```python
def encode_sft_example(prompt_ids, response_ids, eos_id, max_len):
    # 完整序列: [prompt..., response..., eos]
    full = (list(prompt_ids) + list(response_ids) + [eos_id])[:max_len]
    # Next-Token 预测对齐: inputs[i] 预测 labels[i] = full[i + 1]
    inputs = full[:-1]
    labels = full[1:]
    # 注意关键边界：最后一个 prompt token 要负责预测第 1 个 response token！
    # 因此屏蔽长度是 len(prompt_ids) - 1，而不是 len(prompt_ids)！
    mask_until = max(0, min(len(prompt_ids) - 1, len(labels)))
    masked_labels = ([-100] * mask_until) + labels[mask_until:]
    return inputs, masked_labels
```
- **致命坑 1（偏移差 1 位）**：如果误把前 `len(prompt_ids)` 个 label 都设为 `-100`，模型就永远学不到“看到 `<assistant>` 后该如何吐出回答的第 1 个字”！
- **致命坑 2（忘记监督 `<eos>`）**：如果截断或掩码不小心把 `<eos>` 吞了，推理时模型就会变成永动机一直说到 `max_new_tokens` 才强停。
- **多轮对话扩展**：逐轮拼接，仅对每轮 `<assistant>` 之后的回复及 `<eos>` 保留真实 ID，其余轮次的用户输入全部填 `-100`。

---

## 三、TODO #14 · 全参 SFT 与「硬灌知识诱发幻觉」警示实验

### 1. 全参 SFT 超参铁律
- **学习率**：通常是预训练峰值学习率的 **`1/5 ~ 1/10`**（如 `1e-4 ~ 3e-4`），过大会冲毁预训练阶段辛苦学到的语言分布（灾难性遗忘）；
- **轮数（Epochs）**：高质量指令数据一般 **2~3 epochs** 足够；盲目训 10+ epochs 极易过拟合模板、丢失泛化。

### 2. 「SFT 诱发幻觉」受控对比实验设计（核心认知课）
从同一 L2 预训练底座出发，切出 3 组评测探针：**P1 底座已知事实**、**P2 底座从未见过的真实/虚构事实（应拒答）**、**P3 同格式新问法**，对比两组 SFT：
- **健康组（能力激活 + 拒答校准）**：SFT 数据只教输出格式、推理组织方式，并对底座不知道的随机新事实标为“我不知道 / 信息不足”；
- **反面组（硬灌知识）**：强行在 SFT 里塞入 200 条底座预训练从未见过的“人名→随机生日/编号”并强迫全部直接作答；
- **实测规律**：反面组虽然背住了训练集里的 200 条，但在**未见的 P2 未知事实探针**上，拒答率暴跌、**自信胡编乱造（幻觉率）大幅飙升**——因为硬灌 SFT 教会了模型一条有害先验：“不管知不知道，先瞎猜一个像模像样的答案再说”！

---

## 四、TODO #15 · 零黑盒手写 LoRA 低秩适配器实现细节

### 1. 数学本质与为什么几乎不占额外显存
对于线性层原始冻结权重 $W_0 \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$，LoRA 冻结 $W_0$（`requires_grad=False`，**省掉 100% 主权重的梯度 + AdamW 的 `m` 和 `v`**），只旁挂两个极瘦矩阵：
$$A \in \mathbb{R}^{D_{\text{in}} \times r}, \quad B \in \mathbb{R}^{r \times D_{\text{out}}}, \quad r \ll \min(D_{\text{in}}, D_{\text{out}})$$
$$y = x W_0 + \frac{\alpha}{r} (x A) B$$

### 2. 纯函数初始化、前向与无损 Merge 骨架
```python
def init_lora_pair(in_dim, out_dim, rank, device):
    # A 用 Kaiming/小高斯随机初始化；B 严格全 0 初始化 -> 第 0 步输出绝对等于原始冻结底座！
    a = (torch.randn(in_dim, rank, device=device) * (1.0 / (in_dim ** 0.5))).requires_grad_(True)
    b = torch.zeros(rank, out_dim, device=device, requires_grad=True)
    return {"A": a, "B": b}

def linear_with_lora(x, w_frozen, lora_pair, alpha):
    scale = float(alpha) / float(lora_pair["A"].shape[1])
    # 关键：先算 (x @ A) 再 @ B，计算量 O(B*T*r*(Din+Dout))，绝不要先显式乘出大矩阵 A @ B！
    return (x @ w_frozen) + ((x @ lora_pair["A"]) @ lora_pair["B"]) * scale

def merge_lora_weight(w_frozen, lora_pair, alpha):
    # 推理部署前一键无损合并，上线后 0 额外推理延迟！
    scale = float(alpha) / float(lora_pair["A"].shape[1])
    return (w_frozen + (lora_pair["A"] @ lora_pair["B"]) * scale).detach()
```
- **哪些层最值得加 LoRA？**实践表明同时覆盖 Attention（`Q/K/V/O`）与 FFN（`gate/up/down`）效果最稳；通常取 `r = 8`、`α = 16`（`scale = 2.0`），学习率可比全参 SFT 高 **3~5×**。
- **强制不变量校验**：训练结束后用 `core_parameter_sha256` 校验所有冻结基座张量逐字节未变，且合并前后前向输出误差 `< 1e-5`。

---

## 五、TODO #16 · 结构化工具调用与约束解码实现细节

### 1. 控制 Token 契约与 Agent 单轮闭环
在词表末尾注册 6 个原子控制 Token（不可被 BPE 拆碎）：`<tool>`、`</tool>`、`<result>`、`</result>`、`<answer>`、`</answer>`：
```
模型生成: <tool>calc(17 * 23 + 9)</tool>
  ──► 引擎检测到 </tool> 立即暂停生成
  ──► 本地安全 AST 沙箱求值 (仅允许 + - * / // % 整数/浮点，严禁 Python eval!)
  ──► 引擎拼入外部观测: <result>400</result>
  ──► 模型继续生成: <answer>400</answer><eos>
```
- **SFT Loss Masking 关键点**：训练工具轨迹时，**必须把 `<result>...</result>` 区间也设为 `-100`**！因为工具返回结果是外部环境给的，不应强迫模型去背算术答案，而应教它“怎么发对调用 + 怎么读懂返回结果”。

### 2. 有限状态机（FSM）语法掩码约束解码
在推理每一步拿到 `logits: [V]` 后，依据当前状态 `state` 查表得到合法 Token 集合 `allowed_ids`：
```python
def apply_grammar_mask(logits, allowed_ids):
    mask = torch.full_like(logits, float("-inf"))
    mask[allowed_ids] = 0.0
    return logits + mask
```
- 状态转移：`START` → 只允许 `<tool>` 或 `<answer>`；进入 `IN_TOOL` → 只允许合法函数名/数字/运算符与 `</tool>`；进入 `IN_ANSWER` → 只允许答案字符与 `</answer>`。
- 效果：**从数学结构上保证 100.0% 语法合法、0 解析崩溃、0 编造不存在的工具名**（与 DynaReason `<kb_cite>` 约束轨迹同源）。

---

## 六、本课过关自检清单
- [ ] `encode_sft_example` 通过 1-bit 偏移与 `<eos>` 监督边界单测；
- [ ] 亲眼复现「硬灌未知知识组」在未知探针上幻觉率飙升的现象；
- [ ] 手写 LoRA 满足第 0 步零扰动（`< 1e-6`）、冻结底座 SHA-256 锁死、Merge 无损（`< 1e-5`）；
- [ ] 约束解码工具调用实现 `100%` 语法合法，安全 AST 沙箱拒绝任意代码注入。
