# 第 17 课 · 零黑盒手写偏好对齐 DPO（好坏对比与 KL 约束）

> **所属阶段**：L4 · 强化学习对齐（DPO / GRPO / RLVR）与防作弊反事实检验
> **课堂学习笔记（Q&A）**：[17_qa.md](../qa/17_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 彻底看懂为什么 SFT 教不会「该拒绝什么」，以及 DPO 如何用一句闭式损失消掉独立的 Reward Model；② 写出零黑盒纯函数 DPO 核心闭环（含 Reference 离线预计算省一半显存 + SHA-256 冻结校验）；③ 识破并修复 DPO 最著名的两大暗坑——「好坏概率同降」与 `beta` 失调。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Alignment（偏好对齐）** | 在会答题的基础上，进一步教模型分辨“哪种回答人类更喜欢、哪种啰嗦/有害回答该拒绝” |
| **DPO（直接偏好优化）** | Direct Preference Optimization：喂给模型成对的 `(好回答 Chosen, 差回答 Rejected)` 直接拉开概率差距，省掉单独奖励模型 |
| **Reference Model (`π_ref`)** | 开训前深拷贝一份永久冻结的 SFT 权重当「木桩」，用来衡量新策略相对老底座进步或偏移了多少 |
| **KL 约束 & `beta`** | `beta` 像拴在木桩上的橡皮绳松紧度：过小易跑偏胡说，过大被绑死学不动（典型起点 `0.1`） |
| **NLL 防塌缩锚点** | 防止 DPO 走歪门邪道把好坏回答概率一起压低，额外加一点好回答常规交叉熵把好回答概率托住 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C17["第17课: 零黑盒手写 DPO"]

    C17 --> WHY["为什么 SFT 还不够"]
    WHY --> W1["SFT 只给正面范例, 从不显式压低坏回答概率"]
    WHY --> W2["成对偏好数据: (Prompt, Chosen 好回答, Rejected 差回答)"]

    C17 --> MATH["DPO 闭式核心公式"]
    MATH --> M1["冻结 SFT 底座作为参考模型 pi_ref"]
    MATH --> M2["隐式奖励: beta * (log pi_theta - log pi_ref)"]
    MATH --> M3["配分函数 Z(x) 在作差时精准抵消"]
    MATH --> M4["Loss = -log sigmoid(beta * (delta_w - delta_l))"]

    C17 --> ENG["工程降本与安全护栏"]
    ENG --> E1["Reference 离线预计算 ref_w / ref_l -> 省 50% 模型显存"]
    ENG --> E2["SHA-256 指纹断言: 确保参考权重全程 0 变动"]
    ENG --> E3["只对回答区算对数概率, Prompt 与 PAD 严格掩码 -100"]

    C17 --> PIT["两大必避暗坑"]
    PIT --> P1["病态解: 好坏回答概率一起暴跌, 仅差值变大 -> 加 NLL 锚定"]
    PIT --> P2["beta 过小漂移乱说 / 过大被锁死训不动 -> 0.1 起步消融"]
```

---

## 二、直观理解与手算一步：为什么 DPO 能省掉奖励模型？

在经典 RLHF（PPO）里，你需要同时维护 **4 个模型**（策略、参考、奖励模型、价值 Critic），不仅显存爆炸，还极易训练崩盘。**DPO（Direct Preference Optimization）** 做了一次漂亮的数学化简：

1. 在带 KL 约束的强化学习目标 $\max_\pi \mathbb{E}[r(x,y)] - \beta\, D_{\mathrm{KL}}(\pi \,\|\, \pi_{\mathrm{ref}})$ 下，最优策略与隐式奖励存在闭式换算：
   $$r^*(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)} + \beta \log Z(x)$$
2. 把 $r^*$ 代入 Bradley-Terry 胜率模型 $P(y_w \succ y_l \mid x) = \sigma(r^*(x, y_w) - r^*(x, y_l))$ 时，**最难算的归一化常数 $\beta \log Z(x)$ 在相减瞬间完美抵消**！只剩：
   $$\Delta_w = \log \pi_\theta(y_w \mid x) - \log \pi_{\mathrm{ref}}(y_w \mid x), \quad \Delta_l = \log \pi_\theta(y_l \mid x) - \log \pi_{\mathrm{ref}}(y_l \mid x)$$
   $$\mathcal{L}_{\mathrm{DPO}} = -\log \sigma\!\Big(\beta \cdot (\Delta_w - \Delta_l)\Big)$$

### 手算一步，立刻看穿梯度与暗坑
设参考模型已给出 `ref_w = -10.0`、`ref_l = -10.0`，取 `beta = 0.1`：
- **第 0 步（刚从 SFT 复制权重）**：`pol_w = -10.0`、`pol_l = -10.0` → $\Delta_w = 0, \Delta_l = 0$ → `margin = 0`，$\mathcal{L} = -\log \sigma(0) = \ln 2 \approx 0.6931$。
- **理想演进**：`pol_w` 升至 `-8.0`（$\Delta_w = +2.0$），`pol_l` 降至 `-14.0`（$\Delta_l = -4.0$）→ `margin = 0.1 * (2.0 - (-4.0)) = +0.6` → $\mathcal{L} \approx 0.4375$，且反向梯度权重 $\sigma(-\text{margin}) \approx 0.354$（**答错越惨、margin 越负的样本，梯度权重越大**！）。
- **致命病态解（必考！）**：如果模型偷懒把 `pol_w` 压到 `-12.0`（$\Delta_w = -2.0$），把 `pol_l` 压到 `-18.0`（$\Delta_l = -8.0$）——算一下 `margin` 仍然是 `0.1 * (-2.0 - (-8.0)) = +0.6`，Loss 一样漂亮下降，**但好回答本身的生成概率其实暴跌了 $e^{-2}$ 倍**！这就是为什么必须盯死 `delta_w` 日志。

---

## 三、完整纯函数 DPO 实现（`zero2hero/l4_dpo.py`，0 `class`）

下面的纯函数模块包含四大核心能力：① 冻结参考权重 SHA-256 防篡改指纹；② 带因果错位（shift-by-1）的回答区对数概率计算；③ 离线预计算参考概率（训练时可直接释放 `ref_params` 省一半显存）；④ 带可选 NLL 防塌缩锚点的 DPO 损失函数。

```python
import hashlib
import torch
import torch.nn.functional as F


def params_sha256(params):
    """计算参数字典的确定性 SHA-256 指纹，用于验证 Reference 模型严格冻结。"""
    h = hashlib.sha256()
    for name in sorted(params.keys()):
        arr = params[name].detach().to("cpu", dtype=torch.float32).contiguous().numpy()
        h.update(name.encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def clone_frozen_params(params):
    """深拷贝一份彻底脱离计算图的参考权重，防止原地更新误伤 pi_ref。"""
    return {k: v.detach().clone().requires_grad_(False) for k, v in params.items()}


def seq_response_logprob(logits, labels, length_norm=False):
    """计算回答区对数概率之和；显式做因果错位对齐，Prompt 与 PAD 必须标为 -100。"""
    # logits: [B, T, V], labels: [B, T] -> 第 t 位预测第 t+1 个 Token
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    log_p = F.log_softmax(shift_logits, dim=-1)
    valid = shift_labels != -100
    safe_lbl = shift_labels.clamp_min(0)
    tok_lp = log_p.gather(-1, safe_lbl.unsqueeze(-1)).squeeze(-1) * valid
    tok_cnt = valid.sum(dim=-1).clamp_min(1.0)
    seq_lp = tok_lp.sum(dim=-1)
    return (seq_lp / tok_cnt, tok_cnt) if length_norm else (seq_lp, tok_cnt)


def precompute_ref_logprobs(ref_params, forward_fn, batches, length_norm=False):
    """训练前一次性离线缓存 (ref_w, ref_l)，训练主循环即可卸载 ref_params 省 50% 显存。"""
    fp_before = params_sha256(ref_params)
    cache = []
    with torch.no_grad():
        for batch in batches:
            logits_w = forward_fn(ref_params, batch["x_w"])
            logits_l = forward_fn(ref_params, batch["x_l"])
            ref_w, _ = seq_response_logprob(logits_w, batch["y_w"], length_norm=length_norm)
            ref_l, _ = seq_response_logprob(logits_l, batch["y_l"], length_norm=length_norm)
            cache.append({"ref_w": ref_w.detach(), "ref_l": ref_l.detach()})
    if params_sha256(ref_params) != fp_before:
        raise RuntimeError("Reference params mutated during precomputation!")
    return cache, fp_before


def dpo_step_loss(pol_w, pol_l, ref_w, ref_l, beta=0.1, nll_weight=0.0, win_tok_cnt=None):
    """纯函数 DPO 损失 + 可选好回答 NLL 锚定 + 核心健康度指标。"""
    delta_w = pol_w - ref_w
    delta_l = pol_l - ref_l
    margin = float(beta) * (delta_w - delta_l)
    loss_dpo = -F.logsigmoid(margin).mean()

    loss_nll = torch.zeros((), dtype=pol_w.dtype, device=pol_w.device)
    if float(nll_weight) > 0.0:
        denom = win_tok_cnt.clamp_min(1.0) if win_tok_cnt is not None else 1.0
        loss_nll = -(pol_w / denom).mean()

    total_loss = loss_dpo + float(nll_weight) * loss_nll
    metrics = {
        "loss_dpo": float(loss_dpo.detach()),
        "loss_nll": float(loss_nll.detach()),
        "dpo_win_acc": float((margin > 0.0).float().mean().detach()),
        "reward_margin": float(margin.mean().detach()),
        "delta_w_mean": float(delta_w.mean().detach()),
        "delta_l_mean": float(delta_l.mean().detach()),
    }
    return total_loss, metrics
```

---

## 四、`beta` 消融实验与健康日志诊断表

在同等数据、同等步数（如 `lr = 5e-6`, `1~2 epochs`）下做 3 组对照，观察 4 个必盯指标：

| `beta` 配置 | 物理含义 | 典型日志现象 | 风险与适用场景 |
|---|---|---|---|
| `0.01`（过小） | 几乎放开 KL 缰绳 | `reward_margin` 迅速飙升，`delta_w` 常变大负值 | 容易偏离底座语言分布，出现胡言乱语或复读 |
| `0.1`（推荐起点） | 温和拉开好坏差距 | `dpo_win_acc` 稳步升至 `0.75~0.90`，`delta_w >= -0.3` | 绝大多数 SFT 底座默认黄金甜点区 |
| `0.5`（过大） | 死死绑在 `pi_ref` 上 | `margin` 几乎不动，未见偏好胜率提升微弱 | 仅适用于高风险底座微调（不允许语气明显偏移） |

> **一句话训练守则**：DPO 的学习率通常要比 SFT 再小 **5~10 倍**（例如 SFT 用 `3e-5`，DPO 用 `3e-6 ~ 5e-6`），且 **1~2 个 Epoch 就应立刻在未见偏好验证集早停**，多训极易过拟合导致语言退化。

---

## 五、常见踩坑与排雷表

| 常见坑 | 表现症状 | 根因与修复方案 |
|---|---|---|
| 忘记 `logits[:, :-1]` 错位 | `dpo_win_acc` 几步内冲到 `1.0`，实际生成完全崩坏 | 第 `t` 位输出预测的是 `t+1` 号词；不移位就成了自己预测自己 |
| `ref_params = pol_params` 浅拷贝 | `delta_w` 和 `delta_l` 永远等于 `0.0`，Loss 卡死在 `0.6931` | 两者指向同一份张量内存；必须用 `clone_frozen_params` + `params_sha256` 校验 |
| 好坏回答概率同步暴跌 | `margin` 越来越大，但模型开始输出乱码或极短敷衍句 | 监控 `delta_w_mean`；一旦持续低于 `-1.0`，调小学习率并开启 `nll_weight=0.05~0.1` |
| 偏好对长度严重失衡 | 模型学会把所有回答都变极短（或变啰嗦）来赚高概率 | 未归一化的序列对数概率和天然偏爱短句；构造长度接近的 `(y_w, y_l)` 或对比 `length_norm=True` |
| Prompt 区未设为 `-100` | 不同 Padding 长度或开启 `length_norm` 时指标剧烈抖动 | 务必复用第 13 课的 Loss Masking 逻辑，只让回答区（含 `<eos>`）参与累加 |

---

## 六、本课自测题

1. **数学题**：DPO 推导过程中，最难计算的归一化常数（配分函数）$Z(x)$ 去哪儿了？
   - *参考要点*：$Z(x)$ 只依赖于提问 $x$ 而与具体回答 $y$ 无关；在 Bradley-Terry 模型计算同一提问下 $r^*(x, y_w) - r^*(x, y_l)$ 时，正负两项 $\beta \log Z(x)$ 精确相消。
2. **排雷题**：如果你的 DPO 训练面板显示 `dpo_win_acc = 0.96`、`reward_margin = +3.5`，能直接宣布对齐成功吗？还要检查哪两个指标？
   - *参考要点*：不能！必须同时检查 ① `delta_w_mean` 是否跌成大幅负数（排除“好坏同降”病态解）；② 未见验证集上的真实偏好胜率与通用语言 PPL / 人工抽样质量是否退化。
3. **工程题**：为什么离线预计算 `precompute_ref_logprobs` 必须严格保证训练数据顺序、Tokenizer 与 `length_norm` 设置完全一致？
   - *参考要点*：因为缓存张量 `ref_w / ref_l` 与批次样本一一对应，若后续打乱数据未同步携带缓存 ID，或在线/离线 `length_norm` 标度不同，`pol_w - ref_w` 会变成毫无意义的错配噪声。
