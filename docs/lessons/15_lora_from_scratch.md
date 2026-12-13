# 第 15 课 · 零黑盒手写 LoRA 低秩适配器微调（`4×4` 真数字 + 显存账本 + 秩消融）

> **所属阶段**：L3 · 监督微调（SFT）与高效微调（LoRA）
> **课堂学习笔记（Q&A）**：[15_qa.md](../qa/15_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 用一张真实 **`4 × 4` 数字矩阵** 亲眼看穿全参微调 vs LoRA 的具体区别与低秩假设；② 彻底算清 LoRA 省 87% 显存与 QLoRA 4-bit 省 4 倍显存的账本，分清何时选 LoRA、何时必须全参；③ 纯函数手写 `A` 随机、`B` 全零与无损合并。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **LoRA（低秩适配器）** | Low-Rank Adaptation：把庞大底座权重彻底冰封只读，只在旁边挂两根极瘦小矩阵 `A × B` 学微调补丁 |
| **Rank `r`（秩）** | 两根瘦矩阵中间的窄腰宽度（常见 `r = 4 / 8 / 16`）：`r` 越小越省钱防过拟合，越大容量越高 |
| **`B = 0` 零初始化** | `A` 随机、`B` 全零，保证第 0 步增量 `A @ B == 0` 零破坏原底座，同时第 1 步 `B` 能立刻收到非零梯度觉醒 |
| **Lossless Merge（无损合并）** | 训完直接离线算 `W_merged = W_0 + (α/r)*(A @ B)` 加回原权重，上线推理速度 0 损耗 |
| **QLoRA** | 把冰封的只读底座进一步压成 4-bit（显存再省 4 倍），前向临时解压算，让单张 24GB 显卡也能调 32B~70B 大模型 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C15["第15课: 零黑盒手写 LoRA"]

    C15 --> WHY["4x4 真数字看穿 LoRA 与显存账"]
    WHY --> W1["全参解锁16格(64份账本) vs LoRA 冰封W0只训 A(4)+B(4)=8个数"]
    WHY --> W2["砍掉主权重梯度 + AdamW m/v 两大怪兽 -> 静态显存直降 87%"]
    WHY --> W3["低秩假设: 北大博士写小红书只需拧几个风格旋钮"]

    C15 --> MATH["核心数学与初始化细节"]
    MATH --> M1["行向量前向: y = x @ W0 + (alpha/r) * ((x @ A) @ B)"]
    MATH --> M2["A: 高斯随机; B: 全零 (严禁同时全0导致死锁!)"]
    MATH --> M3["先算 (x@A)@B 压瘦到 r 维, 比展开 A@B 快几十倍"]

    C15 --> ENG["选型边界与 V100 实测"]
    ENG --> E1["LoRA vs 全参: 改风格/省显存选LoRA; 灌海量新知识必须全参"]
    ENG --> E2["V100实测: 仅动 2.68% 参数(r=4) Loss 1.898->0.594"]
    ENG --> E3["Merge前后误差 == 0.0, 多租户1底座热切N份KB级插件"]
```

---

## 二、拿一张真实 `4 × 4` 数字表，肉眼看穿「全参微调 vs LoRA」！

假设底座里有一张 **`4 × 4` 权重矩阵 `W_0`**（共 16 个数），微调新任务需要叠加上去的改动量 **`ΔW`** 长这样：

```text
原底座 W_0（已学完通用常识）：              新任务需要叠加上去的改动量 ΔW：
[ 10   20   30   40 ]                   [ +2   +4   +6   +8 ]  = 2 × [1, 2, 3, 4]
[ 50   60   70   80 ]                   [ +1   +2   +3   +4 ]  = 1 × [1, 2, 3, 4]
[ 15   25   35   45 ]                   [ +3   +6   +9  +12 ]  = 3 × [1, 2, 3, 4]
[ 55   65   75   85 ]                   [ +0   +0   +0   +0 ]  = 0 × [1, 2, 3, 4]
```

* **全参 SFT**：解锁全部 **16 个格子**，每个格子要配权重 + 梯度 + AdamW `m, v`（共 64 份账本），逐个独立乱改并永久改写 `W_0`。
* **LoRA（设秩 `r = 1`）**：把 `W_0` 的 16 个数**彻底冰封只读**（0 梯度、0 动量！），只训 **竖条 `A = [2, 1, 3, 0]^T`**（4 个数）和 **横条 `B = [1, 2, 3, 4]`**（4 个数）——仅用 **8 个数字**，相乘 `A @ B` 就 **100% 精确还原全部 16 个改变量**！
  * 放大到真实大模型 **`4096 × 4096`（1677 万个数）**，设 `r = 8` 时 `A + B` 只要 **`6.5 万` 个数（暴砍 256 倍！）**；
  * **为什么微调改动量往往是低秩的？** 就像请北大中文系博士（底座 `W_0`）学写小红书文案，无需重写他 10 亿个脑细胞，只需拧动寥寥几个核心“风格旋钮”（更热情、加 emoji、短分段）——这就是 `r = 4 ~ 16`！

### 1. 显存直降 87% 账本（以 `1B` 模型、LoRA 可训参数占 `2%` 为例）
| 静态显存项 | 全参 AMP 微调 | LoRA（冻结 FP16 底座） | 省了多少 |
|---|---:|---:|---|
| 冻结底座权重 | `6.0 GB` *(FP32+FP16)* | **`2.0 GB`** *(只读 FP16)* | `-66%` |
| 梯度 + **AdamW `m/v` 状态** | `4.0 + 8.0 =` **`12.0 GB`** | **`0.32 GB`** *(仅 `A, B`)* | **`-97%`** |
| **静态显存合计** | **`~18.0 GB`** | **`~2.32 GB`** | **直降 87%！** |

*(若把只读底座进一步压成 4-bit，就是 **QLoRA**：70B 底座从 `140 GB` 压到 `~35 GB`，算到哪层临时解压哪层！)*

### 2. LoRA 能不能完全替代全参 SFT？划清战场边界！
* ✅ **闭眼选 LoRA**：改说话风格 / 强制 JSON 格式 / 客服话术 / 垂直小数据集 / 单张消费级显卡（*LoRA 学的新东西略少一点，但老本领忘得少得多*）；
* ❌ **必须选全参 SFT / 继续预训练**：灌入海量互不相关的全新知识（新小语种、百万条新代码库）或大厂冲多任务顶级推理天花板（非低秩改动，细管 `r=8` 会容量撞墙！）。

---

## 三、完整纯函数手写 LoRA 实现（`zero2hero/l3_lora.py` 核心骨架，0 `class`）

```python
import math
import torch

LORA_TARGET_SUFFIXES = ("w_qkv", "w_o", "w_gate", "w_up", "w_down")


def init_gpt_lora(frozen_params, rank=8, alpha=16.0, seed=42):
    """A 高斯随机、B 全零初始化：第 0 步增量严格为 0，第 1 步 B 立刻收到非零梯度觉醒。"""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    adapters = {}
    for name, w in frozen_params.items():
        if w.ndim != 2 or not name.endswith(LORA_TARGET_SUFFIXES):
            continue
        d_in, d_out = int(w.shape[0]), int(w.shape[1])
        a = (torch.randn((d_in, rank), generator=g) * (1.0 / math.sqrt(d_in))).to(w.device, dtype=torch.float32)
        b = torch.zeros((rank, d_out), device=w.device, dtype=torch.float32)
        adapters[name + ".lora_A"] = a.requires_grad_(True)
        adapters[name + ".lora_B"] = b.requires_grad_(True)
    return {"adapters": adapters, "rank": int(rank), "alpha": float(alpha)}


def linear_with_lora(x, w_frozen, weight_name, lora_bundle):
    """严格先算 (x @ A) 压瘦到 r 维再 @ B，绝不展开大矩阵。"""
    base_out = x @ w_frozen
    adp = lora_bundle["adapters"]
    ka = weight_name + ".lora_A"
    if ka not in adp:
        return base_out
    a, b = adp[ka].to(x.dtype), adp[weight_name + ".lora_B"].to(x.dtype)
    return base_out + ((x @ a) @ b) * (float(lora_bundle["alpha"]) / float(lora_bundle["rank"]))


def merge_lora_into_base(frozen_params, lora_bundle):
    """部署前无损合并：W_merged = W0 + (alpha/r) * (A @ B)，推理 0 额外开销。"""
    scale = float(lora_bundle["alpha"]) / float(lora_bundle["rank"])
    adp, merged = lora_bundle["adapters"], {}
    for name, w in frozen_params.items():
        ka = name + ".lora_A"
        if ka in adp:
            delta = (adp[ka].detach().float() @ adp[name + ".lora_B"].detach().float()) * scale
            merged[name] = (w.detach().float() + delta).to(w.dtype).contiguous()
        else:
            merged[name] = w.detach().clone()
    return merged
```

---

## 四、V100 实跑秩 `r = 2 / 4 / 8` 消融战报（`out/l3_15_lora_report.json`）

冻结 `896,384` 参数预训练底座（初始验证 Loss `1.8981`），挂 LoRA 跑 150 步（学习率需比全参高 **3×~5×**）：

| 秩 `r` | 可训参数量 | 占总参比例 | 第 0 步误差 | 合并前后误差 | 验证 Loss | 观察结论 |
|---:|---:|---:|---:|---:|---:|---|
| `r = 2` | `12,032` | **`1.34%`** | **`0.0`** | **`0.0`** | `0.6526` | 管子略细，稍欠拟合 |
| **`r = 4`** | `24,064` | **`2.68%`** | **`0.0`** | **`0.0`** | **`0.5940` 🏆** | **小数据泛化最佳甜点！** |
| `r = 8` | `48,128` | **`5.37%`** | **`0.0`** | **`0.0`** | `0.6476` | 160 条小数据下管子略宽，轻微过拟合干扰词 |

---

## 五、本课自测题
1. **死锁题**：为什么 LoRA 不能把 `A` 和 `B` 同时初始化成全 `0`？
   - *参考要点*：`dA` 要乘 `B=0` 变 `0`，`dB` 要乘 `A=0` 也变 `0`，两兄弟梯度死锁永远纹丝不动；必须 `A` 随机、`B` 全零！
2. **速度题**：当 `D = 1024, r = 8` 时，为什么前向必须写 `(x @ A) @ B` 而不能写 `x @ (A @ B)`？
   - *参考要点*：先算 `(x @ A)` 把中间维度压瘦到 `8`，比先拼出 `1024 × 1024` 大方阵再乘快 **64 倍**！
3. **选型题**：为什么一台服务器要同时服务 50 个定制客户时，用 LoRA 比存 50 份全参模型省几十倍显存？
   - *参考要点*：显存只需常驻 1 份共享只读冻结底座 `W_0`，为 50 个客户各挂一份几百 KB 的 `(A_i, B_i)` 热切换即可。
