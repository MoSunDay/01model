# 第 01 课 · 零门槛实验环境、一键自检脚本与「破除三大迷思」导学课

> **所属阶段**：L0 · 破冰启蒙与训练四步心跳
> **课堂学习笔记（Q&A）**：[01_qa.md](../qa/01_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 用具体数字算明白初学大模型最害人的 3 个认知误区；② 记住真正决定模型上限的 5 层杠杆顺序；③ 亲手写一个纯函数硬件自检脚本，5 分钟测出你的电脑/显卡能跑多大档位模型、该用 FP16 还是 BF16。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Loss（损失函数）** | 「能打分、又能指明怎么改错」的连续扣分表（越小越好；大模型里用 `-ln P(正确字)`） |
| **Tensor（张量）** | 任意维度的数字格子（多维数组），能直接搬进 GPU 显存并行计算并自动记求导账本 |
| **CUDA / GPU** | GPU 像 5,000 名同时做口算的小学生；CUDA 是英伟达指挥这些核心并行算矩阵的底层工具箱 |
| **FP32 / FP16 / BF16** | 小数精度格式：FP32 最稳最占显存；FP16 省一半但易归零（V100 需配 GradScaler）；BF16 兼顾范围与省显存（A100+ 原生） |
| **FLOPs** | Floating-Point Operations（浮点运算次数），衡量一次矩阵乘法总共要做多少次加减乘除 |
| **NaN** | Not a Number（非法数字标记，如 0/0 或溢出），一旦出现会像病毒一样把整个模型权重污染报废 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C1["第01课: 环境自检与破除三大迷思"]

    C1 --> M["先破三大迷思"]
    M --> M1["迷思1: 训练=死背知识 -> 真相: 有限小数只装通用规律"]
    M --> M2["迷思2: Loss降=变强 -> 真相: 捷径作弊与单科0分"]
    M --> M3["迷思3: 训练=猜学习率 -> 真相: 评测与数据杠杆大10倍"]

    C1 --> L["五层杠杆金字塔"]
    L --> L1["第1层: 评测标尺 Eval-First (最高杠杆)"]
    L --> L2["第2层: 数据质量、清洗与配比"]
    L --> L3["第3层: 目标函数与损失设计"]
    L --> L4["第4层: 模型骨架设计 (Norm/RoPE/Attention)"]
    L --> L5["第5层: 超参数微调 (LR/WD/Batch)"]

    C1 --> E["硬件与精度自检实战"]
    E --> E1["自动探测: CUDA -> MPS -> CPU"]
    E --> E2["显卡架构分流: Volta(V100)用FP16+Scaler / Ampere+用BF16"]
    E --> E3["1秒矩阵乘烟测: 测算力吞吐 + 排NaN/驱动故障"]
    E --> E4["显存档位推荐: CPU->1M / 8GB->6M / 24GB->15M+"]
```

---

## 二、拿具体数字破除「三大迷思」（别被抽象概念忽悠！）

很多小白一上来就去复制别人 500 行的训练脚本，跑了一晚上 Loss 降到 `0.01`，结果一提问全是胡说八道，于是以为大模型训练是“玄学”。**其实不是玄学，而是出发点就踩了三个坑——下面直接拿数字算给你看**：

### 迷思 1：“训练就是把全世界的知识背进模型里”
* **算一笔容量死账**：一个 500 万参数的迷你模型，本质上就是 **500 万个小数**（存盘约 `20 MB`，连一部高清电影的 1% 都不到）。
  * 如果你逼它死背 1,000 万道 `a + b = c` 的答案，容量当场撑爆；哪怕勉强背下 `12 + 34 = 46`，明天考卷换成 `13 + 35`，它依然交白卷！
  * 如果只花几十个参数教会它 **“个位对齐相加、满十进一”** 这套通用规律，全宇宙任意两个数字相加它都能 100% 算对！
* **实操结论**：权重空间寸土寸金，训练的真正目的是让参数学到 **“举一反三的语言与推理规律”**；至于每天都在变的商品价格、公司新规章，别硬背进权重，直接走外挂检索（RAG）或工具查表（第 16 课）！

### 迷思 2：“Loss 曲线一直往下掉 = 模型越来越聪明”
先用 **3 个具体数字** 看懂大模型里的 `Loss = -ln(猜中正确字的概率)` 到底怎么扣分（假设题目是 `床前明月[？]`，正确答案是 **`光`**）：
* 模型给 `光` 押了 **`90%`** 概率 $\rightarrow$ 扣分 `Loss = -ln(0.90) = ` **`0.11`**（几乎满分！）
* 模型给 `光` 押了 **`10%`** 概率 $\rightarrow$ 扣分 `Loss = -ln(0.10) = ` **`2.30`**（很疼！）
* 模型给 `光` 押了 **`0.1%`** 概率 $\rightarrow$ 扣分 `Loss = -ln(0.001) = ` **`6.91`**（挨一顿暴打！）

**但是！以下 3 种情况里，Loss 照样能一路跌到接近 `0`，模型其实是个废柴：**
1. **捷径作弊（Shortcut）**：假如 100 道选择题里 **90 道答案都是 `A`**，模型根本不读题、闭着眼睛全填 `A`，准确率照样 **90%**、Loss 极其漂亮！明天考卷答案全换成 `B`，正确率瞬间跌成 **`0%`**！
2. **考前泄题（Data Leakage）**：验证集原题不小心混进训练集，死背考卷拿 `Loss = 0.01`，上线遇到新题立刻变傻；
3. **均值掩盖单科崩盘**：10 类能力里 9 类考 **`100 分`**，第 10 类（如算术）考 **`0 分`** $\rightarrow$ 总平均分依然高达 **`90 分`**！
* **铁律**：Loss 只是优化器走路用的计步器，绝不是最终成绩单；必须立独立考卷 + **最差单科底线（Worst-Tail）** 当裁判！

### 迷思 3：“训练大模型的核心工作是猜学习率炼丹”
记住下面这张 **五层杠杆顺序表**（投入同样 1 天，排在上面的收益通常是下面的 **10 倍**）：

| 优先级 | 杠杆层级 | 大白话对应干啥 | 搞错的直接后果 |
|---:|---|---|---|
| **1** | **评测标尺** | 先造防作弊考卷 + 故障注入自检裁判 | 连“改好了还是改坏了”都测不出来 |
| **2** | **数据工程** | 洗掉爬虫垃圾、去重、配比、拼车打包（Packing） | 吃垃圾吐垃圾，烧再多显卡电费也白搭 |
| **3** | **目标函数** | 只在回答区算 Loss（`-100`）、DPO/GRPO 奖惩规则 | 指挥棒指歪了，模型越训越会钻空子 |
| **4** | **模型骨架** | Pre-RMSNorm、QK-Norm、RoPE、SwiGLU、残差高速路 | 就像盖高楼不打承重墙，层数一深梯度归零或爆炸 |
| **5** | **超参数** | 学习率、Warmup、Weight Decay、Batch Size | 锦上添花（前提是前 4 层全对，否则白调！） |

---

## 三、看懂精度分流与算力数字（`FP16` vs `BF16` + 手算 `2 N³`）

小白第一步最常栽的坑不是写错算法，而是**在不支持 `BF16` 的老卡（如 V100 / T4 / RTX 20 系）上硬开 `BF16`，导致软件模拟降速 10 倍甚至直接报错**！

### 1. 用具体“最小能存多小的数”一眼分清 3 种小数格式
| 精度格式 | 每个数占几字节 | 能存的最小正小数 | 超过多少会爆 `Inf` | 实战选型结论 |
|---|---:|---:|---:|---|
| **`FP32`** | 4 字节 | **`1.18 × 10⁻³⁸`** | `3.4 × 10³⁸` | 最稳最占显存；CPU、主权重、Norm 与 Loss 必留 FP32 |
| **`BF16`** | **2 字节** *(省一半!)* | **`1.18 × 10⁻³⁸`** *(同 FP32!)* | `3.4 × 10³⁸` | **A100 / RTX 30xx / 40xx+ 首选**：小梯度绝不归零，免配 Scaler |
| **`FP16`** | **2 字节** *(省一半!)* | **`6.10 × 10⁻⁵`** *(极窄!)* | **`65,504`** | **V100 / T4 / RTX 20xx 必用**：小于 `0.00006` 直接变 `0`，**必配 `GradScaler`** |

> 💡 **为什么 V100 用 `FP16` 必须配 `GradScaler`？**
> 训练后期很多真实梯度小到 `0.00001`（小于 `0.00006`），在 FP16 里会被硬件直接一刀抹成 `0.0` 学不动！`GradScaler` 就是反向传播前先临时把 Loss 乘 `65536` 把梯度抬进安全区（`0.00001 × 65536 = 0.655`），算完更新前再除回 `65536`！

### 2. 手算一个 `2 × 2` 小矩阵，终身记住算力公式 `2 × N³`
为什么下面脚本第 148 行估算矩阵乘法 `[N, N] @ [N, N]` 的运算次数是 **`2 * N³`**？
拿最小的 **`2 × 2` 矩阵相乘** 数一遍：
* 输出结果一共 `2 × 2 = 4` 个格子；
* 每个格子需要算 `a1*b1 + a2*b2`：包含 **`2` 次乘法 + `2` 次乘加计数 = `4` 次浮点运算**；
* 总计 `4 个格子 × 4 次 = 16 次`，正好等于 **`2 × 2³ = 16`**！
* 所以把矩阵宽度从 `512` 翻倍到 `1024`，算力不是涨 2 倍，而是暴涨 **`2³ = 8` 倍**！

### 3. 完整纯函数式硬件自检脚本（`zero2hero/l0_env_check.py`，0 `class`）
```python
import platform
import time
import torch


def detect_hardware_profile():
    """纯函数探测本机算力平台、显存大小与推荐混合精度配置。"""
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        cc_major, cc_minor = props.major, props.minor
        vram_gib = round(props.total_memory / (1024 ** 3), 2)
        # 仅计算能力 >= 8.0 (Ampere+) 才原生硬件加速 BF16
        native_bf16 = (cc_major >= 8) and bool(torch.cuda.is_bf16_supported())
        amp_dtype = "bfloat16" if native_bf16 else "float16"
        need_scaler = not native_bf16
        tier = "small_15m" if vram_gib >= 16.0 else ("mini_6m" if vram_gib >= 6.0 else "tiny_1m")
        return {
            "device": "cuda:0",
            "gpu_name": props.name,
            "compute_cap": "%d.%d" % (cc_major, cc_minor),
            "vram_gib": vram_gib,
            "amp_dtype": amp_dtype,
            "need_grad_scaler": need_scaler,
            "recommended_tier": tier,
        }
    return {
        "device": "cpu",
        "gpu_name": None,
        "compute_cap": "cpu",
        "vram_gib": 0.0,
        "amp_dtype": "float32",
        "need_grad_scaler": False,
        "recommended_tier": "tiny_1m",
    }


def run_matmul_smoke(device, dim=512, iters=10):
    """执行 1 秒矩阵乘法烟测：排除 CUDA 驱动异常并估算基础吞吐。"""
    dev = torch.device(device)
    a = torch.randn((dim, dim), device=dev, dtype=torch.float32)
    b = torch.randn((dim, dim), device=dev, dtype=torch.float32)
    for _ in range(2):  # 先预热 2 次，避开首次启动抖动
        _ = a @ b
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = None
    for _ in range(iters):
        out = a @ b
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / float(iters)
    finite_ok = bool(torch.isfinite(out).all().item())
    gflops = (2.0 * (dim ** 3)) / (elapsed_ms * 1e6)
    return {
        "passed": finite_ok,
        "avg_ms": round(elapsed_ms, 3),
        "approx_fp32_gflops": round(gflops, 1),
        "python": platform.python_version(),
        "torch": torch.__version__,
    }
```

### 4. 脚本里 2 个必懂的实战细节（用餐厅打比方！）
1. **为什么要先空跑预热 2 次？** 就像冬天刚发动汽车要热车——GPU 第一次算矩阵要加载底层库，耗时可能是平时的 **50 倍**，不预热测出的速度完全不准。
2. **为什么要写 `torch.cuda.synchronize()`？** CPU 像前台服务员，把菜单递进厨房只需要 `0.02 毫秒` 就溜回来跑下一行 Python 了；GPU 像后厨大厨，真正炒完菜需要 `5 毫秒`！如果不写 `synchronize()` 等大厨敲铃上菜，你计时测到的只是“递菜单耗时”而不是“炒菜耗时”！

---

## 四、常见踩坑与排雷表

| 现象 | 常见误判 | 真实根因与排查 |
|---|---|---|
| `torch.cuda.is_available()` 为 `False` | 以为没插显卡 | 装了 CPU 版 PyTorch 或驱动 CUDA 版本过低，检查 `nvidia-smi` 与 `torch.version.cuda` |
| V100 上开 `bfloat16` 反而比 FP32 慢 | 以为代码写错 | V100 计算能力 7.0 无硬件 BF16 张量核，软件模拟极慢；必须改用 `float16 + GradScaler` |
| 计时测出单步只要 `0.05ms` | 以为显卡起飞 | 忘了 `torch.cuda.synchronize()`，测到的是“递菜单耗时”而非“真算完耗时” |

---

## 五、本课自测题（做完再进第 02 课）
1. **算分题**：猜下一个字时，模型给正确答案押了 `50%` 概率，扣分 `Loss = -ln(0.50)` 大约是多少？如果只押了 `1%`，扣分又飙到多少？
   - *参考要点*：`50%` 对应 `0.693`；`1%` 对应 `4.605`（猜得越离谱，扣分越惨重）。
2. **实操题**：如果你的显卡是 Tesla V100（Compute Capability 7.0，32GB 显存），运行 `detect_hardware_profile()` 后应该返回什么 `amp_dtype`、`need_grad_scaler` 和 `recommended_tier`？
   - *参考要点*：`amp_dtype="float16"`、`need_grad_scaler=True`、`recommended_tier="small_15m"`。
3. **算力直觉题**：把矩阵维度 `dim` 从 `512` 翻倍到 `1024`，矩阵乘法的浮点计算量（FLOPs）会变成原来的多少倍？
   - *参考要点*：$2^3 = 8$ 倍（因为 FLOPs $= 2 N^3$）。
