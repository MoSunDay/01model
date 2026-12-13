# 第 01 课 · 零门槛实验环境、一键自检脚本与「破除三大迷思」导学课

> **所属阶段**：L0 · 破冰启蒙与训练四步心跳
> **课堂学习笔记（Q&A）**：[01_qa.md](../qa/01_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 彻底破除初学大模型最害人的 3 个认知误区；② 记住真正决定模型上限的 5 层杠杆顺序；③ 亲手写一个纯函数硬件自检脚本，5 分钟测出你的电脑/显卡能跑多大档位模型、该用 FP16 还是 BF16。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **Loss（损失函数）** | 「能打分、又能指明怎么改错」的连续扣分表（越小越好；大模型里用 `-ln P(正确字)`） |
| **Tensor（张量）** | 任意维度的数字格子（多维数组），能直接搬进 GPU 显存并行计算并自动记求导账本 |
| **CUDA / GPU** | GPU 像 5,000 名同时做口算的小学生；CUDA 是英伟达指挥这些核心并行算矩阵的底层工具箱 |
| **FP32 / FP16 / BF16** | 小数精度格式：FP32 最稳最占显存；FP16 省一半但易溢出（V100 需配 GradScaler）；BF16 兼顾范围与省显存（A100+ 原生） |
| **FLOPs** | Floating-Point Operations（浮点运算次数），衡量一次矩阵乘法总共要做多少次加减乘除 |
| **NaN** | Not a Number（非法数字标记，如 0/0 或溢出），一旦出现会像病毒一样把整个模型权重污染报废 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C1["第01课: 环境自检与破除三大迷思"]

    C1 --> M["先破三大迷思"]
    M --> M1["迷思1: 训练=背知识 -> 真相: 压缩通用推理原语"]
    M --> M2["迷思2: Loss降=变强 -> 真相: 捷径学习与尾部塌缩"]
    M --> M3["迷思3: 训练=调参炼丹 -> 真相: 评测/数据/目标才是杠杆"]

    C1 --> L["五层杠杆金字塔"]
    L --> L1["第1层: 评测标尺 Eval-First (最高杠杆)"]
    L --> L2["第2层: 数据质量、清洗与配比"]
    L --> L3["第3层: 目标函数与损失设计"]
    L --> L4["第4层: 架构归纳偏置 (Norm/RoPE/Attention)"]
    L --> L5["第5层: 超参数微调 (LR/WD/Batch)"]

    C1 --> E["硬件与精度自检实战"]
    E --> E1["自动探测: CUDA -> MPS -> CPU"]
    E --> E2["显卡架构分流: Volta(V100)用FP16+Scaler / Ampere+用BF16"]
    E --> E3["1秒矩阵乘烟测: 测算力吞吐 + 排NaN/驱动故障"]
    E --> E4["显存档位推荐: CPU->1M / 8GB->6M / 24GB->15M+"]
```

---

## 二、为什么要先讲心法，再写代码？（破除三大迷思）

很多小白一上来就去复制别人 500 行的训练脚本，跑了一晚上 Loss 降到 0.01，结果一提问全是胡说八道，最后得出结论“大模型训练就是玄学”。**其实不是玄学，而是出发点就踩了三个坑**：

### 迷思 1：“训练就是把全世界知识背进参数里”
- **生活类比**：考试前你有两个选择——把 1000 道题的答案逐字背下来，或者学会加减乘除和查字典的方法。如果明天考卷数字全换了，背答案的人直接交白卷。
- **技术真相**：神经网络权重是固定大小的浮点矩阵（比如 500 万个小数）。**模型越小，死记硬背的代价越高**。真正高明的训练，是把**通用的语言结构与推理原语**压缩进权重，把易变的业务事实交给检索、工具或外挂动态权重（如后续进阶项目 DynaReason）。

### 迷思 2：“Loss 曲线一直往下掉 = 模型越来越聪明”
- **反例警示**：
  1. **数据泄漏**：验证集不小心混进了训练集原题，Loss 掉到接近 0，一问新题全错；
  2. **捷径学习（Shortcut Learning）**：如果训练题里 80% 选 A，模型只要闭眼猜 A 就能拿低 Loss，根本没读题；
  3. **均值掩盖塌缩**：10 类题里 9 类 100%、1 类 0%，总均值还是 90%，看似优秀实则有一项功能完全报废。
- **铁律**：Loss 只是优化器用的**代理路标**，不是最终成绩单；必须用独立、不可作弊的**最差尾部门禁**做裁判。

### 迷思 3：“大模型训练的核心工作是猜学习率炼丹”
记住下面这张 **五层杠杆顺序表**（投入同样 1 天时间，上面的收益往往是下面的 10 倍）：

| 优先级 | 杠杆层级 | 典型工作 | 搞错的后果 |
|---:|---|---|---|
| **1** | **评测标尺** | 写离线 Eval Harness、防泄漏扫描、故障注入 | 连“改好了还是改坏了”都分不清 |
| **2** | **数据工程** | 清洗乱码、去重、难例配比、Sequence Packing | 垃圾进、垃圾出，算力再大也白烧 |
| **3** | **目标函数** | Loss Masking、DPO/GRPO 奖励、反事实翻转损失 | 优化方向歪了，模型越训越会钻空子 |
| **4** | **模型架构** | Pre-RMSNorm、QK-Norm、RoPE、SwiGLU、残差缩放 | 深层梯度消失或数值爆炸，根本训不动 |
| **5** | **超参数** | 学习率、Warmup、Weight Decay、Batch Size | 锦上添花（前提是前 4 层已经做对） |

---

## 三、核心实现细节：硬件探测与精度分流（`zero2hero/env_check.py`）

小白在第一步最常栽的坑不是写错算法，而是**驱动没装好、CPU 误当 GPU 跑、或者在不支持 BF16 的老卡（如 V100 / T4 / RTX 20 系）上硬开 BF16 导致降速 10 倍甚至报错**。

### 1. 不同显卡架构的精度分流规则（必看！）
| 硬件平台 | `bf16` 原生硬件支持 | 本课程推荐训练精度 | 是否需要 `GradScaler` |
|---|---|---|---|
| **CPU（无独立显卡）** | 视指令集而定（通常慢） | `float32` | 否 |
| **NVIDIA V100 / T4 / RTX 20xx**（计算能力 `< 8.0`） | **不支持原生硬件加速** | **`float16`** | **必须开启！**（防梯度下溢归 0） |
| **NVIDIA A100 / RTX 30xx / 40xx+**（计算能力 `>= 8.0`） | **原生支持** | **`bfloat16`** | 否（指数位与 FP32 同宽，极难溢出） |
| **Apple Silicon (MPS)** | 较新 PyTorch 支持 | `float32` 或 `float16` | 否（教学小模型优先 `float32` 最稳） |

### 2. 完整纯函数式自检脚本实现（0 `class`，可直接运行）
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
        # 关键细节：仅计算能力 >= 8.0 (Ampere+) 才原生硬件加速 BF16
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
    # 预热 2 次消除首次 CUDA kernel 编译抖动
    for _ in range(2):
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
    # 矩阵乘 [N,N]@[N,N] 精确浮点运算数 = 2 * N^3
    gflops = (2.0 * (dim ** 3)) / (elapsed_ms * 1e6)
    return {
        "passed": finite_ok,
        "avg_ms": round(elapsed_ms, 3),
        "approx_fp32_gflops": round(gflops, 1),
        "python": platform.python_version(),
        "torch": torch.__version__,
    }
```

### 3. 代码里的 3 个隐藏工程细节（为什么这样写？）
1. **为什么要先预热 2 次再计时？**GPU 第一次执行矩阵乘会触发 cuBLAS 初始化和上下文加载，耗时可能是正常值的 50 倍；不预热测出的速度完全失真。
2. **为什么要调用 `torch.cuda.synchronize()`？**PyTorch 的 GPU 计算是**异步发射**的——CPU 把任务塞进队列就立刻返回下一行，如果不 `synchronize()`，你测到的只是“发指令的时间（0.02ms）”而不是“真算完的时间”。
3. **为什么要算 `2 * dim^3`？**对 `N×N` 矩阵相乘，输出有 `N^2` 个元素，每个元素要做 `N` 次乘法和 `N` 次加法，合计 $2N^3$ FLOPs——这是之后 L2 算 Scaling Law 和 L5 算推理算力瓶颈的同一把尺子。

---

## 四、常见踩坑与排雷表

| 现象 | 常见误判 | 真实根因与排查 |
|---|---|---|
| `torch.cuda.is_available()` 为 `False` | 以为没插显卡 | 装了 CPU 版 PyTorch 或驱动 CUDA 版本过低，检查 `nvidia-smi` 与 `torch.version.cuda` |
| V100 上开 `bfloat16` 反而比 FP32 慢 | 以为代码写错 | V100 计算能力 7.0 无硬件 BF16 张量核，软件模拟极慢；必须改用 `float16 + GradScaler` |
| 计时测出单步只要 `0.05ms` | 以为显卡起飞 | 忘了 `torch.cuda.synchronize()`，测到的是异步入队耗时 |

---

## 五、本课自测题（做完再进第 02 课）
1. **概念题**：某模型在 10 类任务上总准确率 91%，但第 10 类任务只有 10%，为什么不能直接上线？应当在评测里加什么门禁？
   - *参考要点*：高均值掩盖了单类能力塌缩；必须引入 **Worst-Tail（最差子任务底线）门禁**，要求均值与最差桶同时达标。
2. **实操题**：如果你的显卡是 Tesla V100（Compute Capability 7.0，32GB 显存），运行 `detect_hardware_profile()` 后应该返回什么 `amp_dtype`、`need_grad_scaler` 和 `recommended_tier`？
   - *参考要点*：`amp_dtype="float16"`、`need_grad_scaler=True`、`recommended_tier="small_15m"`。
3. **算力直觉题**：把矩阵维度 `dim` 从 `512` 翻倍到 `1024`，矩阵乘法的浮点计算量（FLOPs）会变成原来的多少倍？
   - *参考要点*：$2^3 = 8$ 倍（因为 FLOPs $= 2 N^3$）。
