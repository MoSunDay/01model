# 第 22 课 · 安全导出 safetensors 与量化实战（FP16 / 逐通道 INT8 / 混合精度输出头）

> **所属阶段**：L5 · 系统算账、量化导出与毕业实战部署
> **课堂学习笔记（Q&A）**：[22_qa.md](../qa/22_qa.md)（含「为何弃用 `-128` 与全 0 通道 `clamp_min` 防 NaN」「教学版先反量化 vs 生产级片上融合算子 4× 搬运加速账」）
> **学完你能带走**：① 看清 `.pt`（`pickle`）为什么能执行黑客代码，以及 `safetensors` 3 段纯二进制结构 + `SHA-256` 怎么做到**改 1 字节立刻拒载**；② 用「游标卡尺 vs 卷尺」的小学算术手算透 **Per-Tensor 离群值毁灭** 与 **Per-Channel INT8 逐通道量化**；③ 跑通纯函数 `l5_quant_export.py`，在 V100 上实测 **`3.672×` 体积压缩、`100%` Top-1 命中率、`max_logit_err = 0.0342`**。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **pickle RCE 漏洞** | PyTorch 传统 `.pt` 文件底层存的是 Python `pickle` 字节码，加载网友发的 `.pt` 可能直接执行恶意木马 |
| **safetensors** | 只存「8 字节头长 + JSON 目录 + 原始数字」的纯数据格式：0 行可执行代码、支持 `mmap` 秒加载 |
| **manifest.json & SHA-256** | 随模型附带的验货单：记着文件 64 位数字指纹（篡改 1 个 bit 即拒载）与参考输出 Logits |
| **INT8 对称量化** | 把每个 4 字节小数（FP32）除以刻度尺 `scale`，四舍五入塞进 1 字节整数 `[-127, +127]`，立省 ~75% 体积 |
| **Per-Channel & 混合精度头** | 每行输出通道各配一把 `scale` 尺子防离群值碾压；主体压 INT8、敏感 `lm_head` 保 FP16、1D 参数保 FP32 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C22["第22课: 安全导出与量化实战"]

    C22 --> SAFE["为什么禁用 .pt 改用 safetensors"]
    SAFE --> SF1[".pt=pickle 字节码 -> torch.load 可被注入恶意命令"]
    SAFE --> SF2["safetensors=[8B头长][JSON目录][纯张量字节] -> 绝对安全"]
    SAFE --> SF3["manifest.json 绑定 SHA-256 + 黄金参考 Logit"]

    C22 --> QUANT["INT8 对称量化手算"]
    QUANT --> Q1["scale = max(|w|) / 127, q = round(w / scale) in [-127, 127]"]
    QUANT --> Q2["Per-Tensor 全层一把粗尺: 大数把小数全压成 0"]
    QUANT --> Q3["Per-Channel 每行独立尺: 多花 ~0.1% 空间彻底隔离离群值"]

    C22 --> MIX["特权保留区 (混合精度头)"]
    MIX --> MX1["主体大矩阵: INT8 逐通道 (压缩 ~3.9x)"]
    MIX --> MX2["1D Norm / Bias: 永保 FP32 (不到 0.1% 体积)"]
    MIX --> MX3["tok_emb + lm_head: 保留 FP16 -> 多花 ~7% 体积大幅压低误差"]
```

---

## 二、掰开算透：两段核心小学算术

### 1. `safetensors` 内部长什么样？为什么改 1 字节就当场拦截？

一个 `model.safetensors` 文件掰开看，从头到尾只有 **3 段死数据**（绝不含任何可执行代码）：
```text
| 8 字节整数 N | N 字节纯 JSON 目录（记录每个张量名字、类型、起止字节） | 紧挨排列的原始数字字节 |
```
导出时顺手把整个文件的 **SHA-256 指纹** 写进旁边的 `manifest.json`。加载时先重新算一遍文件的 SHA-256：
- 哪怕黑客（或下载断网损坏）只把第 `3,787,912` 个字节的最后 1 个二进制位异或翻成 `^ 0x01`，整串 64 位十六进制指纹瞬间大变，`load_and_verify_safe_bundle` 当场抛错拒载！

### 2. 手算 Per-Tensor vs Per-Channel：一把粗尺子怎么把整条特征抹成全 0？

假设某线性层有 2 行输出通道（每行 4 个权重）：
- **通道 0（精细小权重）**：`[0.10, -0.20, 0.15, -0.10]`
- **通道 1（离群大权重）**：`[127.0, -63.5, 31.75, 0.00]`

INT8 故意对称只用 **`[-127, +127]`**（弃用 `-128` 既保证零点无偏又防补码溢出，详见 [22_qa.md](../qa/22_qa.md)）：

| 方案 | 选用的刻度尺 `scale = max(|w|) / 127` | 量化后的 INT8 整数 `round(w / scale)` | 反量化还原 `q × scale` | 结果诊断 |
|---|---|---|---|---|
| **Per-Tensor**（全矩阵共用 1 把尺） | 全层被迫取 `127.0 / 127 = 1.0` | 通道 0：**`[0, 0, 0, 0]`**<br>通道 1：`[127, -64, 32, 0]` | 通道 0：**`[0.0, 0.0, 0.0, 0.0]`**<br>通道 1：`[127, -64, 32, 0]` | **毁灭性塌缩**：通道 0 信息 100% 抹平！ |
| **Per-Channel**（按输出行各自配尺） | 通道 0：`0.20 / 127 ≈ 0.001575`<br>通道 1：`127.0 / 127 = 1.0` | 通道 0：**`[63, -127, 95, -63]`**<br>通道 1：`[127, -64, 32, 0]` | 通道 0：**`[0.0992, -0.2000, 0.1496, -0.0992]`**<br>通道 1：`[127, -64, 32, 0]` | **精准隔离**：误差 `< 0.0008`，互不干扰！ |

> **多存这些 `scale` 费空间吗？** 几乎免费！一行哪怕有 `4096` 个权重，每行也只需额外存 **1 个 FP32 的 `scale`（4 字节）**，只增加 `4 ÷ 4096 ≈ 0.1%` 体积！

### 3. 为什么还要给 `lm_head`（输出头）开 FP16 特权？

中间层偶尔出现 `0.03` 的量化噪声，经过残差加和与 RMSNorm 后会被平均摊平；但 **`lm_head` 的输出直接喂进 `exp()`（Softmax）算词表概率**，末端抖动会被指数放大。把主体权重压 INT8、只给 `tok_emb` 和 `lm_head` 保留 FP16、1D Norm 永久保留 FP32，就是工业界最划算的**混合精度输出头**方案！

---

## 三、完整纯函数实现（`zero2hero/l5_quant_export.py`，0 `class`）

```python
import hashlib
import json
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file


def quantize_int8_per_channel(w_fp32):
    """按输出通道 (dim=0) 做对称 INT8 量化，严格映射到 [-127, +127] 保证 0 无偏移。"""
    w2 = w_fp32.detach().to(torch.float32).reshape(w_fp32.shape[0], -1)
    scale = w2.abs().amax(dim=1).clamp_min(1e-8) / 127.0
    q = torch.clamp(torch.round(w2 / scale[:, None]), -127.0, 127.0).to(torch.int8)
    return q.reshape(w_fp32.shape).contiguous(), scale.to(torch.float32).contiguous()


def dequantize_int8_per_channel(q_int8, scale_fp32):
    """逐通道反量化还原为 FP32，供高精度校核或混合计算使用。"""
    view_shape = [q_int8.shape[0]] + [1] * (q_int8.ndim - 1)
    return q_int8.to(torch.float32) * scale_fp32.to(torch.float32).view(*view_shape)


def pack_quantized_state(params, scheme="mixed_int8_fp16head", sensitive_keys=("lm_head", "tok_emb")):
    """按选定方案打包张量字典（.clone() 断开共享内存，避免 safetensors tied-weight 报错）。"""
    packed, plan = {}, {}
    for name, raw in params.items():
        w = raw.detach().to("cpu", dtype=torch.float32).clone().contiguous()
        is_1d = w.ndim < 2
        is_sensitive = any(k in name for k in sensitive_keys)

        if scheme == "fp32" or is_1d:
            packed[name] = w
            plan[name] = "fp32"
        elif scheme == "fp16" or (scheme == "mixed_int8_fp16head" and is_sensitive):
            packed[name] = w.to(torch.float16).contiguous()
            plan[name] = "fp16"
        elif scheme in ("int8_per_channel", "mixed_int8_fp16head"):
            q, s = quantize_int8_per_channel(w)
            packed[name + ".q"] = q
            packed[name + ".scale"] = s
            plan[name] = "int8_per_channel"
        else:
            raise ValueError("Unsupported quant scheme: %s" % scheme)
    return packed, plan


def unpack_to_fp32_state(packed, plan):
    """按 manifest 记录的逐张量方案还原 FP32 参数字典。"""
    restored = {}
    for name, mode in plan.items():
        if mode == "int8_per_channel":
            restored[name] = dequantize_int8_per_channel(packed[name + ".q"], packed[name + ".scale"])
        else:
            restored[name] = packed[name].to(torch.float32)
    return restored


def file_sha256(path):
    """流式计算文件 SHA-256 指纹，用于 1 字节篡改拦截。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export_safe_bundle(out_dir, params, arch_meta, ref_input_ids, ref_logits, scheme="mixed_int8_fp16head"):
    """安全导出 model.safetensors + manifest.json（含 SHA-256 与参考 Logit 校验向量）。"""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    weights_path = root / "model.safetensors"
    packed, plan = pack_quantized_state(params, scheme=scheme)
    save_file(packed, str(weights_path))

    manifest = {
        "format": "llm-zero2hero-safetensors-v1",
        "scheme": scheme,
        "arch": dict(arch_meta),
        "artifact_file": "model.safetensors",
        "artifact_sha256": file_sha256(weights_path),
        "artifact_bytes": weights_path.stat().st_size,
        "tensor_plan": plan,
        "reference_check": {
            "input_ids": [int(i) for i in ref_input_ids],
            "expected_logits_head8": [float(v) for v in ref_logits.reshape(-1)[:8].tolist()],
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def load_and_verify_safe_bundle(bundle_dir):
    """先验 SHA-256 再加载张量；哪怕磁盘权重被篡改 1 字节也立即抛错拒载。"""
    root = Path(bundle_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    weights_path = root / manifest["artifact_file"]
    actual_sha = file_sha256(weights_path)
    if actual_sha != manifest["artifact_sha256"]:
        raise ValueError("SHA-256 mismatch! Artifact tampered or corrupted.")
    packed = load_file(str(weights_path))
    return unpack_to_fp32_state(packed, manifest["tensor_plan"]), manifest
```

---

## 四、实操对照：V100 真实四种方案体检单（`out/l5_22_quant_export_report.json`）

运行 `python3 -m zero2hero.l5_quant_export --seed 42 --out out/l5_22_quant_export_report.json`，对同一个 Mini-GPT 权重分别导出 4 种格式并在 V100 上做前向对拍 + 1 字节篡改演练，真实结果如下：

| 量化导出方案 | 导出文件大小 | 压缩倍率 | Top-1 预测一致率 | 最大绝对 Logit 误差 | 选型结论 |
|---|---:|---:|---:|---:|---|
| `fp32`（基线） | `13.26 MB` (`13,907,840 B`) | `1.000×` | `100.0%` | `0.000000` | 训练断点、黄金对拍基线 |
| `fp16` | `6.64 MB` (`6,960,912 B`) | `1.998×` | `100.0%` | `0.001385` | 显存够用、对概率极端挑剔 |
| `int8_per_channel`（全量 INT8） | `3.37 MB` (`3,528,984 B`) | **`3.941×`** | `100.0%` | `0.053102` | 极致压缩 |
| **`mixed_int8_fp16head`（推荐）** | **`3.61 MB`** (`3,787,912 B`) | **`3.672×`** | **`100.0%`** | **`0.034225`** | **只多 `258 KB`（`+7.3%`），误差直降 `35.5%`！** |

- **1 字节篡改拦截验收**：`tamper_1byte_rejected = true`（把 `model.safetensors` 最后 1 字节异或 `0x01` 后，`load_and_verify_safe_bundle` 100% 抛 `ValueError` 拒载！）。
- **关于推理提速的真相**：教学版先反量化回 FP32 只省硬盘体积；真正推理加速靠生产引擎的「片上边解边算融合核」少搬 `4×` 显存货（详见 [22_qa.md](../qa/22_qa.md) 与 L6 ORLM 课）。

---

## 五、常见踩坑与排雷表

| 常见坑 | 表现症状 | 根因与修复手段 |
|---|---|---|
| 用 `torch.load(path)` 直接加载陌生 `.pt` | 暗藏 `pickle` 任意代码执行后门 | 生产分发一律切 `safetensors` + `manifest.json` SHA-256 校验 |
| 权重绑定（`tok_emb` 与 `lm_head` 共享内存）直接导出 | `save_file` 报错 `Some tensors share memory` | 导出前对每个张量 `.clone().contiguous()` 断开内存共享 |
| 把 1D RMSNorm 权重也量化成 INT8 | 体积省不到 0.1%，全层方差却严重漂移 | 铁律：`ndim < 2` 的归一化与偏置参数**永久留 FP32** |
| 不把 `reference_check` 写进 `manifest.json` | 迁移到 Zig/C++/Rust 推理引擎输出全歪，不知哪层错 | 把固定输入 + 黄金 Logit 随包打包，跨引擎第一条单测即对拍它 |

---

## 六、本课自测题

1. **安全题**：怎么用 3 行 Python 写单测，验证 `load_and_verify_safe_bundle` 真能拦住 **1 字节篡改**？
   - *参考要点*：以 `"r+b"` 打开临时拷贝的 `model.safetensors`，`seek(-1, 2)` 读最后 1 字节与 `0x01` 异或后写回，再断言调用 `load_and_verify_safe_bundle` 必然抛出 `ValueError("SHA-256 mismatch...")`。
2. **算术题**：`quantize_int8_per_channel` 里为什么要写 `.clamp_min(1e-8)`？如果不写，遇到全 `0` 通道会发生什么？
   - *参考要点*：全 `0` 通道最大值是 `0.0`，算出 `scale = 0.0` 后，`w2 / scale` 会变成 `0.0 / 0.0 = NaN`，瞬间把整个权重文件污染报废！
3. **工程题**：同样压到 8-bit，为什么「只量化权重（Weight-Only INT8）」比「权重和激活全量化（W8A8）」容易得多？
   - *参考要点*：权重是死数字，离线算好每行 `scale` 就能省 `75%` 显存与带宽；激活值随用户每句话动态变化，且常突发超大离群列，W8A8 必须额外做校准集与 SmoothQuant 迁移平滑。
