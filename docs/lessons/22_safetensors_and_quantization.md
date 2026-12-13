# 第 22 课 · 安全导出 safetensors 与量化实战（FP16 / 逐通道 INT8 / 混合精度输出头）

> **所属阶段**：L5 · 系统算账、量化导出与毕业实战部署
> **课堂学习笔记（Q&A）**：[22_qa.md](../qa/22_qa.md)（本课提问与大白话答疑沉淀）
> **学完你能带走**：① 彻底抛弃存在恶意代码执行风险的 `.pt`（`pickle`），掌握 **`safetensors` + `manifest.json`（SHA-256 1 字节篡改拦截 + 参考 Logit 校验）** 生产级交付规范；② 零黑盒手写 **对称逐通道 INT8 量化** 并看透 Per-Tensor 异常值灾难；③ 掌握 **混合精度输出头**（主体 INT8 + 敏感头 FP16 + 1D FP32），用约 +10% 体积把绝对 Logit 误差压低 **10×+**！

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](../qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **pickle RCE 漏洞** | 传统 PyTorch `.pt` 底层用 Python `pickle` 反序列化，加载陌生权重文件可能暗藏任意恶意代码执行风险 |
| **safetensors** | 纯二进制张量存储格式：支持零拷贝 `mmap` 秒加载且彻底杜绝代码执行，是生产交付标配 |
| **manifest.json & SHA-256** | 随权重同行的验收清单：绑定文件数字指纹（改 1 字节即拒载）与黄金参考 Logit 供跨引擎对拍 |
| **Quantization（量化）** | 把 32 位小数压成 16/8/4 位表示，省 2×–8× 存储与显存带宽 |
| **Per-Channel & 混合精度头** | 逐通道各自算缩放系数，防单个离群通道毁掉整层；主体用 INT8、敏感 `lm_head` 留 FP16，用 +10% 体积降 10× 误差 |

---

## 一、本课思维导图

```mermaid
flowchart LR
    C22["第22课: 安全导出与混合精度量化"]

    C22 --> SAFE["为什么禁用 .pt 改用 safetensors"]
    SAFE --> SF1[".pt 依赖 pickle 反序列化 -> 加载陌生权重可执行任意代码"]
    SAFE --> SF2["safetensors 纯二进制头+张量 -> 零拷贝 mmap 且 100% 安全"]
    SAFE --> SF3["manifest.json 绑定 SHA-256 (1 字节篡改即拒载) + 参考 Logit"]

    C22 --> QUANT["对称量化核心原理"]
    QUANT --> Q1["scale = max(|w|) / 127, q = clamp(round(w/scale), -127, 127)"]
    QUANT --> Q2["Per-Tensor 致命伤: 一个通道离群值把整层小通道压成全 0"]
    QUANT --> Q3["Per-Channel (按输出维 dim=0 独立 scale): 精准隔离离群通道"]

    C22 --> MIX["高阶选型: 混合精度输出头"]
    MIX --> MX1["主体大矩阵: INT8-PerChannel (压到约 1/4 体积)"]
    MIX --> MX2["1D Norm 与 Bias: 永久保留 FP32 (体积不到 0.1%, 极保稳定)"]
    MIX --> MX3["敏感输入层与 lm_head 输出头: 保留 FP16 -> 降 10x+ 绝对 Logit 误差"]
```

---

## 二、直观手算：一个离群值如何毁掉 Per-Tensor，以及为什么保输出头

假设某线性层只有 2 个输出通道（形状 `[2, 4]`）：
- 通道 0（精细小权重）：`[0.010, -0.020, 0.015, -0.010]`
- 通道 1（存在大离群值）：`[12.70, -6.35, 3.17, 0.00]`

1. **若用 Per-Tensor（全矩阵共用 1 个 `scale`）**：
   `scale = 12.70 / 127 = 0.10` → 通道 0 除以 `0.10` 得到 `[0.10, -0.20, 0.15, -0.10]`，四舍五入后全变成 **`[0, 0, 0, 0]`**——整条特征通道被彻底抹平！
2. **改用 Per-Channel（按输出维 `dim=0` 各自算 `scale`）**：
   - 通道 0：`scale_0 = 0.020 / 127 ≈ 0.0001575` → 量化为 `[64, -127, 95, -64]`，反量化误差 `< 0.0001`！
   - 通道 1：`scale_1 = 12.70 / 127 = 0.10` → 量化为 `[127, -64, 32, 0]`，与通道 0 互不干扰！
3. **为什么还要把 `lm_head` / 敏感输出头保留为 FP16？**
   中间层的微小量化误差会被残差平均与 RMSNorm 缓冲掉；但**最终输出头直接映射词表概率与价值估值**，量化噪声会被 Softmax 指数放大。把主体用 INT8、敏感头留 FP16，体积仅多 ~10%，却能将 `max_logit_err` 压低一个数量级！

---

## 三、完整纯函数「混合精度量化 + 安全交付包导出与校验」（`zero2hero/l5_quant_export.py`，0 `class`）

```python
import hashlib
import json
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file


def quantize_int8_per_channel(w_fp32):
    """按输出通道 (dim=0) 做对称 INT8 量化，严格映射到 [-127, +127] 保证 0 精确无偏移。"""
    w2 = w_fp32.detach().to(torch.float32).reshape(w_fp32.shape[0], -1)
    scale = w2.abs().amax(dim=1).clamp_min(1e-8) / 127.0
    q = torch.clamp(torch.round(w2 / scale[:, None]), -127.0, 127.0).to(torch.int8)
    return q.reshape(w_fp32.shape).contiguous(), scale.to(torch.float32).contiguous()


def dequantize_int8_per_channel(q_int8, scale_fp32):
    """逐通道反量化还原为 FP32，供高精度校核或混合计算使用。"""
    view_shape = [q_int8.shape[0]] + [1] * (q_int8.ndim - 1)
    return q_int8.to(torch.float32) * scale_fp32.to(torch.float32).view(*view_shape)


def pack_quantized_state(params, scheme="mixed_int8_fp16head", sensitive_keys=("lm_head", "tok_emb")):
    """按选定方案打包张量字典（克隆脱离内存共享，彻底规避 safetensors tied-weight 报错）。"""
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
    """流式计算文件 SHA-256 摘要，用于 1 字节篡改拦截。"""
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

## 四、四种量化导出方案实测选型对照表（5.5M Mini-GPT 参考）

| 量化方案 | 文件体积压缩比 | Top-1 预测一致率 | 最大绝对 Logit 误差 | 适用场景推荐 |
|---|---:|---:|---:|---|
| `fp32`（基线） | `1.0×` | `100.0%` | `0.0000` | 训练断点、黄金参考基准 |
| `fp16` | `2.0×` | `100.0%` | `~0.001` | 显存充裕、对概率校准极其严苛 |
| `int8_per_channel`（全量） | **`3.8×`** | `98.5%` | `0.15 ~ 0.45` | 极致压缩且仅看 Top-1 贪心排序 |
| **`mixed_int8_fp16head`（推荐）** | **`3.3×`** | **`99.8%+`** | **`0.01 ~ 0.03`** | **生产交付默认首选（体积与精度双赢！）** |

---

## 五、常见踩坑与排雷表

| 常见坑 | 表现症状 | 根因与修复手段 |
|---|---|---|
| 用 `torch.load(path)` 加载网友权重 | 存在任意代码执行（RCE）安全后门 | 生产分发一律走 `safetensors` + `manifest.json` SHA-256 校验 |
| 权重绑定（`tok_emb` 与 `lm_head` 共享内存）直接导出 | `save_file` 报错 `Some tensors share memory` | 导出前显式 `.clone()`（或只存一份并在 `manifest` 标 `tied=true`） |
| 把 1D RMSNorm 权重也量化成 INT8 | 压缩体积不到 0.1%，却引发全层方差漂移 | 铁律：`ndim < 2` 的 1D 归一化与偏置参数**永久保留 FP32** |
| 未把 `reference_check` 写进 `manifest.json` | 迁移到 Rust / C++ / ONNX 引擎后发现输出全歪却找不到哪层错 | 固定种子输入 + 参考 Logit 随包同行，跨语言引擎第一条单测即对齐它 |

---

## 六、本课自测题

1. **安全题**：如何用 3 行代码写一条单元测试，证明 `load_and_verify_safe_bundle` 能 **100% 拦截 1 字节篡改**？
   - *参考要点*：复制导出目录到临时路径，以 `r+b` 打开 `model.safetensors`，将最后一个字节与 `0x01` 异或写回，再断言调用 `load_and_verify_safe_bundle` 必然抛出 `ValueError("SHA-256 mismatch...")`。
2. **数值题**：如果一个权重矩阵的每个输出通道全都是 `0.0`，`quantize_int8_per_channel` 里为什么必须写 `.clamp_min(1e-8)`？
   - *参考要点*：防止全零通道算出 `scale = 0.0`，随后 `w2 / scale` 产生 `0.0 / 0.0 = NaN` 污染整个量化权重文件。
3. **工程题**：同样压缩到 INT8，为什么说「权重量化（Weight-Only INT8）」比「激活也量化（W8A8）」对小白部署更友好？
   - *参考要点*：权重是静态已知的，离线算好每通道 `scale` 即可直接省 75% 显存与带宽；而激活值随用户输入动态变化且常出现超大离群通道（Outlier），W8A8 需要校准集与 SmoothQuant 等复杂平滑技巧。
