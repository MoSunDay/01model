# 第六课（L5）· 系统算账、量化导出与毕业实战部署（TODO #21 – #24）

> **本课目标**：打通模型训练的最后一公里——能随手算出训练与推理显存账本、能安全导出并量化权重（含 `FP16 / INT8 / 混合精度输出头` 工程选型）、能零黑盒手写 **KV-Cache 增量解码**实现 3×+ 推理提速，最终用一个端到端毕业实战串联全部 6 阶段。

---

## 一、本课知识思维导图

```mermaid
flowchart LR
    L5["L5 系统算账、量化与毕业部署"]

    L5 --> T21["#21 显存账本与 Checkpointing"]
    T21 --> T21a["训练四件套: 参数 + 梯度 + AdamW态 + 激活值"]
    T21 --> T21b["为什么全参FP32+AMP约需 16~18 Bytes/参数"]
    T21 --> T21c["Activation Checkpointing: 用33%重算换70%激活显存"]
    T21 --> T21d["推理显存: 权重 + KV-Cache (2*L*B*T*D*bytes)"]

    L5 --> T22["#22 安全导出与混合精度量化"]
    T22 --> T22a["safetensors (防pickle执行漏洞) + SHA256防篡改"]
    T22 --> T22b["FP16 (2x压缩, 保Logit标度) vs INT8-PerChannel (4x)"]
    T22 --> T22c["混合精度输出头: 主体INT8 + 敏感头FP16 降10x+误差"]
    T22 --> T22d["参考Logit校验向量 + 1字节篡改100%拦截"]

    L5 --> T23["#23 极简推理运行时与采样台"]
    T23 --> T23a["Prefill (并行处理Prompt) vs Decode (逐Token增量)"]
    T23 --> T23b["KV-Cache 缓存历史 K/V + RoPE pos_offset 递增"]
    T23 --> T23c["采样三件套: Temperature + Top-K + Top-P (Nucleus)"]
    T23 --> T23d["数值对齐: 与无Cache全量重算误差 < 1e-4"]

    L5 --> T24["#24 端到端毕业实战闭环"]
    T24 --> T24a["选定垂直任务串联 L0->L5 全链路"]
    T24 --> T24b["一键离线复现脚本 + 真实成绩单 JSON"]
    T24 --> T24c["进阶衔接: DynaReason / XianArena / ORLM"]
```

---

## 二、TODO #21 · 显存四件套精确算账与 Activation Checkpointing

### 1. 小白必背的「混合精度训练显存速算公式」
设模型总参数量为 $P$（例如 $P = 1\text{B} = 10^9$），使用标准 **AMP（BF16/FP16 计算）+ FP32 AdamW**：
1. **模型权重**：FP32 主权重 `4P` + 半精度副本 `2P` ≈ **`6P` Bytes**；
2. **梯度**：FP16/FP32 梯度 ≈ **`2P ~ 4P` Bytes**；
3. **AdamW 优化器状态**（一阶动量 `m` + 二阶矩 `v`，必须 FP32）：`4P + 4P` = **`8P` Bytes**（**最大头！**）；
   - **静态显存合计**：仅模型+优化器就约占 **`16P ~ 18P` Bytes**（1B 模型全参微调光静态就要 ~18 GB！这也是为什么 LoRA 冻结主权重、只给 2% 参数建 `m/v` 能省掉 80% 静态显存）；
4. **前向激活值（动态大头，随 `B` 与 `T` 暴涨）**：
   - 未开 FlashAttention 时注意力矩阵占 `O(L · B · H · T^2)`；开启后降为线性 `O(L · B · T · D)`，每层约需缓存 Norm、QKV、SwiGLU 中间张量。

### 2. Activation Checkpointing（时间换空间的精确原理）
- **常规做法**：前向时把全部 $L$ 层的中间激活都塞在显存里等反向使用；
- **Checkpointing 做法**：前向时**只保留每层入口的 `x`**（其余中间张量算完即扔），反向传播回到该层时**临时重跑一遍前向**再算梯度（`torch.utils.checkpoint.checkpoint(block_fn, x, use_reentrant=False)`）；
- **性价比**：多花约 **~30% 计算时间**，换来 **60%~80% 激活显存削减**，让消费级单卡能训 4× 更长序列！

---

## 三、TODO #22 · `safetensors` 安全导出与量化实现细节

### 1. 为什么生产交付禁止直接发 `.pt` / `.pth`？
PyTorch 的 `.pt` 底层用 Python `pickle`，加载来路不明的 `.pt` 可以执行任意恶意代码！规范交付必须采用 **`safetensors` + `manifest.json`**：
- `model.safetensors`：纯二进制张量头+连续数据块，支持零拷贝 `mmap` 瞬间加载且 100% 安全；
- `manifest.json`：记录 `arch_version`、每张量量化方案、`artifact_sha256`（加载前先算文件 SHA-256，篡改 1 字节立即拒载）以及固定种子输入下的 **参考 Logit 校验向量**（用于跨 Python/Rust/C++ 引擎对齐）。

### 2. 对称逐通道 INT8 与「混合精度输出头」实现细节
```python
def quantize_tensor_int8_per_channel(w_fp32):
    # 按第 0 维（每个输出通道）单独求绝对最大值，比全局单 scale 精度高一个数量级！
    w2 = w_fp32.reshape(w_fp32.shape[0], -1)
    scale = w2.abs().amax(dim=1).clamp_min(1e-8) / 127.0       # [C_out]
    q = torch.clamp(torch.round(w2 / scale[:, None]), -127, 127).to(torch.int8)
    return q.reshape(w_fp32.shape).contiguous(), scale.to(torch.float32)

def dequantize_tensor_int8(q, scale):
    view_shape = [q.shape[0]] + [1] * (q.ndim - 1)
    return q.to(torch.float32) * scale.view(*view_shape)
```
- **高阶实战秘诀（源自 DynaReason FM-7 实证）**：
  - 纯 `INT8-PerChannel` 虽可将体积压到 ~1/4、Top-1 排序基本不掉，但少数异构输入层或最终读出头（`lm_head` / 价值头）量化后会把绝对 `max_logit_err` 放大 10×+；
  - **混合精度保护策略**：主体大矩阵用 `INT8-PerChannel`，仅把 1D 参数（Norm/Bias）保留 `FP32`、最敏感的输入瓶颈/输出读出头保留 `FP16`——体积只增加 ~10%，却能把绝对 Logit 误差压低一个数量级，安全用于概率采样或搜索估值！

---

## 四、TODO #23 · 手写 KV-Cache 增量解码与采样控制台

### 1. Prefill vs Decode：为什么没有 KV-Cache 推理慢如蜗牛？
- **无 Cache 暴力生成**：生成第 `t` 个字时，把 `[0..t-1]` 全重新算一遍，`T` 个字总计算量是 $O(T^2)$ 次矩阵乘；
- **KV-Cache 核心思想**：历史 Token 的 Key 和 Value 永远不会再变！
  - **Prefill 阶段（第 1 步）**：一次性并行处理整段 Prompt（长度 $T_p$），把每层算出的 `(K_layer, V_layer)`（形状 `[B, H, T_p, Dh]`）存进列表 `kv_cache`；
  - **Decode 阶段（后续每步）**：**每次只输入新生成的 1 个 Token（`[B, 1]`）**，算出它的 `q_new, k_new, v_new`：
    1. **致命坑（RoPE 位置偏移 `pos_offset`！）**：给 `q_new, k_new` 加 RoPE 时，**位置索引必须是当前绝对位置 `pos_offset = cached_len`，绝不能从 0 开始**！否则位置全乱、瞬间吐乱码；
    2. 拼接更新缓存：`k_all = cat([k_past, k_new], dim=2)`，`v_all = cat([v_past, v_new], dim=2)`；
    3. 计算 `q_new @ k_all^T`（`[B, H, 1, L_all]`，因为只有 1 个最新查询，此时**不需要因果掩码**！）。

### 2. 采样三件套（精确执行顺序不能乱！）
给定最后一步 `logits: [V]`：
1. **Temperature 缩放**：`logits = logits / max(temp, 1e-5)`（`temp → 0` 趋近贪心确定性；`temp > 1` 更发散）；
2. **Top-K 截断**：只保留得分最高的 `K` 个词，其余置 `-inf`；
3. **Top-P（Nucleus 核采样）**：按降序计算累积概率 `cumsum(softmax(logits))`，剔除累积超过 `P`（如 `0.9`）的尾部低概率长尾词（**务必保留第 1 个最高概率词防全被砍光**）；
4. **多项式采样**：`next_id = torch.multinomial(softmax(filtered_logits), num_samples=1)`。

### 3. KV-Cache 黄金验收单测
给定同一 Prompt，先用**无 Cache 全量重算**贪心生成 32 个 Token，再用 **KV-Cache 增量解码**生成 32 个 Token，断言：**32 个 Token ID 100% 逐位一致，且每步 Logit 最大绝对误差 `< 1e-4`**！

---

## 五、TODO #24 · 毕业实战闭环与一键复现验收标准

把 L0–L5 串成你的第一个完整个人大模型作品（例如：离线个人算术/规则问答微助手）：
1. **输入**：一份自己设计并清洗去重的微型领域语料 + 指令/偏好/可验证推理题集；
2. **标准 7 步通关流水线**（对应一键脚本 `scripts/run_zero2hero_capstone.sh`）：
   - `Step 1`：跑环境自检 + 训练 BPE 分词器（100% 无损往返）；
   - `Step 2`：建立 Eval-First 裁判 + 泄漏扫描 + 最差尾部门禁；
   - `Step 3`：Packing + 单卡预训练 `mini (5.5M)` 底座（保存断点并验证续训一致）；
   - `Step 4`：Loss Masking + LoRA 指令微调 + 约束工具调用（100% 合法输出）；
   - `Step 5`：GRPO/RLVR 自探索 + 反事实翻转验证 + 双门禁锁定最终 Checkpoint；
   - `Step 6`：导出 `safetensors` + SHA-256 防篡改 + FP16/INT8 混合头量化评测；
   - `Step 7`：启动手写 KV-Cache 交互终端，现场对话展示，输出真实成绩单 JSON！

---

## 六、全课程收官与进阶方向
> 恭喜走完 **LLM-Zero2Hero（L0 → L5）**！当你亲手写过梯度、修过崩盘、算过显存、跑过 SFT/LoRA/GRPO、导出过量化模型并手写了 KV-Cache 后，任何主流大模型论文与框架在你眼里都不再是黑盒。
- **进阶路线 1（动态外挂知识新范式）**：进入 `DynaReason`（`pg-01M9JSYT7BSS4FS9RSP62FPD9E`），探索如何用 5M 永久冻结循环底座 + 外挂知识库毫秒编译动态权重（`opt=0`），从根源打破静态权重记不住易变规则的天花板；
- **进阶路线 2（生产极致推理与集群）**：进入 `ORLM`（V100 原生 Zig+CUDA 推理引擎）与 `k3as`（多机 GPU 调度），把今天 300 行的 Python 推理原型推进到生产级极致吞吐。
