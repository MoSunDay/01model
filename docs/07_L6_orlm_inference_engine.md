# 第七课（L6 工业级推理篇）· 训练交接给 ORLM：从 Python 原型到 Zig + CUDA 生产推理框架

> **本课定位**：`LLM-Zero2Hero（01model）` 与 **`ORLM`（Pure Zig 0.14 + Volta `sm_70` CUDA 推理框架）** 的联合实战桥梁课。
> **学完你能彻底贯通**：① **训练框架（`01model`）**与**推理框架（`ORLM`）**的清晰分工与 4 件套交接契约；② 你在第 5–23 课手写的每一段 Python 原型，如何 **1 对 1 演进**成 `ORLM` 里能把 Tesla V100 跑满 **237 tok/s** 的生产级 Zig + CUDA 引擎；③ 彻底理解 **PagedAttention、FP8 融合算子、CUDA Graph（-99.1% 核发射）、Adaptive MTP 投机解码、Continuous Batching 与三级 `cache_salt` 前缀缓存**六大现代推理加速核心技术。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **mmap（内存映射零拷贝）** | 直接把磁盘上几十 GB 模型权重映射成内存地址按需读取，避免重复拷贝撑爆系统内存 |
| **GEMM vs GEMV** | GEMM = 矩阵×矩阵（Prefill 阶段，吃满 GPU 算力）；GEMV = 向量×矩阵（Decode 阶段，被显存搬运带宽卡脖子） |
| **PagedAttention（分页注意力）** | 像操作系统虚拟内存一样把 KV-Cache 切成固定 **16 字/页**按需分配，彻底消灭高并发显存碎片 |
| **CUDA Graph（计算图录屏）** | 启动时预先把几百个 CUDA 核录成一键宏，推理时 1 次发射轰完，把核发射次数从 ~797 砍到 6 次（-99.1%） |
| **Adaptive MTP（无损投机解码）** | 超快草稿头先连猜 2–5 词，主模型 1 步同时验证批改——数学 100% 无损，并在线自适应调猜词长度提速 +43% |
| **Continuous Batching** | 迭代级连续批处理：多用户请求随到随插队、答完即释放，并发共享 1.0× 权重读取带宽 |
| **`cache_salt` 三级卸载** | 给多轮对话贴会话标签，历史 KV 在 `GPU 显存 ↔ 锁页内存 ↔ NVMe 硬盘` 自动热冷搬家，多轮命中率 99.65% |

---

## 一、全局分工思维导图：训练侧（01model）× 推理框架（ORLM）

```mermaid
flowchart LR
    TRAIN["训练侧: LLM-Zero2Hero (Python / PyTorch)"]
    CONTRACT["标准交付契约 (4件套)"]
    ENGINE["推理框架: ORLM (Zig 0.14 + Volta CUDA)"]

    TRAIN --> T1["L0-L2: 梯度 / BPE / Mini-GPT / 预训练"]
    TRAIN --> T2["L3-L4: SFT / LoRA / DPO / GRPO / 反事实"]
    TRAIN --> T3["L5 #22-#23: safetensors 量化 + Python KV-Cache 原型"]

    T3 --> CONTRACT
    CONTRACT --> C1["权重: model.safetensors 或 GGUF (零 pickle)"]
    CONTRACT --> C2["架构配置: config.json (层数 / GQA / RoPE theta)"]
    CONTRACT --> C3["词表与模板: tokenizer.json + ChatML 规则"]
    CONTRACT --> C4["验收锚点: manifest SHA-256 + 黄金 Reference Logit"]

    CONTRACT --> ENGINE
    ENGINE --> E1["加载与内存: mmap 零拷贝 + Host-RAM 预烘焙 + 快速热切"]
    ENGINE --> E2["核心算子: FP8 Block-128 GEMV + SMEM LUT + INT4 草稿头"]
    ENGINE --> E3["显存管理: PagedAttention (16 tok/页) + FP8 KV + QSA 稀疏"]
    ENGINE --> E4["极致提速: CUDA Graph (-99.1%发射) + Adaptive MTP 投机解码"]
    ENGINE --> E5["在线服务: Continuous Batching + 三级 cache_salt + OpenAI SSE"]
```

---

## 二、为什么要把「训练」和「推理」拆成两套框架？

很多小白刚训完模型会问：“我用第 23 课的 PyTorch + KV-Cache 不就能对话了吗，为什么工业界还要专门写 `ORLM`（或 vLLM / SGLang / llama.cpp）这样的推理框架？”

我们在第 23 课在 V100 上跑 `l5_kv_runtime.py` 时，其实**已经亲手撞到了 4 堵生产高墙**：
1. **Python 核发射墙（Launch Overhead）**：Decode 每步只算 1 个 Token，PyTorch 每层要从 Python 发射十几个微小 CUDA Kernel，GPU 算力大部分在干等 CPU 派发指令！
2. **显存带宽墙（Memory-Bandwidth Bound）**：Decode `batch=1` 时，每生成一个字都要把整份几十 GB 权重从 HBM2 显存搬进计算单元一次，搬完只算 1 个词，算力利用率不到 2%！
3. **显存碎片墙（KV Fragmentation）**：教学版 `torch.cat([k_past, k_new])` 要求整段历史 KV 必须连续存放；高并发多用户长度各异时，连续预分配会浪费 60%+ 显存，动不动 OOM！
4. **多轮重复算墙（Redundant Prefill）**：用户发第 10 轮对话时，前 9 轮 8,000 个 Token 如果每次从头 Prefill，首字延迟（TTFT）动辄 8 秒以上！

**分工原则一句话总结**：
- **`01model`（Python / PyTorch）负责「灵活试错、求导训练、对齐与导出」**——训练是吞吐密集的大 Batch 计算，PyTorch 动态图与自动求导最趁手；
- **`ORLM`（Zig + CUDA）负责「零开销运行、压榨显存带宽、高并发服务」**——推理不需要反向传播，去掉 Python 解释器与框架包袱，直接面向硬件极限！
- 更巧的是：**`ORLM` 和 `01model` 遵循完全一致的「纯数据结构 + 顶层自由函数、0 `class`、严格控制单文件行数」设计哲学**，学完本课代码，你可以直接无缝读懂 `ORLM` 源码！

---

## 三、从 `01model` 到 `ORLM`：八大核心技术 1 对 1 演进全景表

下面把你在 L1–L5 亲手写过的每一块 Python 积木，精确映射到 `ORLM` 的生产级 Zig/CUDA 实现：

| 技术模块 | `01model` 教学原型（Python） | `ORLM` 生产推理框架（Zig + CUDA） | 解决了什么生产瓶颈 & 实测收益 |
|---|---|---|---|
| **1. 安全权重加载** | `l5_quant_export.py`（`safetensors` + SHA-256 `manifest`） | `src/format/safetensors.zig`（多 shard 零拷贝 `mmap`）+ `src/model/host_slab.zig`（`MADV_HUGEPAGE` 预烘焙） | 杜绝 pickle 风险；多模型常驻系统 RAM、丢弃页缓存防 2× 内存膨胀，切模型指针重定位 `< 0.1 ms` |
| **2. 量化与计算核** | `l5_quant_export.py`（逐通道 INT8 先反量化回 FP32 再算） | `cuda/fp8/fp8_gemv.cu`（FP8 Block-128 + 512B SMEM 查表 + `__hfma2` 融合 GEMV）+ `int4_lm_head.cu` | 绝不把大矩阵反量化写回 HBM2！片上寄存器边解边算，在 V100 跑出 **670–982 GB/s** 接近 HBM2 极限 |
| **3. KV-Cache 显存** | `l5_kv_runtime.py`（`torch.cat` 连续大张量拼接） | `src/cache/kv_pool.zig`（`PagedKvPool` **16 tok/页** FP8 KV）+ `cuda/attention/paged_decode.cu` | 像操作系统虚拟内存分页一样消除碎片，单张 32G V100 塞进 **145K tokens**，2 卡 **312K tokens** |
| **4. 消除核发射开销** | 第 23 课撞墙：Python 逐层循环发射 Kernel | `src/model/cuda_graphs.zig`（`warmupGraphs` 启动预捕获 76 张计算图 + 设备端 `pos_dev/kv_len_dev`） | 单步 CUDA Kernel 发射从 **~797 次 → 6 次（-99.1%）**，消除冷启动抖动 |
| **5. 打破带宽墙（吐字加速）** | `l5_kv_runtime.py` 每步只解 1 个 Token | `src/sampling/adaptive_mtp.zig`（MTP 投机解码 `draft=1..5` + 几何生存 MLE 在线调长度） | 1 次目标前向并行验证多词，数学上**100% 无损**！中文推理提速 **+43.3%**，35B MoE 飙至 **237 tok/s** |
| **6. 并发吞吐调度** | 单请求串行生成 | `src/server/scheduler.zig` + `batch_policy.zig` + 批处理注意力核（`--max-batch 4`） | `B` 个用户共享 **1.0× 权重读取带宽**，4 并发吞吐提升 **+51.6%**，`p95` 延迟下降 **35.4%** |
| **7. 采样管线** | `l5_kv_runtime.py`（`Temp → Top-K → Top-P` 保第 1 词） | `src/sampling/sampler.zig`（`buildFilteredDist` 含 `min_p` + 无损投机拒绝采样 `DraftVerifyResult`） | 零 Python 循环开销，同时支持贪心精确校验与 `temp > 0` 无损投机采样 |
| **8. 多轮前缀缓存与服务** | 单次终端打印 + UTF-8 流式缓冲 | `src/cache/salt/`（`GPU VRAM ↔ Pinned RAM ↔ NVMe` 三级 `cache_salt`）+ `src/server/http.zig` | 8.3K 长对话换出/恢复 `< 200 ms`，前缀命中 **99.65%**（Prefill **13.7× 提速**），原生 OpenAI SSE + Prometheus `/metrics` |

---

## 四、深入读懂三大生产杀手锏（用小白语言讲透底层原理）

### 1. PagedAttention（`kv_pool.zig` + `paged_decode.cu`）：给 KV-Cache 装上「操作系统分页表」
- **教学版痛点**：你不知道用户最终会生成 20 个字还是 4000 个字。按最大长度连续预分配显存浪费惊人；按步 `torch.cat` 又会频繁申请拷贝、留下满地碎块。
- **ORLM 做法**：把 GPU 空闲显存预先切成固定大小的物理页（**每页 16 个 Token**，并用 **FP8 E4M3** 把每页体积再砍一半），用 `free_stack` 栈 $O(1)$ 分配/归还；每个请求只维护一张极小的逻辑页表 `page_table[logical_page] -> physical_page`！
- **更狠的硬件协同（`paged_decode.cu`）**：6 个 Warp 协作一次性把整页 16 个 Token 的 FP8 KV 通过 **512 字节片上 Shared Memory 查表**解压到 `s_k / s_v`，让同组 GQA 的 6 个头 × 4 个 MTP 候选词**一次读取复用 24 次**！

### 2. CUDA Graph + 设备端参数化（`cuda_graphs.zig`）：把 797 道菜谱录成 1 键宏
- 常规执行时，每生成一个 Token，CPU 都要按顺序喊 797 次 CUDA 驱动“发射 RMSNorm…发射 GEMV…发射 RoPE…”。
- **ORLM 做法**：在服务启动时用 `warmupGraphs()` 把整段前向流水线预先“录屏”成静态 CUDA Graph（Qwen4 共 76 张图，仅耗时 `168 ms`）；同时把每步唯一会变动的 `pos`、`kv_len` 放进 GPU 显存上的整型变量 `pos_dev / kv_len_dev`，重放前只改写这几个整数，然后 **1 次 `cudaGraphLaunch`** 轰完整个阶段，把 797 次发射压成 **6 次（-99.1%）**！

### 3. Adaptive MTP 投机解码（`adaptive_mtp.zig`）：先让轻量草稿猜 5 步，主模型 1 步全批改
- Decode 之所以慢，是因为搬运 30B 权重只算 1 个词（`M=1`）和同时算 6 个词（`M=6`）的耗时几乎一样（V100 上 `17.5 ms` vs `23.4 ms`）！
- **ORLM 做法**：用极快的草稿头（`int4_lm_head.cu` 仅耗时 `344 µs`）先连猜 $d$ 个词，再把这 $1 + d$ 个词拼成一个微批次交主模型 **1 次前向同时批改**——猜中全收，猜错从错位处精准修正，数学上与主模型逐字自回归 **100% 同分布（零精度损失）**！
- **Adaptive 精髓**：写代码时好猜（接受率高），控制器自动把 $d$ 拉满到 `5`；写发散中文散文时难猜，在线几何生存 MLE（`p_hat = ema_succ / ema_trials`）自动计算 $\max_d \frac{E[\text{tokens}(\hat{p}, d)]}{\text{cost}(d)}$，动态把 $d$ 收窄到 `2~3` 省下无效草稿算力，实测中文推理反超固定 `d=5` 高达 **+43.3%**！

---

## 五、训练 → ORLM 推理上线：端到端工程交接与运行速查

### 1. 交接检查清单（训练工程师交给推理框架前必验 4 项）
1. **权重格式与安全**：导出标准多 shard `safetensors`（或 `GGUF`）+ `SHA-256`；确保所有敏感头（如 `lm_head`）精度与配置一致；
2. **结构元数据齐全**：`config.json` 明确写出 `num_hidden_layers`、`num_attention_heads`、`num_key_value_heads`、`rope_theta`、`rms_norm_eps`、`vocab_size`；
3. **Tokenizer 与模板对齐**：`tokenizer.json` + 特殊控制符 ID（`<eos>`, `<think>`, `<tool>`）与训练 SFT/GRPO 阶段 **100% 一致**；
4. **跨引擎数值对拍**：用第 22 课生成的 `reference_check` 黄金向量做首条跨框架验收——在 `ORLM` 里跑 `orlm verify` 贪心生成，验证与 PyTorch 参考实现逐 Token 一致！

### 2. ORLM 真实构建、启动与 12 门禁巡检命令
```bash
# 1. 在无 GPU 机器上秒跑 Zig 纯 CPU 单元测试（分词、模板、采样器、Adaptive MTP、分页策略）
zig build test -Dcpu_only=true

# 2. 在 V100 GPU 主机上编译自定义 CUDA 核 + ReleaseFast 原生引擎
make -C cuda -j8 && zig build -Doptimize=ReleaseFast

# 3. 启动生产级推理服务（2 卡流水线并行 + MTP-5 + CUDA Graph + Continuous Batching + 三级前缀缓存）
./zig-out/bin/orlm serve \
  -m /opt/models/Qwen4-35B-A3B-FP8 \
  --gpus 0,1 --host 0.0.0.0 --port 9001 \
  --host-ram-gb 28 --max-contexts 10 \
  --mtp-draft 5 --adaptive-mtp --cuda-graph --max-batch 4 \
  --spill-dir /opt/orlm/spill/qwen4

# 4. 发起带 cache_salt 多轮复用的 OpenAI 兼容流式请求
curl --noproxy '*' http://127.0.0.1:9001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B-FP8","cache_salt":"lesson-demo-1","stream":true,"messages":[{"role":"user","content":"用三句话解释 PagedAttention"}]}'

# 5. 运行 12 门禁自动化巡检（健康度 / 准确度+SSE / 5.8K 长文大海捞针 / 前缀命中 / 4并发压测 / Prometheus 指标）
python3 scripts/orlm_patrol.py --endpoints http://127.0.0.1:9001 --concurrency 4
```

---

## 六、本课自测题

1. **架构题**：在第 23 课中，为什么我们在 V100 GPU 上跑 Python 版小模型 KV-Cache 时发现加速比不明显，而 `ORLM` 用了哪项技术把每步 Kernel 发射削减了 `99.1%`？
   - *参考要点*：小模型单步 Decode 被 Python/CUDA 逐核发射延迟（Launch Overhead）主导；`ORLM` 通过 `cuda_graphs.zig` 启动预捕获静态计算图，并把每步变动的 `pos / kv_len` 改成 GPU 设备端参数（`pos_dev / kv_len_dev`），把 ~797 次核发射合并成 6 次图重放。
2. **算法题**：既然 MTP 投机解码需要一个额外草稿头去“猜词”，为什么说它在 `temperature = 0`（贪心）和 `temperature > 0`（随机采样）下都是**数学严格无损**的？
   - *参考要点*：主模型一次前向会算出每个位置的精确目标分布 $P_{\text{target}}$；贪心时逐位比对 `argmax(P_target) == draft_tok`，首个不符处直接替换为主模型词；采样时执行标准投机拒绝采样（`min(1, P_target / P_draft)` 接受，拒绝时从归一化残差分布 `max(0, P_target - P_draft)` 重采样），最终联合分布严格等于 $P_{\text{target}}$。
3. **系统题**：假设在线服务遇到 4 个用户同时提问，且其中 1 位老用户的 8K 上下文刚被挤出 GPU 显存，请说出 `ORLM` 里分别靠哪两大机制同时保住高吞吐与低首字延迟？
   - *参考要点*：① **Iteration-Level Continuous Batching**（`scheduler.zig`）让 4 个请求在 Decode 阶段共享 1.0× 权重 HBM2 读取带宽，吞吐提升 +51.6%；② **三级 `cache_salt` 卸载**（`src/cache/salt/`）在换出时将 8K KV/循环状态落入锁页主存（Pinned Host RAM），老用户回来时 `< 200 ms` DMA 恢复实现 99.65% 前缀命中，免去 8 秒冷 Prefill！
