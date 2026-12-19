# 第七课（L6 工业级推理篇）· 训练交接给 ORLM：从 Python 原型到 Zig + CUDA 生产推理框架

> **本课定位**：`LLM-Zero2Hero（01model）` 与 **[`ORLM`](https://github.com/MoSunDay/orlm)（Pure Zig 0.14 + Volta `sm_70` / Turing `sm_75` CUDA 推理框架）** 的联合实战桥梁课；同时作为 **[`DynaReason v2`](https://github.com/MoSunDay/dynareason)**（冻结底座 + Ontology-MoE 动态外挂权重热重载）的原生推理引擎。
> **课堂学习笔记（Q&A）**：[25_l6_orlm_qa.md](qa/25_l6_orlm_qa.md)（含「2 词手算证明投机解码 `temp > 0` 100% 无损」「`< 200 ms` 三级 `cache_salt` 与锁页内存 PCIe DMA 原理」）
> **学完你能彻底贯通**：① 用「搬 3 GB 货花 `3.3 ms`、算 1 个字只花 `0.048 ms`」的物理算账，彻底明白为什么生产上线不能用 Python `for` 循环跑推理；② 手算透 **FP8 融合算子、PagedAttention（16 字/页）、CUDA Graph（797→6 次发射）、Adaptive MTP 投机解码（`237 tok/s`）与 Continuous Batching（4 人拼车共享 1 份带宽）** 五大硬核加速术；③ 拿到训练侧交接给 `ORLM` 的 4 件套验收清单与完整构建、压测命令。

---

## 零、先讲人话：本课核心黑话速查

> 读正文前花 30 秒扫一遍本课会用到的英文缩写与术语（完整跨阶段词典见 [00_jargon_glossary.md](qa/00_jargon_glossary.md)）：

| 术语 / 英文缩写 | 一句话大白话解释 |
|---|---|
| **mmap（内存映射零拷贝）** | 直接把硬盘里几十 GB 权重映射到内存地址按需读取，不用先整份拷贝进内存，防内存翻倍爆掉 |
| **GEMM vs GEMV** | GEMM = 矩阵×矩阵（Prefill 吃满 GPU 算力）；GEMV = 向量×矩阵（Decode 被显存搬运速度卡死） |
| **PagedAttention（分页注意力）** | 像操作系统分内存页一样把 KV-Cache 切成 **16 字/页**按需领用，彻底干掉高并发显存碎片 |
| **CUDA Graph（计算图录屏）** | 开机先把 ~797 个算子录成一键宏，推理时只发 6 次指令全轰完（核发射直砍 **-99.1%**） |
| **Adaptive MTP（自适应投机解码）** | 超快草稿头先连猜 2–5 字，主模型 1 步批改——**100% 数学无损**，按好猜/难猜自动调猜词长度 |
| **Continuous Batching** | 迭代级拼车：多用户请求随到随上车、答完即下车，多人共享 1 份权重显存搬运带宽 |
| **`cache_salt` 三级卸载** | 给对话贴会话盐标签，历史 KV 在 `GPU 显存 ↔ 锁页内存 ↔ NVMe` 自动冷热搬家，多轮命中 **99.65%** |

---

## 一、全局分工思维导图：训练侧（01model）× 推理框架（ORLM）

```mermaid
flowchart LR
    TRAIN["训练侧: 01model (Python / PyTorch)"]
    CONTRACT["标准交接契约 (4件套)"]
    ENGINE["推理框架: ORLM (Zig 0.14 + Volta CUDA)"]

    TRAIN --> T1["L0-L2: 梯度 / BPE / Mini-GPT / 预训练"]
    TRAIN --> T2["L3-L4: SFT / LoRA / DPO / GRPO / 反事实"]
    TRAIN --> T3["L5 #22-#23: safetensors 量化 + Python KV-Cache 原型"]

    T3 --> CONTRACT
    CONTRACT --> C1["权重: model.safetensors 或 GGUF (零 pickle)"]
    CONTRACT --> C2["结构配置: config.json (层数 / GQA / RoPE theta)"]
    CONTRACT --> C3["词表模板: tokenizer.json + 特殊控制符 ID"]
    CONTRACT --> C4["对拍锚点: manifest SHA-256 + 黄金 Reference Logit"]

    CONTRACT --> ENGINE
    ENGINE --> E1["加载: mmap 零拷贝 + Host-RAM 预烘焙 (<0.1ms 热切)"]
    ENGINE --> E2["算子: FP8 Block-128 融合 GEMV + 512B SMEM 查表"]
    ENGINE --> E3["显存: PagedAttention (16 tok/页) + FP8 KV"]
    ENGINE --> E4["提速: CUDA Graph (-99.1%发射) + Adaptive MTP (237 tok/s)"]
    ENGINE --> E5["服务: Continuous Batching + 三级 cache_salt + OpenAI SSE"]
```

---

## 二、掰开算透：用 5 笔小学物理账看懂现代推理框架

### 1. 为什么 Python 单字 Decode 慢到离谱？（V100 物理带宽账）

Tesla V100 有两项硬件上限：显存搬运带宽 **`900 GB/s`**，FP16 矩阵算力 **`125,000 GFLOP/s`**。现在拿一个每次激活 **`3B` FP8 权重（体积 `3 GB`）** 的 MoE 模型算单人吐字（`M = 1`）：
- **搬货时间**（把 3 GB 权重从显存搬进计算核）：`3 GB ÷ 900 GB/s ≈ 3.3 ms`；
- **算题时间**（只算 1 个新字，需 `2 × 3B = 6 GFLOP`）：`6 ÷ 125,000 ≈ 0.048 ms`！

**残酷真相**：显卡花 **`3.3 ms` 搬货，只花 `0.048 ms` 算题**——**`98.5%` 的时间芯片全在干等显存送货**！这就是第 23 课说 Decode 是「显存带宽密集（Memory-Bound）」的真正数字来源。下面 4 招，招招精准打在这笔物理账上：

### 2. 第一招：FP8 融合算子——把显存流量直接砍掉 `9×`！

- **教学版做法（先反量化再算）**：把 `1 GB` 量化权重读进来解成 `4 GB` FP32 写回显存，再读 `4 GB` FP32 做矩阵乘 → 显存总线来回折腾 **`9 GB`**！
- **`ORLM` 做法（`cuda/fp8/fp8_gemv.cu`）**：直接读 `1 GB` FP8 进芯片，用 **512 字节片上 Shared Memory 查表**现场解码、`__hfma2` 寄存器内边解边算直接出结果，**绝不把大矩阵写回显存** → 在 V100 上跑出 **`670–982 GB/s`**，几乎贴着 900 GB/s 物理极限飞！

### 3. 第二招：PagedAttention（16 字/页）——把 `96%` 显存浪费变 `94.5%` 利用率！

假设 4 个用户同时聊天，系统最大支持 `4096` 字，但 4 人当前实际只聊了 **`[100, 300, 50, 200]`** 字（合计 `650` 字）：
- **传统连续预分配**：不知道谁会写满，只能每人按最大长度圈地 → 占 **`4 × 4096 = 16,384` 格**，只用了 `650` 格，**白白浪费 `96%` 显存**！
- **`ORLM` 分页池（`src/cache/kv_pool.zig`，`16 字/页`）**：用完 16 字再领下一页！4 人分别领 `7 + 19 + 4 + 13 = 43` 页 = **`688` 格**，最多只浪费每条对话最后一页的零头（平均 8 字/人），利用率飙到 **`94.5%`**！叠加 FP8 KV，单张 32 GB V100 塞进 **`145K tokens`**，双卡塞进 **`312K tokens`**！

### 4. 第三招：CUDA Graph（`797 → 6` 次发射）——干掉 Python 喊话延迟！

第 23 课我们在 V100 上看到小模型用 Python 循环跑 KV-Cache 几乎没提速，根因就在这：
- 常规执行每吐 1 字，CPU 要依次向 GPU 喊 **`~797` 次**“发射 RMSNorm…发射 GEMV…发射 RoPE…”；哪怕每次喊话只耗 `10 µs`，光发号施令就要吃掉 **`~8 ms/字`**！
- **`ORLM`（`src/model/cuda_graphs.zig`）**：启动时花 `168 ms` 预先把 76 张前向图录成“一键宏”，把每步唯一会变的 `pos` 和 `kv_len` 放 GPU 显存里（`pos_dev / kv_len_dev`）；推理时改完这俩整数，**`6` 次重放**轰完一整步，核发射直降 **`-99.1%`**！

### 5. 第四招：Adaptive MTP 投机解码 + Continuous Batching——搬一次货多干几倍活！

既然搬一次 3 GB 权重，算 1 个字（`17.5 ms`）和顺便算 6 个字（`23.4 ms`）耗时几乎差不多，那就有两种“拼车白嫖”神技：
1. **纵向拼车（Adaptive MTP，自己连猜多步，100% 数学无损）**：
   - 超快 INT4 草稿头（仅耗 `344 µs`）先连猜 `d` 个字，主模型 **1 次前向同时批改**——猜中全收、猜错按残差分布补抽，与逐字生成 **100% 数学同分布**（2 词手算证明见 [25_l6_orlm_qa.md](qa/25_l6_orlm_qa.md)）！
   - **为什么必须 Adaptive（动态调 `d`）？** 算两笔期望账就懂：
     - **写代码好猜（单字命中率 `p = 0.85`）**：猜 `d = 5` 步，期望 1 步白赚 **`1 + 0.85 + 0.85² + 0.85³ + 0.85⁴ + 0.85⁵ ≈ 3.77` 个字**，吞吐飙至 **`237 tok/s`**！
     - **写散文难猜（单字命中率 `p = 0.40`）**：硬猜第 4、5 步命中率仅 `2.5%` 和 `1%`，纯属白算！Adaptive 控制器在线估计 `p_hat` 后自动把 `d` 收窄到 `2`，实测中文推理反超固定 `d = 5` 高达 **`+43.3%`**！
2. **横向拼车（Continuous Batching，4 人共享 1 份带宽）**：
   - 4 位用户同时 Decode 时，**依然只从显存搬 `1` 份权重**，顺便把 4 人的向量合成 `[4, D]` 一起乘完，实测 4 并发吞吐 **`+51.6%`**，`p95` 延迟反降 **`35.4%`**！

---

## 三、从 `01model` 到 `ORLM`：八大模块 1 对 1 演进全景表

| 技术模块 | `01model` 教学原型（Python） | `ORLM` 生产框架（Zig + CUDA） | 生产收益（V100 实测） |
|---|---|---|---|
| **1. 权重加载** | `l5_quant_export.py`（`safetensors` + SHA-256） | `src/format/safetensors.zig`（零拷贝 `mmap`）+ `host_slab.zig` | 杜绝 pickle；RAM 常驻热切 `< 0.1 ms` |
| **2. 量化算子** | `l5_quant_export.py`（INT8 反量化回 FP32） | `cuda/fp8/fp8_gemv.cu`（Block-128 + 512B LUT）+ `int4_lm_head.cu` | 边解边算不落显存，跑出 **670–982 GB/s** |
| **3. KV 显存** | `l5_kv_runtime.py`（`torch.cat` 连续拼接） | `src/cache/kv_pool.zig`（16 字/页 FP8 KV）+ `paged_decode.cu` | 单卡塞 **145K tokens**，双卡 **312K** |
| **4. 发射开销** | 第 23 课撞墙：Python 逐层发射 Kernel | `src/model/cuda_graphs.zig`（预录 76 图 + 设备端 `pos_dev`） | 核发射 **797 次 → 6 次（-99.1%）** |
| **5. 投机加速** | 每步只解 1 个 Token | `src/sampling/adaptive_mtp.zig`（MLE 在线调 `draft=1..5`） | 中文 **+43.3%**，35B MoE 达 **237 tok/s** |
| **6. 并发调度** | 单请求串行 | `src/server/scheduler.zig` + `batch_policy.zig`（`--max-batch 4`） | 4 并发吞吐 **+51.6%**，`p95` **-35.4%** |
| **7. 采样管线** | `l5_kv_runtime.py`（`Temp → Top-K → Top-P`） | `src/sampling/sampler.zig`（含 `min_p` + 无损投机拒绝采样） | 零 Python 循环，贪心/采样全无损 |
| **8. 前缀缓存** | 单次终端 UTF-8 流式打印 | `src/cache/salt/`（`VRAM ↔ RAM ↔ NVMe` 三级）+ `http.zig` | 多轮命中 **99.65%**（Prefill **13.7× 提速**） |

> **极佳的工程延续性**：[`ORLM`](https://github.com/MoSunDay/orlm)、[`DynaReason`](https://github.com/MoSunDay/dynareason) 与 `01model` 遵循同一套「纯数据结构 + 自由函数、0 `class`、文件控行」哲学，读完本课程 24 课后可直接无障碍阅读 [`MoSunDay/orlm`](https://github.com/MoSunDay/orlm) 与 [`MoSunDay/dynareason`](https://github.com/MoSunDay/dynareason) 源码！

### 延伸实战：`01model → ORLM → DynaReason v2` 动态权重热重载衔接

当业务规则或本体图谱（Ontology）高频变更时，可直接沿用本课的 `ORLM` 原生引擎挂载 [`DynaReason v2`](https://github.com/MoSunDay/dynareason) 编译产出的 `.dkw` / `.dkwp v2` 动态专家包（冻结 Tier-0 底座 `optimizer_steps == 0`）：
- 启动参数叠加 `--dynareason-hooks`、`--dynareason-dkw` 与 `--dynareason-abstain 0.75`；
- 线上通过 `/v1/dynareason/validate`（`nginx -t` 预检）→ `/v1/dynareason/reload`（CoW 增量分片上传 + 亚毫秒原子切换 + 在途排空）→ `/v1/dynareason/rollback`（16 代历史环 `O(1)` 瞬时回滚），实现无需重训、无需重启的丝滑知识热更新。

---

## 四、训练 → ORLM 上线：交接 4 件套与真实运行速查

### 1. 交接必验 4 件套（训练组交棒给推理组前逐条打钩）
1. **权重与指纹**：多 shard `safetensors`（或 `GGUF`）+ `SHA-256`（第 22 课），杜绝 `.pt`；
2. **结构配置**：`config.json` 写死层数、Q/KV 头数（GQA）、`rope_theta`、`rms_norm_eps`、`vocab_size`；
3. **分词与控制符**：`tokenizer.json` 与 `<eos> / <think> / <tool>` 特殊 ID 跟 SFT/GRPO 训练期 **100% 一致**；
4. **跨引擎黄金对拍**：拿第 22 课 `manifest.json` 的 `reference_check` 向量在 `ORLM` 里跑首条贪心校验，逐字一致才准放行！

### 2. ORLM 构建、上线与 12 门禁自动化巡检命令
```bash
# 1. 无 GPU 机器秒跑纯 CPU 单元测试（分词、模板、采样器、Adaptive MTP、分页策略）
zig build test -Dcpu_only=true

# 2. V100 主机编译自定义 CUDA 核 + ReleaseFast 原生引擎
make -C cuda -j8 && zig build -Doptimize=ReleaseFast

# 3. 启动生产推理服务（双卡流水线 + Adaptive MTP-5 + CUDA Graph + 4并发 + 三级前缀缓存）
./zig-out/bin/orlm serve \
  -m /opt/models/Qwen4-35B-A3B-FP8 \
  --gpus 0,1 --host 0.0.0.0 --port 9001 \
  --host-ram-gb 28 --max-contexts 10 \
  --mtp-draft 5 --adaptive-mtp --cuda-graph --max-batch 4 \
  --spill-dir /opt/orlm/spill/qwen4

# 4. 发起带 cache_salt 多轮复用的 OpenAI 兼容流式对话
curl --noproxy '*' http://127.0.0.1:9001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B-FP8","cache_salt":"lesson-demo-1","stream":true,"messages":[{"role":"user","content":"用三句话解释 PagedAttention"}]}'

# 5. 运行 12 门禁巡检（健康度 / 准确度+SSE / 5.8K 大海捞针 / 前缀命中 / 4并发压测 / Prometheus）
python3 scripts/orlm_patrol.py --endpoints http://127.0.0.1:9001 --concurrency 4
```

---

## 五、本课自测题

1. **物理算账题**：V100 显存带宽 `900 GB/s`、FP16 算力 `125 TFLOPS`，为什么说单人 Decode 搬一次 `3 GB` 权重算 `1` 个字时，GPU `98.5%` 的时间都在发呆？
   - *参考要点*：搬运 3 GB 权重耗时 `3 ÷ 900 ≈ 3.3 ms`，而算 1 个字（`6 GFLOP`）只需 `0.048 ms`；算力几乎闲置，真正瓶颈是显存带宽，因此“一次搬运顺便多算几词（MTP 纵向拼车 / Continuous Batching 横向拼车）”收益巨大。
2. **算术题**：为什么 Adaptive MTP 在遇到难猜的中文散文（单字命中率 `p = 0.40`）时，把猜词数从 `5` 缩到 `2` 反而比猜 `5` 步快 `+43.3%`？
   - *参考要点*：当 `p = 0.40` 时，连中 4 字的概率仅 `0.4⁴ = 2.5%`、连中 5 字仅 `1%`，多猜第 3~5 步几乎不可能被主模型接受，却白白拉长草稿与验证耗时；自动收缩到 `d = 2` 砍掉无效做功，单位时间产出的有效字数大幅反超。
3. **系统题**：4 位用户并发提问，且其中 1 位老用户的 8K 对话刚被换出显存，`ORLM` 靠哪两招同时保住高吞吐与低首字延迟？
   - *参考要点*：① **Continuous Batching** 让 4 路并发共享 1.0× 权重读取带宽（吞吐 `+51.6%`）；② **三级 `cache_salt` 卸载**把 8K 历史 KV 暂存锁页内存，老用户回来时 `< 200 ms` DMA 恢复实现 `99.65%` 命中（锁页内存 vs 普通 `malloc` 带宽账见 [25_l6_orlm_qa.md](qa/25_l6_orlm_qa.md)）！
