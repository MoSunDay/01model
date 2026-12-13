# 第三课（L2）· 评测先行、数据工程与预训练（TODO #09 – #12）

> **本课目标**：建立「Eval-First + Data-Centric」专业训练观——**先立不可作弊的评测标尺，再洗数据，最后才跑预训练**。亲手完成单卡完整 Pre-training（含混合精度、梯度累积与确定性断点续训），并用受控消融画出自己的迷你 Scaling Law。

---

## 一、本课知识思维导图

```mermaid
flowchart LR
    L2["L2 评测先行与预训练"]

    L2 --> T9["#09 Eval-First 裁判套件"]
    T9 --> T9a["困惑度 PPL = exp(平均NLL)"]
    T9 --> T9b["分桶子任务 + 强制最差尾部门禁"]
    T9 --> T9c["训练/验证 N-gram 泄漏扫描"]
    T9 --> T9d["故障注入: 验评测器自己能否100%报警"]

    L2 --> T10["#10 数据工程与赛马实验"]
    T10 --> T10a["清洗: 乱码/过短/异常重复比例过滤"]
    T10 --> T10b["去重: 精确哈希 + MinHash/子串近似去重"]
    T10 --> T10c["Packing: 拼接+EOS切定长, 利用率>=98%"]
    T10 --> T10d["等算力赛马: 洗数据组 vs 脏数据调参组"]

    L2 --> T11["#11 完整预训练工程标配"]
    T11 --> T11a["混合精度 AMP: BF16优先 / V100用FP16+Scaler"]
    T11 --> T11b["梯度累积: 显存受限时等价放大Effective Batch"]
    T11 --> T11c["确定性断点续训: 存权重+优化器+步数+RNG态"]
    T11 --> T11d["周期固定Prompt快照观察从乱码到通顺进化"]

    L2 --> T12["#12 迷你 Scaling Laws 消融"]
    T12 --> T12a["单变量铁律: 锁seed / 锁数据hash / 同评测器"]
    T12 --> T12b["3档尺寸 × 3档Token预算受控矩阵"]
    T12 --> T12c["Chinchilla直觉: 数据与参数均衡放大最优"]
```

---

## 二、TODO #09 · Eval-First 离线评测与故障注入实现细节

### 1. 为什么必须“先写评测再写训练”？
没有防作弊标尺就开训，就像闭着眼睛开车。好的离线 Eval Harness（`zero2hero/l2_eval_harness.py`）必须同时测 4 件事：
1. **语言建模困惑度（PPL）**：$\text{PPL} = \exp\big(\frac{1}{N}\sum -\log P(x_t \mid x_{<t})\big)$。直觉理解：`PPL = 10` 相当于模型每一步在 10 个等可能候选字里猜。
2. **分桶子任务准确率 + 最差尾部门禁（Worst-Tail Gate）**：
   - 将验证集拆分为多个能力桶（如语法补全、算术、逻辑/规则跟随、长程指代），**不仅报全局均值，还强制报告 `min(bucket_acc)`**，杜绝“95% 均值掩盖某子能力 0% 塌缩”。
3. **训练/验证集泄漏审计**：提取验证集所有 8-gram 集合与训练集求交集，设定硬门槛（如 `overlap_rate < 0.5%`），超标直接 fail-closed 报错。
4. **不可篡改指纹**：报告 JSON 自动写入 `source_sha256`、`model_sha256`、`dataset_sha256` 与 `eval_mode(no_grad)` 断言（评估前后模型权重 SHA-256 逐字节一致）。

### 2. 评测器的自测（3 类必做故障注入）
- **注入 1**：往验证集故意拷贝 5% 训练样本 → 泄漏扫描器必须 100% 拦截；
- **注入 2**：构造 3 桶 100% + 1 桶 0%（均值 75%）→ 最差尾部门禁必须 100% 拦截；
- **注入 3**：在评测回调中偷偷对某参数加 `1e-6` → SHA-256 不变量门禁必须立即报错定位张量名。

---

## 三、TODO #10 · 数据清洗、去重与 Packing 实现细节

### 1. 最小可用数据清洗流水线（纯函数生成器）
1. **基础清洗**：规范化 Unicode（NFKC）、剔除控制字符、过滤长度过短（`< 32 chars`）或非目标字符比例过高的垃圾行；
2. **重复垃圾过滤**：剔除单行/单段内 N-gram 重复率 `> 40%` 的复读机文本（复读机数据极易把小模型训成死循环复读）；
3. **精确 + 近似去重**：按规范化文本 SHA-256 精确去重，再对文档级 5-gram 指纹做 Jaccard 近似去重（重复语料会让模型背诵而非泛化，且浪费有效 Token 预算）；
4. **多源配比采样**：为不同来源（故事/百科/代码/推理）显式指定采样概率权重，而不是“谁文件大就听谁的”。

### 2. Sequence Packing（为什么比 Padding 快且省？）
- **Naive Padding 的浪费**：把长短不一的样本都补 `<pad>` 到 `seq_len=512`，往往 40%~60% 的算力在算毫无意义的 `<pad>`！
- **Sequence Packing 实现细节**：
  - 将每条文档编码为 `[tok_1, ..., tok_m, <eos>]` 拼成一条连续长 Token 流（落盘为 `np.uint16` / `int32` 内存映射文件 `.bin`）；
  - 按固定窗口 `T + 1` 无缝切分，有效 Token 利用率直接拉到 **`>= 98%`**；
  - **进阶细节（防跨文档串味）**：极简版靠 `<eos>` 分隔；严谨版可在注意力掩码中增加 `doc_id[i] == doc_id[j]` 块对角掩码，彻底杜绝文档 B 的开头去注意文档 A 的结尾。

### 3. 「洗数据 vs 调超参」算力赛马设计
- 准备同一批基础语料，人为混入 25% 重复+乱码噪声构成「脏数据集」；
- 锁定完全相同的模型（`mini 5.5M`）和墙钟时间/总步数：
  - **A 组（调参党）**：在脏数据上搜索 4 组学习率/Weight Decay 取最优；
  - **B 组（数据党）**：默认超参，把时间花在清洗去重 + Packing；
- 结果直观对比验证集 PPL 与最差子任务分，让学生亲眼记住：**数据质量是第一杠杆**。

---

## 四、TODO #11 · 完整预训练循环的四大工程标配

### 1. 混合精度（AMP）避坑细节
- **BF16（A100 / RTX 30+/40+ 首选）**：指数位与 FP32 同宽（8 bit），几乎不会下溢，**无需 `GradScaler`**；
- **FP16（Tesla V100 / T4 必看）**：动态范围窄，极小梯度会下溢归 0，**必须搭配 `torch.cuda.amp.GradScaler()`**（放缩 Loss → 反传 → 反放缩梯度 → 溢出则自动跳过本步并调小 scale）；
- **铁律**：主权重（Master Weights）、优化器状态 `m/v`、RMSNorm 和 CrossEntropy Loss **始终保持 FP32**，只有矩阵乘前向/反传走半精度。

### 2. 梯度累积（Gradient Accumulation）精确写法
当单卡一次只能塞 `micro_batch = 8`，但你想达到 `effective_batch = 64`（`accum_steps = 8`）：
```python
# 关键：每个 micro-step 必须先除以 accum_steps，再 backward 累加梯度！
for micro in range(accum_steps):
    x, y = next_batch(stream, micro_batch, seq_len)
    with torch.autocast(device_type=dev_type, dtype=amp_dtype, enabled=use_amp):
        logits = gpt_forward(x, params, cfg)
        loss = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1)) / float(accum_steps)
    scaler.scale(loss).backward()

scaler.unscale_(opt)
grad_norm = torch.nn.utils.clip_grad_norm_(params.values(), max_norm=1.0)
scaler.step(opt)
scaler.update()
opt.zero_grad(set_to_none=True)  # set_to_none=True 比清零更省显存带宽
```

### 3. 确定性断点续训（为什么很多人的续训 Loss 会跳变？）
完整 Checkpoint 必须同时保存 5 样东西：
1. `params`（FP32 主权重）
2. `opt_state`（AdamW 的 `m/v/step`，不存它等于清空动量，续训 Loss 会瞬间暴跳！）
3. `scaler_state`（FP16 下的缩放因子）
4. `step` 与 `data_cursor`（数据流精确读取偏移，防重复读同一段数据）
5. `rng_state`（Python / NumPy / PyTorch CPU & CUDA 随机数状态）

---

## 五、TODO #12 · 迷你 Scaling Laws 与受控消融实现细节

1. **近似训练计算量公式**：密集 Transformer 单步前向+反向计算量约为：
   $$C \approx 6 \cdot N_{\text{non-emb}} \cdot D_{\text{tokens}} \text{ FLOPs}$$
   （前向约 $2ND$，反向对权重和输入求导约 $4ND$，合计 $6ND$）。
2. **受控实验纪律（铁律）**：
   - 固定全局随机种子、固定验证集 SHA-256、每次只变一个维度（`N` 或 `D`）；
   - 在等 FLOPs 预算下对比「大模型少数据（欠训练）」vs「中小模型足量数据（约 `D ≈ 20 * N` Chinchilla 经验甜点附近）」，让学生用自己的真实数据读懂为什么“训够 Token”比“盲目堆参数”更重要。

---

## 六、本课过关自检清单
- [ ] Eval Harness 通过 3/3 故障注入测试，自动输出最差桶准确率与 SHA-256；
- [ ] Packing 有效 Token 利用率 `>= 98%`，洗数据组在等算力赛马中击败脏数据调参组；
- [ ] 跑通单卡预训练，肉眼记录 Step 0 → 200 → 1000 → Final 的生成进化，且断点续训 50 步 Loss 误差 `< 1e-4`；
- [ ] 完成 3×3 迷你 Scaling 消融矩阵并产出等算力对比表。
