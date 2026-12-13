# 第五课（L4）· 强化学习对齐（DPO / GRPO）与反事实检验（TODO #17 – #20）

> **本课目标**：回答“为什么 SFT 永远受限于模仿老师的天花板”，亲手用纯函数实现 **DPO 偏好对齐**与前沿推理模型核心 **GRPO / RLVR（可验证奖励强化学习）**；通过故意撤掉 KL 锚点复现 **Reward Hacking 崩坏**，并用 **反事实规则翻转实验**彻底区分“真推理”与“背统计捷径”。

---

## 一、本课知识思维导图

```mermaid
flowchart LR
    L4["L4 强化学习对齐与反事实检验"]

    L4 --> T17["#17 零黑盒手写 DPO"]
    T17 --> T17a["成对数据: (prompt, y_win, y_lose)"]
    T17 --> T17b["冻结 Reference 模型提供基线 logP_ref"]
    T17 --> T17c["隐式奖励边距: beta * (ΔlogP_win - ΔlogP_lose)"]
    T17 --> T17d["beta 消融: 过小漂移 / 过大训不动"]

    L4 --> T18["#18 可验证奖励 GRPO / RLVR"]
    T18 --> T18a["同题采样 G 条候选轨迹 (Rollout)"]
    T18 --> T18b["确定性规则裁判打分: 对=+1 错=0 + 格式奖"]
    T18 --> T18c["组内归一化优势 A_i = (r_i - mean) / (std+eps)"]
    T18 --> T18d["PPO 裁剪目标 + KL 惩罚 -> 超越 SFT 老师"]

    L4 --> T19["#19 Reward Hacking 排雷 2"]
    T19 --> T19a["故障注入: 撤 KL + 漏洞代理奖 (如越长越加分)"]
    T19 --> T19b["崩坏症状: 代理分暴涨 / 输出退化为乱码复读"]
    T19 --> T19c["修复: KL 锚点 + 严密结果裁判 + 双门禁晋级"]

    L4 --> T20["#20 反事实与无关扰动检验"]
    T20 --> T20a["反事实对 (Rule, Rule_flip): 必须精准翻转决策"]
    T20 --> T20b["无关微扰 (Rule, Rule_irr): 输出必须零漂移"]
    T20 --> T20c["Paired CF Flip Loss 惩罚旧答案粘滞"]
    T20 --> T20d["对照: 纯 SFT 走捷径 vs CF 逼出真推理"]
```

---

## 二、TODO #17 · 零黑盒手写 DPO 偏好对齐实现细节

### 1. 核心公式直觉
给定同一提问 `x`，一个好回答 $y_w$（chosen）和一个差回答 $y_l$（rejected），再保留一份**永久冻结的 SFT 底座 $\pi_{\text{ref}}$**。先分别计算策略与参考模型在回答区上的对数概率之和 $\log \pi_\theta(y \mid x) = \sum_{t \in \text{resp}} \log P_\theta(y_t \mid x, y_{<t})$：
$$\Delta_w = \log \pi_\theta(y_w \mid x) - \log \pi_{\text{ref}}(y_w \mid x), \quad \Delta_l = \log \pi_\theta(y_l \mid x) - \log \pi_{\text{ref}}(y_l \mid x)$$
$$\mathcal{L}_{\text{DPO}} = -\log \sigma\!\Big(\beta \cdot (\Delta_w - \Delta_l)\Big)$$
- **直觉**：拉高好回答相对参考模型的优势 $\Delta_w$、压低差回答的优势 $\Delta_l$；$\beta$（典型值 `0.1`）越大，越不敢偏离原底座。

### 2. 纯函数实现与两个必避暗坑
```python
def seq_response_logprob(logits, labels, length_norm=False):
    # logits: [B, T, V], labels: [B, T] (Prompt区为 -100)
    log_p = F.log_softmax(logits, dim=-1)
    valid = labels != -100
    safe_lbl = labels.clamp_min(0)
    tok_lp = log_p.gather(-1, safe_lbl.unsqueeze(-1)).squeeze(-1) * valid
    if length_norm:
        return tok_lp.sum(dim=-1) / valid.sum(dim=-1).clamp_min(1.0)
    return tok_lp.sum(dim=-1)

def dpo_loss(pol_w, pol_l, ref_w, ref_l, beta=0.1):
    # 关键：ref_w, ref_l 必须在 torch.no_grad() 下预计算，且 ref 权重 SHA-256 严格冻结
    margin = float(beta) * ((pol_w - ref_w) - (pol_l - ref_l))
    loss = -F.logsigmoid(margin).mean()
    win_acc = (margin > 0.0).float().mean()
    return loss, {"dpo_win_acc": float(win_acc), "reward_margin": float(margin.mean())}
```
- **暗坑 1（同时下降的病态解）**：DPO 只关心差值 $\Delta_w - \Delta_l$，有时会把**好回答和差回答的概率一起压低**（只是差的跌得更惨），导致生成质量退化！工程防线：监控 `pol_w - ref_w` 不能持续大幅为负，必要时加 `0.1 * NLL(y_w)` 锚定好回答概率。
- **暗坑 2（离线预计算省一半显存）**：$\pi_{\text{ref}}$ 永不更新，完全可以在训练前一次性前向把所有样本的 `(ref_w, ref_l)` 缓存下来，训练时卸载 $\pi_{\text{ref}}$ 省出一整份模型显存！

---

## 三、TODO #18 · 可验证奖励强化学习（GRPO / RLVR）实现细节

### 1. 为什么 GRPO 成为推理模型训练主流？
传统 PPO 需要额外养一个和策略模型一样大的 Critic 价值网络（显存翻倍、极难调稳）；**GRPO（Group Relative Policy Optimization）砍掉了 Critic 网络**，用“同一道题一次采 $G$ 个回答互相比较”作为动态基线！

### 2. 四步纯函数执行闭环（`zero2hero/l4_grpo_rlvr.py`）
1. **组采样（Group Rollout，无梯度）**：对每道题 $q$，用旧策略 $\pi_{\text{old}}$（设 `temp = 0.8~1.0` 保证多样性）并行采样 $G = 8$ 条完整轨迹 $\{o_1, \dots, o_G\}$，并记录每条轨迹的逐 Token 旧对数概率 $\log \pi_{\text{old}}(o_{i,t})$；
2. **可验证规则裁判打分**：用确定性程序验算最终答案（如算术表达式求值 / 规则题判定）与标签格式：
   `r_i = 1.0 (答案全对) + 0.2 (严格符合 <think>...</think><answer>...</answer>)`；
3. **组内归一化优势（核心！）**：
   $$A_i = \frac{r_i - \text{mean}(r_{1..G})}{\text{std}(r_{1..G}) + 10^{-6}}$$
   - **关键细节（零方差组跳过）**：如果同组 $G$ 条回答**全对**或**全错**（`std ≈ 0`），说明这道题当前太简单或太难，该组优势全为 `0`，天然不产生噪声梯度；
4. **裁剪代理目标 + 非负近似 KL 惩罚**（核心纯函数）：

```python
def grpo_clipped_kl_loss(new_lp, old_lp, ref_lp, adv, valid_mask, eps_clip=0.2, kl_beta=0.04):
    # new_lp/old_lp/ref_lp: [G, T], adv: [G, 1], valid_mask: [G, T] (仅回答区)
    ratio = torch.exp((new_lp - old_lp).clamp(-10.0, 10.0))
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - eps_clip, 1.0 + eps_clip) * adv
    # Schulman k3 精确非负逐 Token KL 估计: exp(ref - new) - (ref - new) - 1 >= 0
    log_r = (ref_lp - new_lp).clamp(-10.0, 10.0)
    kl_tok = torch.exp(log_r) - log_r - 1.0
    return -((torch.minimum(surr1, surr2) - kl_beta * kl_tok) * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)
```
- **为什么用 `k3` KL 估计而不是简单 `new_lp - ref_lp`？**因为简单差值在单样本上可能为负，导致模型通过把 KL 刷成负数来作弊；`exp(x) - x - 1` 数学上严格 `>= 0` 且无偏，训练稳得多！

---

## 四、TODO #19 · 「防作弊排雷实验 2」：Reward Hacking 与双门禁

1. **可控复现崩坏**：人为设计一个有缺陷的代理奖励 `r_hack = r_correct + 0.01 * min(len(resp), 200) + 0.3 * ("因此" in resp)`，同时把 `kl_beta = 0.0`：
   - 不到 100 步，代理奖励曲线漂亮飙升，但打开生成文本一看：模型学会了狂刷“因此因此因此……”凑满 200 字，真实解题准确率与语言流畅度断崖崩盘！
2. **标准工程修复（双门禁晋级制度）**：
   - 恢复 `kl_beta = 0.04`（必要时按实时 KL 动态升降 `kl_beta`）+ 删除所有可被钻空子的表面长度/关键词奖励，只保留严格结果校验；
   - **双门禁 Checkpoint 筛选**：只有同时满足「① 主任务未见测试集准确率显著上升」**且**「② 通用语言 PPL / 格式合法率 / 反事实指标退化不超过容忍阈值」的 Checkpoint 才允许晋级，否则直接丢弃。

---

## 五、TODO #20 · 反事实与无关扰动实验：戳破「假聪明」

### 1. 怎么识破模型是在“背统计捷径”还是“真看懂规则在推理”？
构造**同题三元组**（借鉴 DynaReason 实证方法）：
- **基准题 `(Context_A, Q)`**：规则写「火克木，水克火」，答案应选「水」；
- **反事实翻转题 `(Context_flip, Q)`**：把关键规则改成「木克火，火克水」，正确答案翻转；
- **无关微扰题 `(Context_irr, Q)`**：只改一条本题完全用不到的规则「雷克土」，正确答案与概率分布必须**严格不变**！

### 2. Paired Counterfactual Policy-Flip 损失骨架
```python
# 在同一盘面下同时监督 base 与 cf 分布，并显式惩罚“旧答案粘滞”（滞后铰链损失）
def paired_cf_flip_loss(logits_base, logits_cf, y_base, y_cf, margin=2.0):
    ce = F.cross_entropy(logits_base, y_base) + F.cross_entropy(logits_cf, y_cf)
    ar = torch.arange(logits_cf.shape[0], device=logits_cf.device)
    # 要求翻转后新正确答案 logit 至少比旧答案高出 margin
    s_new, s_old = logits_cf[ar, y_cf], logits_cf[ar, y_base]
    flipped = (y_base != y_cf).float()
    hinge = (F.relu(margin - (s_new - s_old)) * flipped).sum() / flipped.sum().clamp_min(1.0)
    return ce + 0.8 * hinge
```
- **核心教学收获**：纯 SFT 在反事实翻转上往往惨败（靠记忆常见词偷懒）；加入成对反事实翻转 + 无关对称 KL 零漂移约束后，强制梯度流向“先读上下文规则再推导答案”的真实因果回路！

---

## 六、本课过关自检清单
- [ ] 手写 DPO 通过 Reference SHA-256 冻结校验，未见偏好胜率提升 `>= +15%`；
- [ ] GRPO/RLVR 在可验证推理难题上实现 Pass@1 超越 SFT 基线 `>= +10%`；
- [ ] 复现 Reward Hacking 崩坏现象并用 KL 锚点 + 双门禁成功修复；
- [ ] 反事实翻转遵从率相对纯 SFT 提升 `>= +20%`，无关扰动漂移 `< 1%`。
