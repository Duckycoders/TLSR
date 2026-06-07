# 创新方向提案：Agentic RL Rollout 加速

## 核心观察

从所有论文中提炼出 5 个被忽视的交叉机会：

1. **SPEC-RL 只做 single-turn** — 没人做 multi-turn speculative rollout
2. **SparseRL-Sync 的稀疏模式包含语义信息** — 没人利用它做验证加速
3. **环境等待时间是"免费算力"** — 没人用它做权重同步
4. **ESPO 的 early-abort 没有和调度系统联动** — 释放的算力浪费了
5. **PASTE 的投机工具执行是 inference-only** — 没人把它搬到 RL training

---

## Idea 1: Turn-Level Speculative Rollout (TLSR)

### 动机
SPEC-RL (2.88x加速) 证明了连续 epoch 的输出高度相似。但它只做 single-turn。
对于 agentic RL，一个 trajectory 可能有 20 个 turns。如果我们在 turn 粒度做 speculative verification：

### 原理
```
Epoch N trajectory:   [A1, E1, A2, E2, A3, E3, ..., An, En, reward]
Epoch N+1:
  For each turn i:
    1. 计算 P(Ai | context_i, π_new) / P(Ai | context_i, π_old)
    2. 如果 ratio > threshold → accept turn (复用 Ai 和 Ei)
    3. 如果 ratio < threshold → 从 turn i 开始重新生成
```

### 关键洞察
- **Environment determinism**: 给定相同的 agent action，环境响应是确定的
  - 如果 agent turn 被接受 → environment turn 自动被接受（零成本）
  - 这意味着一次成功的 turn-level accept 省掉了 (generation + env_execution) 两个开销
  
- **RL weight sparsity**: 每步只改 <1% 参数 → 大部分 turn 的 log_prob 变化极小
  - 特别是早期 turns（context 更短、依赖更少 weight）几乎不变
  - 后期 turns 变化更大但数量更少

- **Verification 比 generation 快得多**: 
  - Verification: 一次 forward pass 计算整个 turn 的 log_prob (prefill-like)
  - Generation: 逐 token autoregressive + environment wait
  - 对于 100-token turn: verification ≈ 1 prefill, generation ≈ 100 decode steps + env

### 预估加速
假设 20-turn trajectory, 平均 80% turns 被接受:
- 省掉: 16 turns × (generation_time + env_time) 
- 增加: 20 turns × verification_time
- 净省: ~16/20 × (100 decode + 500ms env) / (1 prefill) ≈ 巨大

### 与现有方案的对比
| | SPEC-RL | TLSR (ours) |
|---|---|---|
| 粒度 | Token-level | Turn-level |
| 适用 | Single-turn reasoning | Multi-turn agent |
| Environment | 无 | 利用确定性省掉env调用 |
| Verification cost | O(seq_len) per token | O(turn_len) per turn |
| Cold start | 第一个 epoch | 第一个 epoch |

### 额外优势: Batched Turn Verification
- 同一个 prompt 的多个 group responses 可以 batch verify 所有 turn 0
- 大部分 turn 0 都会被接受（因为 context 只有 prompt）
- 这与 Schedule-Level Prefix Reuse 互补

---

## Idea 2: Environment-Predictive Piggybacked Weight Sync (EPPWS)

### 动机
两个独立观察：
1. 权重同步是瓶颈（SparseRL-Sync: 45s → 2s for 106B）
2. Agentic RL 有大量环境等待时间（sandbox execution 可达数十秒）

把两者结合：在环境执行期间做权重同步。

### 原理
```
Traditional timeline:
  [Gen Turn 1] [Wait Env 1] [Gen Turn 2] [Wait Env 2] ... [Train] [Weight Sync] [Gen Turn 1']

EPPWS timeline:
  [Gen Turn 1] [Wait Env 1       ] [Gen Turn 2] [Wait Env 2       ] ... [Train]
                [Sync bucket 1-3  ]               [Sync bucket 4-6  ]
  → Weight sync完全隐藏在env wait中!
```

### 关键设计
1. **环境延迟预测器**: 根据 tool 类型和参数预测等待时间
   - bash ls: ~10ms → 不值得 sync
   - pytest: ~30s → 可以 sync 多个 bucket
   - docker build: ~60s → 完整 sync
   
2. **分桶流式同步**: 借鉴 AgentRL 的 NCCL streaming，但按优先级排序
   - 先同步 attention 层（对下一轮生成影响最大）
   - 后同步 MLP 层

3. **一致性保证**: 
   - 如果 env 返回时 sync 还没完成 → 用旧权重继续生成
   - 在 trajectory 结束时做一次完整 verification 确保 on-policy
   - 结合 TLSR: 部分同步的权重意味着更多 turns 可以被 speculate-accept

4. **与 ROSE 互补**:
   - ROSE 利用 serving GPU 的空闲做 RL rollout
   - EPPWS 利用 rollout GPU 的 env-wait 做 weight sync
   - 两者正交，可以叠加

### 预估收益
- 106B 模型: weight sync 45s → 隐藏在多轮环境执行中 → 近零可见延迟
- 前提: 单个 trajectory 的累计环境等待 > sync 时间（agentic 任务通常满足）
- 如果加上 SparseRL-Sync: 只需传 <1% → 任何单次 env wait (>100ms) 都够

---

## Idea 3: Advantage-Guided Compute Reallocation (AGCR)

### 动机
- ESPO 证明可以在线检测 trajectory 失败并 early-abort (省 20%+ tokens)
- 但 abort 释放的 GPU 算力去哪了？目前是浪费掉了。
- 如果把释放的算力重新分配给有前途的 trajectories？

### 原理
```
Standard:  [Traj A: ████████████ (all compute used, reward=0)]
           [Traj B: ████████ (normal)]
           
ESPO:      [Traj A: ████ ABORT (save compute, but GPU idle after)]
           [Traj B: ████████ (normal)]

AGCR:      [Traj A: ████ ABORT → reallocate]
           [Traj B: ████████ (normal)]
           [Traj B': ████████ (bonus sample using reallocated compute)]
```

### 关键设计
1. **Step-level Advantage Predictor**: 
   - 轻量 MLP 预测 Q(s, a) 给当前 turn
   - 输入: 当前 hidden state + turn index + historical success rate
   - 当预测 advantage < threshold 持续 k steps → trigger abort

2. **Compute Reallocation Policy**:
   - 释放的 GPU slot 加入 "bonus generation pool"
   - 优先分配给: 高 advantage 但 group_size 不够的 prompts
   - 这样做相当于 "adaptive group size" — 好的问题多采样，差的问题少采样

3. **与 DARTS 的联系**:
   - DARTS 在 generation 前做 distribution shaping
   - AGCR 在 generation 中做 dynamic reallocation
   - 互补: DARTS 选好的 prompt, AGCR 在运行时调整每个 prompt 的 compute budget

### 算法贡献
这实际上实现了 **online compute-optimal sampling**:
- 不是所有 prompt 获得相同的 group_size
- 而是根据在线观察的 trajectory 质量动态调整
- 数学上可以证明: 在固定总 compute budget 下，把更多 samples 分配给 variance 大的 prompt 能最小化 advantage estimation variance

---

## Idea 4: Sparse Weight Diff as Semantic Verification Signal

### 动机
SparseRL-Sync 发现 RL 每步只改 <1% 参数。这些改变的位置不是随机的——它们对应于特定 capability 的更新。

### 核心思想
如果我们知道哪些 layer/head 变了，就能判断一个 trajectory 是否受影响：
- 如果 trajectory 主要 attend to 未变的 heads → 高概率 valid under new policy
- 如果 trajectory 重度使用 changed heads → 需要 re-verify

### 具体方案
```python
# 1. 训练更新后，提取 changed parameter mask
changed_mask = (new_weights != old_weights)  # SparseRL-Sync 已经计算好了

# 2. 将 mask 映射到 attention heads 和 MLP blocks
changed_heads = identify_changed_heads(changed_mask)  # e.g., layer 15 head 3, layer 22 head 7

# 3. 对于待验证的 trajectory，计算 "exposure score"
def compute_exposure(trajectory, changed_heads):
    """
    通过 attention pattern 估算 trajectory 对 changed heads 的暴露度
    如果 trajectory 的关键 attention 不经过 changed heads → exposure 低
    """
    # 近似方法: 用上一轮的 attention weights (已缓存)
    exposure = sum(attn_weight[head] for head in changed_heads)
    return exposure

# 4. 低暴露 trajectory → skip verification, 直接接受
# 高暴露 trajectory → full verification (像 SPEC-RL 那样)
```

### 计算成本
- Changed mask: SparseRL-Sync 已经计算 → 零额外成本
- Head mapping: O(num_params) 一次性
- Exposure scoring: 需要 attention pattern → 
  - 近似方案: 用 head 对应的 layer position 做粗粒度判断
  - 如果 only MLP changed (not attention) → ALL trajectories 的 attention pattern 不变
  - 实践中大部分改变在 MLP → 这个条件经常满足!

### 与 TLSR 的联合
```
For each trajectory from epoch N:
  exposure = compute_exposure(traj, changed_mask)
  if exposure < ε:
    → Accept entire trajectory (zero cost!)
  else:
    → Apply TLSR turn-level verification (still faster than re-generation)
```

---

## Idea 5: Unified Framework — "SpecAgent"

将以上 4 个 idea 统一为一个系统:

```
┌─────────────────────────────────────────────────────────────┐
│                      SpecAgent Framework                      │
├──────────────┬──────────────────────────────────────────────┤
│ Layer 1:     │ Sparse Weight Diff Analysis                   │
│ Pre-filter   │ → Decide: skip / turn-verify / full-regen    │
├──────────────┼──────────────────────────────────────────────┤
│ Layer 2:     │ Turn-Level Speculative Rollout (TLSR)         │
│ Verification │ → Verify at turn granularity, exploit env     │
│              │   determinism                                 │
├──────────────┼──────────────────────────────────────────────┤
│ Layer 3:     │ Advantage-Guided Compute Reallocation (AGCR)  │
│ Runtime      │ → Abort failing trajectories, redistribute    │
│              │   compute to promising ones                   │
├──────────────┼──────────────────────────────────────────────┤
│ Layer 4:     │ Environment-Predictive Piggybacked Sync       │
│ Background   │ → Hide weight sync in environment wait time   │
└──────────────┴──────────────────────────────────────────────┘
```

### 预估总加速 (保守估计)

Baseline: Standard synchronous agentic RL (像 AgentRL 基础配置)

| 优化 | 独立加速 | 叠加后 |
|------|----------|--------|
| TLSR (80% turn accept rate) | 3-5x generation | 3-5x |
| Sparse pre-filter (50% skip entirely) | 2x on top | 6-10x |
| AGCR (20% compute reallocation) | 1.2x | 7-12x |
| EPPWS (hide weight sync) | 1.3x (消除等待) | 9-15x |

当然这些不完全正交，实际叠加会有递减。保守估计 5-8x 总加速。

---

## 可行性分析

| Idea | 需要 GPU? | 难度 | 可以贡献到哪里 |
|------|-----------|------|---------------|
| TLSR | 验证需要小卡，POC可以CPU mock | Medium | SGLang RL API / veRL |
| EPPWS | 不需要（纯调度逻辑） | Medium | AgentRL / Relax |
| AGCR | 不需要（调度+小MLP） | Easy-Medium | ROLL Flash / VeRL |
| Sparse Verification | 不需要（分析代码） | Easy | SparseRL-Sync / slime |
| SpecAgent (统一) | 需要 | Hard | 独立项目 |

**最适合无卡贡献的**: EPPWS (纯调度) 和 Sparse Verification Signal (纯分析代码)
**最有论文价值的**: TLSR (新颖度最高，multi-turn speculative 完全没人做)
**最容易实现的**: AGCR (在现有 ESPO 代码上加调度逻辑)
