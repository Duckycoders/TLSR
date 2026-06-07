# TLSR Scaling Analysis: Small vs Large Models

## 关键 Scaling Insight

From IsoCompute Playbook (2603.12151):
"Architectures starting with stronger accuracy experience diminishing returns 
from parallel sampling earlier, requiring a faster pivot from rollout generation 
toward sequential training steps."

翻译：能力越强的模型 → sampling 的边际收益下降越快 → 更快进入 "policy 稳定" 阶段

## 对 TLSR 的推论

| 模型大小 | 初始准确率 | Policy 稳定速度 | TLSR 有效期 | 预期 accept rate |
|----------|-----------|----------------|-------------|-----------------|
| 1-4B | 低 | 慢（需要很多变化） | 后期才有效 | 40-60% |
| 7-14B | 中 | 中 | 中期开始有效 | 55-70% |
| 32-70B | 高 | 快（很快稳定） | 早期就有效 | 65-85% |

**关键预测**: TLSR 对大模型更有效。

原因：
1. 大模型 "初始就很好" → RL 主要做微调而非重大行为改变
2. 微调 = 小 KL = 高 acceptance rate
3. 大模型的 generation 更慢 → generation savings 绝对值更大
4. 大模型通常用更大 TP → deterministic mode 更重要但也已有解法

## 经济性分析

### 7B Model
- Generation time per turn: ~800ms (TP=1 on H100)
- Verification time per turn: ~5ms (prefill 80 tokens)
- TLSR savings per accepted turn: 795ms
- At 60% accept rate, 15 turns: saves 7,155ms per trajectory
- Training cost: ~$2/hour/H100 → saves $0.004 per trajectory

### 70B Model  
- Generation time per turn: ~3000ms (TP=8 on 8×H100)
- Verification time per turn: ~20ms (prefill 80 tokens, TP=8)
- TLSR savings per accepted turn: 2,980ms
- At 70% accept rate, 15 turns: saves 31,290ms per trajectory
- Training cost: ~$16/hour/8×H100 → saves $0.14 per trajectory

### At Scale (1000 prompts × 8 responses × 100 epochs)
| Model | Baseline cost | TLSR savings | Net savings |
|-------|--------------|--------------|-------------|
| 7B | $3,200 | $1,600 (50%) | $1,600 |
| 70B | $112,000 | $67,200 (60%) | $67,200 |

**$67K savings for a 70B model training run** — 这就是 TLSR 的经济价值。

## Verification Cost Scaling

一个重要问题：verification (scoring) 的成本如何 scale with model size？

Scoring = 一次 prefill forward pass for turn_length tokens:
- 7B, 80 tokens, TP=1: ~5ms
- 70B, 80 tokens, TP=8: ~20ms
- 405B, 80 tokens, TP=16: ~50ms

Generation = autoregressive decode for turn_length tokens:
- 7B, 80 tokens, TP=1: ~800ms (10ms/token)
- 70B, 80 tokens, TP=8: ~3000ms (37ms/token) 
- 405B, 80 tokens, TP=16: ~8000ms (100ms/token)

**Verification/Generation ratio**:
- 7B: 5/800 = 0.6% → excellent
- 70B: 20/3000 = 0.7% → excellent
- 405B: 50/8000 = 0.6% → excellent

TLSR 的 verification 成本占比在所有 model sizes 下都 <1%。这意味着：
- 即使 acceptance rate 只有 30%，TLSR 也不会 hurt（worst case: 0.3% overhead）
- TLSR 在所有 model sizes 下都是 "low risk, high reward"

## 与 SparseRL-Sync 的 Scaling 联动

SparseRL-Sync 发现: RL 每步只改 <1% 参数。

但这个比例是否 scale with model size?
- 如果参数量 ×10 → changed params 也 ×10 → sparsity 不变 (1%)
- 但 "1% of 70B" 远大于 "1% of 7B" 的绝对数量
- 结论: 稀疏比例不变，但 EPPWS 需要传输的数据量 proportional to model size

对 EPPWS:
- 7B, 1% sparse: 140MB → 1 次 env call (200ms) 就够 sync (@5GB/s bandwidth)
- 70B, 1% sparse: 1.4GB → 需要 ~3 次 env call
- 405B, 1% sparse: 8.1GB → 需要 ~8 次 env call

在 15-turn trajectory 中，8 次 env call 的 idle time 绑定 sync 是可行的。

## 结论

TLSR 在 larger models 上的优势更大：
1. Higher acceptance rate (more stable policy)
2. Larger absolute time savings per accepted turn
3. Verification cost ratio stays constant (~0.6%)
4. Economic value scales quadratically (more turns × more expensive hardware)

**TLSR 的 "杀手场景"**: 70B+ agentic model 的 RL training (like Qwen3-30B, Llama3-70B)
- 这正是 industry 当前在做的事情
- 估计节省 $50K-$100K per training run
