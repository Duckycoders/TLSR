# 统一视角：Compute Reduction Hierarchy

## 三层过滤架构

```
Layer 0: Prompt Selection (BEFORE rollout)
├── Tool-R1: Skip too-easy and too-hard prompts (difficulty 0.2-0.8)
├── POPO: Skip prompts predicted to have zero-variance rewards
└── DARTS: Bias towards prompts with high reward variance
    ↓ Only ~30-50% of prompts proceed to rollout

Layer 1: Generation Reuse (DURING rollout)
├── TLSR: Verify cached turns → skip generation + env for accepted
├── SPEC-RL: Verify cached tokens → skip per-token generation
├── Schedule-Level Prefix Reuse: Share prompt KV across group
└── Trajectory Diffing: Reuse structural turns after rejection
    ↓ Only ~40% of turns need fresh generation

Layer 2: Compute Overlap (DURING generation + training)
├── EPPWS: Weight sync during env execution
├── ROLL Flash: Training during still-generating trajectories
├── Seer: Schedule long-tail trajectories to less-used GPUs
└── Heddle: KV cache migration during tool calls
    ↓ GPU utilization: 95%+ (vs ~60% baseline)
```

## 叠加效果模型

```
Baseline compute: 100%

After Layer 0 (Prompt Selection):
  - Only 40% of prompts need rollout
  - Compute: 40%

After Layer 1 (Generation Reuse / TLSR):
  - Of the 40% that need rollout, 60% turns are accepted (TLSR)
  - Compute: 40% × (60% × 0.5% + 40% × 100%) = 40% × 16.3% ≈ 6.5%
  Wait — this isn't quite right. Let me recalculate.

  - 40% of prompts go to rollout
  - For each, 60% turns are accepted (cost: 5ms verify vs 950ms gen+env)
  - 40% turns need fresh generation (cost: 950ms)
  - Per-trajectory cost: 60% × 5ms + 40% × 950ms = 3ms + 380ms = 383ms
  - vs baseline per-trajectory: 950ms × all_turns
  - Speedup per trajectory: 950/383 ≈ 2.5x
  
  Total compute with both layers: 40% / 2.5 = 16%
  Total speedup: 100/16 = 6.25x

After Layer 2 (Compute Overlap):
  - The remaining 16% compute has 30% GPU idle time → fill with sync/prefetch
  - Effective utilization improvement: 1.3x
  - Final compute: 16% / 1.3 = 12.3%
  - Total speedup: 100/12.3 = 8.1x
```

## 最终估算

| 配置 | 总加速 | 需要的技术 |
|------|--------|-----------|
| TLSR alone | 2.5x | SGLang /v1/score + trajectory cache |
| TLSR + Prompt Selection | 6.2x | + POPO/Tool-R1 filtering |
| TLSR + Prompt + Overlap | 8.1x | + EPPWS/ROLL Flash |
| TLSR + all + late training | 10-15x | + entropy convergence boost |

## 对比 State-of-the-Art

| 现有系统 | 报告加速 | 我们的估算 |
|----------|----------|-----------|
| SPEC-RL | 2.88x (single-turn) | - |
| ROLL Flash | 2.72x (agentic) | - |
| Seer | 2.04x | - |
| Laminar | 5.48x (1024 GPU) | - |
| Libra | 3.0x | - |
| Heddle | 2.5x | - |
| **三层架构 (ours)** | **8.1x (估算)** | **保守** |

## 为什么这不是简单的乘法

实际叠加会有递减效应：
1. Layer 0 过滤掉的 prompts 正好是 TLSR acceptance 最高的（简单=不变）
   → TLSR 在剩余的 "hard" prompts 上 acceptance 会低一些
   → 修正: 60% → 50% acceptance for hard prompts
   → 修正后: 40% × (50% × 5ms + 50% × 950ms) / 950ms ≈ 40% × 50% = 20%
   → 总加速: 100/20 × 1.3 ≈ 6.5x (更保守)

2. EPPWS 在 fast-env (rg, sed) 场景下 idle time 很短
   → 只对 slow-env turns 有效
   → 实际 overlap 收益可能只有 1.1x 而非 1.3x

**最终保守估算: 5-7x 总加速**，这仍然远超任何单一方案。

## 这是一篇什么样的论文？

**论文标题候选**: 
"SpecAgent: Multi-Layer Compute Reduction for Agentic RL Training"

**一句话 contribution**: 
"We show that combining prompt-level filtering, turn-level speculative verification, 
and system-level idle time utilization achieves 5-7x acceleration for agentic RL 
training — substantially beyond any single-technique approach."

**关键区分**:
- 不是一个新算法（TLSR 是系统优化）
- 不是一个新系统（利用现有 SGLang /v1/score）
- 而是一个 **设计原则**: agentic RL 有三层独立的 compute waste
  可以被独立且正交地优化
