# 基于真实 Agent 数据的 TLSR 加速估算 (最终版)

## 真实 Agent Trajectory 统计 (from Agent Data Protocol, 2510.24702)

| 指标 | 值 | 来源 |
|------|-----|------|
| Average turns per trajectory | 10.1 | Agent Data Protocol |
| Range | 1 - 26.8 | Agent Data Protocol |
| SWE-Bench (engineering) | ~15-25 | 最高 step count |
| Action: API calls | 53% | Agent Data Protocol |
| Action: code execution | 24% | Agent Data Protocol |
| Action: messaging | 23% | Agent Data Protocol |
| Actions with reasoning | 90%+ | Agent Data Protocol |

## 修正后的假设

基于真实数据修正我们的模型:

| 参数 | 之前假设 | 修正值 | 来源 |
|------|---------|--------|------|
| Turns per trajectory | 15 | 10 (avg), 20 (SWE-Bench) | Real data |
| Tokens per turn (with thinking) | 80 | 200-300 | 90% have reasoning |
| Action-only tokens | 80 | 30-50 | Tool call format |
| Generation time per turn | 800ms | 2000-3000ms (with thinking) | 300 tokens |
| Env time per turn | 150ms | 200ms (API/code mix) | 53%API+24%code |
| Verify time per turn | 5ms | 15-20ms (longer turns) | 300 token prefill |

## 最终加速估算 (Thinking Model + Real Agent Data)

### Scenario A: Average Agent (10 turns, 200 tokens/turn)

```
Baseline: 10 × (2000ms gen + 200ms env) = 22,000ms per trajectory

TLSR (60% acceptance, all 6 deterministic env):
  Verify: 10 × 15ms = 150ms
  Accepted: 6 × 15ms = 90ms (verify only)
  Rejected: 4 × (2000 + 200) = 8,800ms
  Total: 90 + 8,800 = 8,890ms
  
Speedup: 22,000 / 8,890 = 2.47x
```

### Scenario B: SWE-Bench (20 turns, 300 tokens/turn with deep thinking)

```
Baseline: 20 × (3000ms gen + 150ms env) = 63,000ms per trajectory

TLSR (60% acceptance, 85% deterministic):
  Accepted (12 turns): 12 × 20ms verify = 240ms
  Rejected (8 turns): 8 × (3000 + 150) = 25,200ms
  Total: 240 + 25,200 = 25,440ms
  
Speedup: 63,000 / 25,440 = 2.48x
```

### Scenario C: Late training (80% acceptance, thinking model)

```
Baseline: 20 × 3150 = 63,000ms

TLSR (80% acceptance):
  Accepted (16 turns): 16 × 20ms = 320ms
  Rejected (4 turns): 4 × 3150 = 12,600ms
  Total: 320 + 12,600 = 12,920ms
  
Speedup: 63,000 / 12,920 = 4.88x
```

### Scenario D: LoRA + Late training (90% acceptance)

```
Baseline: 63,000ms
TLSR: 2 × 20ms + 2 × 3150 = 6,340ms
Speedup: 63,000 / 6,340 = 9.94x ≈ 10x!
```

## 最终 Summary Table

| Configuration | Accept Rate | Turns | Speedup |
|--------------|-------------|-------|---------|
| Avg agent, moderate training | 60% | 10 | 2.5x |
| SWE-Bench, moderate training | 60% | 20 | 2.5x |
| SWE-Bench, late training | 80% | 20 | 4.9x |
| SWE-Bench + LoRA, late training | 90% | 20 | 10x |
| SWE-Bench + LoRA + POPO | 90% + 30% filter | 20 | ~15x* |

*Combining POPO filtering (only 30% prompts rollout) with TLSR reuse.

## Key Insight: Speedup 只取决于 Acceptance Rate

无论 turns、tokens/turn、env time 怎么变:
- Speedup ≈ 1 / (1 - accept_rate + accept_rate × verify/total_per_turn)
- verify/total ≈ 0.5-1% (always negligible)
- → Speedup ≈ 1 / (1 - accept_rate)

| Accept Rate | Speedup |
|-------------|---------|
| 50% | 2.0x |
| 60% | 2.5x |
| 70% | 3.3x |
| 80% | 5.0x |
| 90% | 10.0x |
| 95% | 20.0x |

这是一个优雅的结果: **TLSR 的 speedup = 1/(1-α)，其中 α 是 acceptance rate。**

所有的复杂性 (turns, tokens, env time) 最终归结为这一个数字。
这使得 TLSR 的价值容易预测和沟通。
