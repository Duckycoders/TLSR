# TLSR 关键参数的实证来源

## 从文献收集的关键数值

### 1. Per-step KL Divergence (实际训练中)

| 来源 | KL coefficient | 推断 per-step KL |
|------|---------------|------------------|
| GiGPO (agentic RL) | β=0.01 | ~0.01-0.03 |
| Search QA tasks | β=0.001 | ~0.03-0.08 |
| GRPO common practice (TRL) | β=0.04 | ~0.005-0.02 |
| Prompt Augmentation GRPO | β=0.001 (low) to 0.04 (high) | ~0.01-0.05 |
| DeepSeek-R1-Zero | 无KL penalty (but clip) | ~0.1+ (无约束) |
| ZAYA1-8B | 无KL (Binary-TV trust region) | 无数据 |

**共识**: 有 KL penalty 的训练中，per-step KL ≈ 0.01-0.05

### 2. Token Reuse Rate (SPEC-RL 实测)

| 设置 | Token reuse | Speedup |
|------|-------------|---------|
| Qwen3-8B + GRPO | 66% (avg) | 2.31x |
| Qwen3-8B + DAPO | ~70% (peak) | 2.88x |
| LLaMA-8B + PPO | ~60% | 2x |

### 3. Weight Sparsity per Step

| 来源 | Sparsity | 传输节省 |
|------|----------|----------|
| SparseRL-Sync (多个模型) | <1% params change | 32-100x |
| slime delta sync | 2-3% params change | 97% bandwidth减少 |

### 4. Tool Call Distribution (Coding Agent, post-training)

| 来源 | 主要工具 | 确定性? | Latency |
|------|----------|---------|---------|
| CodeScout (14B) | rg, sed | 确定 | <200ms |
| CodeScout (4B) | rg, cat, sed, find, xargs | 确定 | <200ms |
| SWE-Bench general | file ops, grep, test | 混合 | 50ms-30s |

### 5. Agent Trajectory Statistics

| 来源 | Avg turns | Tokens/turn | Trajectory length |
|------|-----------|-------------|-------------------|
| AgentRL (SWE-Bench) | 15-50 | 50-200 | 1K-10K tokens |
| Uni-Agent (coding) | 10-30 | 80-150 | 1K-5K tokens |
| Search agents | 5-10 | 30-80 | 300-800 tokens |

### 6. Policy Entropy Trend

| 来源 | 观察 |
|------|------|
| CARL | GRPO entropy 持续下降 → collapse |
| SPEC-RL | prefix reuse 先减后增 (policy 先变后稳) |
| ESPO | regret scores 随训练下降 → 更稳定 |

---

## TLSR 参数设定建议 (基于以上数据)

```python
TLSR_RECOMMENDED_CONFIG = {
    # Acceptance criterion
    "lenience_factor": 1.2,        # Based on: KL ≈ 0.03 → most turns pass
    "accept_range": (0.5, 2.5),    # Based on: PPO clip = 0.2, this is looser
    
    # Quick-check optimization
    "quick_check_tokens": 5,       # Based on: "Less is More" early tokens matter
    
    # Safety bounds
    "max_accepted_turns": 20,      # Based on: drift accumulation ~2% per turn
    "reverify_interval": 5,        # Based on: 5 × drift_rate = 10% max drift
    
    # Environment classification
    "deterministic_tools": {       # Based on: CodeScout findings
        "rg", "grep", "cat", "ls", "find", "sed",
        "git_diff", "git_status", "file_read", "file_write",
    },
    "stochastic_tools": {          # Must re-execute env
        "pytest", "python_run", "curl", "docker",
    },
    
    # Model-specific
    "moe_routing_check": True,     # Based on: Pr2 routing drift
}
```

## 预期 TLSR 表现 (基于校准后参数)

| 训练阶段 | 预期 per-step KL | 预期 turn accept rate | TLSR speedup |
|----------|-----------------|----------------------|--------------|
| 初期 (step 1-100) | 0.05-0.10 | 40-50% | 1.7-2.0x |
| 中期 (step 100-500) | 0.02-0.05 | 55-70% | 2.0-2.5x |
| 后期 (step 500+) | 0.01-0.02 | 70-85% | 2.5-4.0x |

**关键预测**: TLSR 加速在训练后期最大——恰好是训练最耗时的阶段。
