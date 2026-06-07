# TLSR Cold Start & Warm-Up Strategies

## Cold Start Problem

- Epoch 0: 无 cache → 标准 rollout（零加速）
- Epoch 1: cache 来自 epoch 0 → TLSR 开始生效
- 问题: 如果训练只有 5 epochs，第一个 epoch 的开销占 20%

## Warm-Up Strategies

### Strategy 1: Pre-fill Cache from SFT/Distillation Data

很多 RL 训练之前有 SFT 阶段:
- SFT 阶段生成的 trajectories 可以存入 cache
- RL 第一个 epoch 就有 cache → 立即可以 verify

问题: SFT policy ≠ RL epoch 0 policy → acceptance rate 可能低
解法: 使用较宽的 lenience (ℓ=2.0) for 第一次 verification

### Strategy 2: "Epoch 0.5" — 短 rollout 预热

在正式训练前跑一个快速 partial rollout:
- 只对 20% 的 prompts 做 full rollout
- 存入 cache
- 正式 epoch 1: 这 20% 有 cache，其余正常

### Strategy 3: Cross-Prompt Cache Sharing

某些 "通用" turns 在不同 prompts 之间也相似:
- "ls -la" 的 generation 几乎不依赖 prompt
- "pytest" 的 generation 也是固定命令
- 可以有一个 "common turns" cache 跨 prompts 共享

实现:
```python
class CommonTurnCache:
    """Cache for turns that are prompt-independent."""
    
    # Commands that don't depend on specific prompt context
    COMMON_ACTIONS = {"ls", "ls -la", "pytest", "git status", "git diff"}
    
    def get_common_turn(self, action_text):
        if action_text in self.COMMON_ACTIONS:
            return self.common_cache.get(action_text)
        return None
```

### Strategy 4: Progressive Cache Building (Best for Long Training)

- 训练时间通常 >>1 epoch (50-200 epochs)
- Cold start 成本: 1/50 到 1/200 = 0.5-2%
- 结论: 对长训练 cold start 问题 negligible

### Strategy 5: Inter-Epoch Warm Start (SPEC-RL 的做法)

SPEC-RL 观察到: "prefix reuse length first decreases then rises"
- 训练初期 policy 变化大 → low acceptance
- 后期 policy 稳定 → high acceptance

TLSR 可以动态调整策略:
- 初期: lenience 宽 + quick-check only → 尽量 accept 更多
- 中期: lenience 收紧 + full verification → 保证质量
- 后期: 几乎所有 turns accept → maximum speedup

```python
def adaptive_lenience(epoch, total_epochs, base_lenience=1.2):
    """
    Adaptive lenience schedule.
    Early epochs: more lenient (accept more, tolerate some off-policy)
    Late epochs: less lenient (but accept rate naturally high anyway)
    """
    progress = epoch / total_epochs
    
    if progress < 0.1:
        # Warm-up: be generous
        return base_lenience * 1.5  # lenience = 1.8
    elif progress < 0.5:
        # Mid-training: standard
        return base_lenience  # lenience = 1.2
    else:
        # Late training: policy is stable, can be stricter
        return base_lenience * 0.9  # lenience = 1.08
```

## 实际 Cold Start 开销

| 训练长度 | Cold start 开销 | Effective TLSR speedup |
|----------|----------------|----------------------|
| 5 epochs | 20% (1 epoch cold) | 2.5 × 0.8 + 1.0 × 0.2 = 2.2x |
| 10 epochs | 10% | 2.5 × 0.9 + 1.0 × 0.1 = 2.35x |
| 50 epochs | 2% | 2.5 × 0.98 + 1.0 × 0.02 = 2.47x |
| 100 epochs | 1% | 2.5 × 0.99 + 1.0 × 0.01 = 2.49x |

结论: 对 ≥10 epoch 的训练（大部分 agentic RL），cold start 影响 <10%。

## 另一个想法: "Speculative Pre-Warming"

在 epoch N 的训练步结束后（weight update 完成），立即异步开始 verify epoch N 的 trajectories:
- 不需要等 epoch N+1 正式开始
- 在 training 的 gradient computation 期间就开始 scoring
- 当 epoch N+1 rollout 开始时，verification 已经完成!

```
Timeline:
Standard TLSR:
  [Train epoch N] [Weight sync] [Verify] [Generate rejected] [Train epoch N+1]

Pre-warmed TLSR:
  [Train epoch N] [Weight sync] [Generate rejected only] [Train epoch N+1]
  ↑               ↑__________↑
  └── Background: [Verify cache entries] (overlapped with train/sync!)
```

这消除了 verification 对 critical path 的任何影响!
实现: 在 weight update callback 中启动 async verification task。
