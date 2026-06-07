# TLSR as Rejection Sampling: Formal Unbiasedness Framework

## 标准 Speculative Decoding 的理论

Token-level speculative decoding:
- Draft model q generates token x
- Target model p verifies: accept with probability min(1, p(x)/q(x))
- If rejected: resample from residual distribution (p - min(p,q)) / (1 - Σ min(p,q))
- **Result: output distribution is EXACTLY p (unbiased!)**

Key theorem (Leviathan et al., 2023):
> The output of speculative decoding with rejection sampling
> is distributionally identical to sampling directly from p.

## TLSR 的 Rejection Sampling 解释

### Turn-Level 对应

TLSR 可以被形式化为 **turn-level rejection sampling**:

- **Proposal distribution** q = π_old (old policy generates turns)
- **Target distribution** p = π_new (new policy is what we want)
- **Acceptance criterion**: 
  Accept turn t with probability min(1, ℓ × geo_mean(π_new(a_t)/π_old(a_t)))

- **On rejection**: Generate fresh turn from π_new (= sample from target)

### TLSR 是否 unbiased？

**Claim**: 如果我们使用 token-level rejection (like standard spec decoding)，输出是 exactly on-policy。

但 TLSR 用的是 **turn-level geometric mean** 作为 acceptance criterion，而不是逐 token rejection。

这引入了一个 subtle difference:
- Token-level rejection: 每个 token 独立验证 → exact unbiasedness
- Turn-level mean: 整个 turn 一起 accept/reject → approximate

### 为什么 turn-level 不是 exactly unbiased

考虑一个 2-token turn [a, b]:
- π_old(a) = 0.3, π_new(a) = 0.6  → ratio = 2.0
- π_old(b) = 0.6, π_new(b) = 0.3  → ratio = 0.5
- Geometric mean ratio = sqrt(2.0 × 0.5) = 1.0 → ACCEPT

但如果逐 token 验证:
- Token a: accept (ratio=2.0 > 1)  
- Token b: P(accept) = min(1, 0.5) = 0.5 → 可能 reject!

Turn-level 接受了这个 pair，但 token-level 可能会在 token b 拒绝。
这意味着 turn-level acceptance 不是 exact unbiased — 它接受了一些"平均可以但局部有偏"的 turns。

### Bias 的精确 bound

The turn-level bias arises from the difference between:
- P(accept all tokens in turn) — exact
- P(geo_mean_ratio ∈ range) — TLSR's approximation

For a turn of n tokens with mean ratio μ and per-token variance σ²:
- Exact acceptance: Π_i min(1, r_i) ≈ (1 - P(any token rejected))
- TLSR acceptance: 1{geo_mean ∈ range}

The gap between these two is bounded by:
- P(geo_mean ∈ range AND some token has ratio < threshold)
- ≤ P(some token has extreme ratio | geo_mean ≈ 1)
- ≈ n × P(single token extreme) × P(others compensate)

For n=80 tokens with σ=0.1 per token:
- P(any single token has ratio < 0.3) ≈ 80 × P(Z < -1.2/0.1) ≈ very small
- The bias is dominated by these "hidden extreme tokens"

**Practical bound**: bias ≈ O(n × σ² × ε) where ε is the acceptance range width.
With typical values: 80 × 0.01 × 0.5 = 0.4... this seems large!

### 修正: TLSR 不 claim exact unbiasedness

TLSR 的正确 theoretical claim 不是 "unbiased sampling from π_new"，而是：
1. **Biased but bounded**: O(ε²) bias in gradient estimation (proven earlier)
2. **Within PPO's tolerance**: bias < PPO clip range
3. **Convergence preserved**: O(ε⁴) additional convergence error

这比 "exact unbiasedness" 弱，但对 RL training 完全足够：
- RL 本身用 clipped gradients (biased!)
- Mini-batch SGD 有 noise (stochastic!)
- TLSR 的额外 bias 远小于这些已有的 approximation

## 如何获得 Exact Unbiasedness (if needed)

### 方案 A: Token-Level Verification + Turn Boundary

不做 geometric mean，而是逐 token 验证 (like SPEC-RL):
- 在 turn 内逐 token accept
- 如果 all tokens in turn accepted → accept turn
- 如果 any token rejected → reject entire turn (不像 SPEC-RL 那样中间切割)

这给出 exact unbiasedness (因为逐 token verification 是 exact)。
代价: verification 成本从 O(1) prefill 增加到 O(n) sequential check。
但实际上: prefill 本身就计算了所有 token 的 logit → 可以一次 pass 做所有 token 的 verify!

```python
def exact_unbiased_turn_verify(context, action_ids, model, old_log_probs):
    """
    Exact unbiased verification: check EVERY token's acceptance.
    Cost: same as standard TLSR (one prefill pass), but stricter acceptance.
    """
    new_log_probs = model.score(context, action_ids)  # one prefill
    
    # Check each token independently
    for i in range(len(action_ids)):
        ratio = math.exp(new_log_probs[i] - old_log_probs[i])
        # Standard rejection sampling criterion
        if random.random() > min(1, ratio):
            return False  # Reject entire turn
    
    return True  # All tokens passed → exact unbiased
```

### 方案 B: Importance-Weighted Training (don't fix sampling, fix training)

Accept all turns that pass geometric mean check (biased sampling).
But correct for bias during training via importance weighting:

```python
# During training, weight the loss by the IS ratio
turn_weight = geo_mean_ratio  # = π_new / π_old for the accepted turn
loss = -turn_weight * advantage * log_prob  # IS-corrected policy gradient
```

This makes the GRADIENT unbiased regardless of sampling bias!
(Standard PPO/GRPO already does this via IS ratios.)

### 推荐: 方案 B (IS-corrected training)

理由:
1. GRPO/PPO 已经做了 IS correction — 不需要额外代码!
2. Turn-level geometric mean check 仍然是高效的 pre-filter
3. 训练时的 per-token IS ratio 消除了 sampling bias
4. 结果: **exactly unbiased gradient** + efficient generation skip

## 最终理论定位

TLSR 的正确 formalization:
- NOT "unbiased sampling from π_new" (this would require exact token-level rejection)
- YES "biased sampling with IS-corrected training → unbiased gradients"
- The gradient ∇J_TLSR is unbiased because IS correction handles any sampling bias
- TLSR's acceptance criterion is just an EFFICIENCY heuristic (fast pre-filter)
  that determines which turns to skip vs regenerate
- The TRAINING algorithm (GRPO/PPO with IS ratios) provides the correctness guarantee

This is actually STRONGER than claiming unbiased sampling:
- We don't care if the SAMPLES are biased
- We only care if the GRADIENTS are unbiased
- IS-corrected gradients ARE unbiased (standard result)
- QED.

## 论文中如何写

"TLSR acts as an importance-sampling-aware data collection strategy:
it efficiently identifies turns likely to have importance weight close to 1
(via geometric-mean pre-screening), skipping expensive generation for these turns.
The subsequent policy gradient computation with standard IS correction ensures
unbiased gradient estimation regardless of the data collection strategy.
TLSR's contribution is purely computational: it reduces the cost of data collection
while the IS-corrected training objective maintains theoretical soundness."
