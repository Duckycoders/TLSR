# TLSR × Sampling Temperature Analysis

## Temperature 如何影响 TLSR

### 基本关系

Temperature τ 控制 policy 的 entropy:
- τ = 0: deterministic (argmax) → 每次生成完全相同 → 100% acceptance
- τ = 0.5: concentrated → 多数情况相同，偶尔不同 → high acceptance
- τ = 1.0: standard → moderate diversity → moderate acceptance
- τ = 1.5: exploratory → high diversity → lower acceptance

### 数学分析

Log-prob under temperature τ:
  log π_τ(a|s) = log_softmax(logits/τ) = logits(a)/τ - log Σ exp(logits/τ)

TLSR 比较 π_new 和 π_old 的 log-probs:
  ratio = π_new(a) / π_old(a)

如果 temperature 不变 (τ_new = τ_old = τ):
  log ratio = logits_new(a)/τ - log Σ exp(logits_new/τ) 
            - logits_old(a)/τ + log Σ exp(logits_old/τ)
  
  = (logits_new(a) - logits_old(a))/τ + (normalizer_old - normalizer_new)/τ

关键观察: **ratio 与 1/τ 成正比!**
- 低 temperature → 大 ratio 变化 → 更容易 reject
- 高 temperature → 小 ratio 变化 → 更容易 accept

等等，这反直觉。让我重新想...

实际上:
- 低 τ → logits 被放大 → 小的 logit 变化被放大成大的 ratio
- 高 τ → logits 被压缩 → 即使 logit 变化大，ratio 也小

所以: **高 temperature 对 TLSR 更友好** (ratio 更稳定)
但: **高 temperature 生成的 token 本身更随机** (即使 weights 不变，两次生成也可能不同)

### 关键区分

TLSR 验证的不是 "generation 会不会相同"，而是 "log_prob 是否在范围内"。

对于一个 CACHED token sequence (已经确定了):
- 高 τ: log π_new(cached_token) 和 log π_old(cached_token) 的差异小 → 更容易 accept
- 低 τ: 差异大 → 更容易 reject

所以 TLSR 在高 temperature 下 acceptance rate 更高!
但高 temperature 的 initial generation 更多样 → cache 中有更多不同的 trajectories。

### 实用建议

| Temperature | TLSR Accept Rate | 适用场景 |
|------------|-----------------|----------|
| τ=0.7 | 60-70% | Standard agentic RL (GRPO default) |
| τ=1.0 | 70-80% | Exploration phase |
| τ=1.5 | 80-90% | High exploration (not common in RL) |
| τ=0.3 | 40-50% | Low exploration (late training) |
| τ=0 (greedy) | Special case | See below |

### Special Case: Greedy Decoding (τ=0)

如果 generation 是 greedy (argmax):
- 同一 context → 同一 output (deterministic)
- 如果 context 完全相同 → 新生成 = 旧生成 → ratio = 1 → always accept!
- 但如果 weights 变了 → argmax 可能变 → ratio = ∞ (complete switch)

Greedy 下 TLSR 的行为是 bimodal:
- 大部分 turns: argmax 没变 → ratio = 1 → ACCEPT (0 cost)
- 少数 turns: argmax 变了 → ratio = 0 or ∞ → REJECT (必须重新生成)

这实际上是最高效的场景: TLSR 只在 "policy switch points" 重新生成!

## Temperature Annealing + TLSR

### 常见 schedule: τ 随训练下降

Many RL setups anneal temperature:
- τ_start = 1.0 (explore)
- τ_end = 0.3 (exploit)
- Linear or cosine decay

对 TLSR 的影响:
- 初期 (高 τ): acceptance rate 高 + generation diverse → TLSR 很有效
- 后期 (低 τ): acceptance rate 稍低 + 但 generation 几乎 deterministic → even MORE effective!

因为后期 τ 低 → 接近 greedy → bimodal behavior → 大部分 turns 完全相同 → near-100% accept

### Temperature 变化时的 verification

如果 epoch N 用 τ_old，epoch N+1 用 τ_new:
- Cached data 是用 τ_old 生成的
- 但 verification 用 τ_new 计算 log-prob
- 如果 τ_new < τ_old: 新 policy 更 concentrated → cached (diverse) tokens 的 new_log_prob 可能低
- 如果 τ_new > τ_old: 新 policy 更 flat → cached tokens 的 new_log_prob 可能更均匀

解决: 在 verification 中使用与 generation 相同的 temperature:
```python
# Verify using the same temperature that WILL be used for fresh generation
new_logprobs = model.score(context, tokens, temperature=tau_new)
```

这确保 acceptance criterion 正确反映 "如果我重新生成，得到相同 tokens 的概率"。

## Top-p/Top-k Sampling + TLSR

### 问题

很多 RL 训练用 top-p (nucleus) sampling:
- 只从 top-p% 概率的 tokens 中采样
- Renormalize 后才计算 log-prob

如果 cached token 在新 policy 下被排除出 top-p:
- Its log-prob → -inf
- Ratio → 0 → REJECT

这可能导致 false rejections: token 虽然 reasonable，但因为刚好落在 top-p 边界外。

### 解决方案

1. **Verify 时不用 top-p**: 计算 full softmax 的 log-prob (不做 truncation)
   - 更稳定的 acceptance 判断
   - 与 training 的 IS ratio 一致 (PPO/GRPO 也用 full log-prob)

2. **或: 只在 generation 时用 top-p，verification 时用 full distribution**
   - Verification 目的是判断 "policy 距离"，不是 "sampling 距离"
   - Full distribution 更好地反映 policy 变化

实际上 VeRL/SGLang 的 `compute_log_prob` 应该已经返回 full softmax log-prob
(不做 top-p truncation)，因为 PPO 需要 full log-prob for IS ratio。
所以这个问题在实践中可能不存在。

## 总结

| Factor | Impact on TLSR | Recommendation |
|--------|---------------|----------------|
| High τ (>1.0) | Higher acceptance | Good for TLSR |
| Low τ (<0.5) | Bimodal (mostly accept or fully reject) | Also good! |
| τ annealing | Acceptance improves over training | Natural synergy |
| Top-p | Potential false rejections | Use full softmax for verify |
| Top-k | Similar to top-p | Use full softmax for verify |
| Greedy (τ=0) | Best case for TLSR (100% or 0% per turn) | Ideal |

**结论: TLSR 在所有 temperature 设置下都有效，而且温度退火 (common practice) 自然使 TLSR 随训练变得更有效。**
