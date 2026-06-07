# TLSR 在不同 RL 算法下的表现差异

## GRPO vs PPO 对 TLSR 的影响

### GRPO (Group Relative Policy Optimization)
- 同一个 prompt 生成 G 个 response（group sampling）
- 计算 group 内相对 advantage（无需 critic）
- KL regularization: β × KL(π_θ || π_ref)

**TLSR 在 GRPO 下的特殊优势**:
1. Group 中的所有 G 个 response 共享同一 prompt
   → 所有 G 个 trajectory 的 turn 0 context 相同
   → 可以 batch verify 所有 turn 0（一次 prefill）
   → 如果 turn 0 accepted，G 个 response 都省了 turn 0 的 gen + env

2. GRPO 的 KL penalty 天然限制了 policy change
   → KL 小 → acceptance rate 高
   → GRPO 比 PPO 对 TLSR 更友好

3. GRPO 不需要 value function
   → 不需要验证 value estimation 的正确性
   → TLSR-accepted data 可以直接用于 advantage 计算

**GRPO 的问题**:
- Group 内所有 response 的 advantage 计算需要所有 response 的 reward
- 如果 TLSR 接受了一些旧 trajectory 但它们的 reward 已经过时怎么办？
- 答案：reward 是 environment 给的，不受 policy 影响
  - 如果 trajectory 被 TLSR 接受 → actions 相同 → env response 相同 → reward 相同
  - 所以旧 reward 仍然有效！

### PPO (Proximal Policy Optimization)
- 需要 value function V(s) 估计
- Advantage = R - V(s) 或 GAE
- Clip ratio: ratio ∈ [1-ε, 1+ε]

**PPO 下 TLSR 的额外考虑**:
1. Value function 需要 TLSR-accepted states 的估计
   - 如果 state 相同 → V(s) 不变 → 可以复用
   - 如果 context 有 drift → V(s) 可能不准确
   - 解决：用新 value model forward pass 更新 V(s)
   - 这比 generation 便宜（一次 forward pass vs autoregressive decode）

2. PPO 的 clip 机制已经处理了 off-policy bias
   - TLSR-accepted data 的 ratio ≈ 1（在 clip 范围内）
   - 不会被 clip → full gradient signal
   - 这是最理想的情况！

3. GAE 需要 sequential value estimates
   - 如果 TLSR 接受了 T0..Tk → 需要 V(s_0)..V(s_k)
   - 这些可以 batch forward pass 获得（一次 prefill）
   - 额外成本：O(k) forward pass（但不需要 decode）

### DAPO (Decoupled Alignment Policy Optimization)
- 分离 clip 上下界
- 更大的探索空间
- SPEC-RL 在 DAPO 上获得了最高加速 (2.88x)

**DAPO 下 TLSR 特别有效的原因**:
- DAPO 的 clip 上界比 PPO 更大 → 允许更大的 ratio
- 这意味着 TLSR 的 acceptance threshold 可以更宽松
- 更宽松 → 更多 turns accepted → 更高加速

## 算法-系统 Co-design 建议

```
最佳组合: GRPO + TLSR

原因:
1. GRPO 的 KL penalty 自然限制 policy change → 高 acceptance rate
2. GRPO 的 group sampling + TLSR 的 batch verify = 极高效率
3. GRPO 不需要 value function → 省去 value estimation 开销
4. GRPO 的 relative advantage 不受 trajectory age 影响

次佳: DAPO + TLSR
原因: DAPO 的宽 clip → 宽 acceptance → 最高 reuse rate

最差: PPO + TLSR
原因: PPO 需要额外 value estimation for accepted turns
但仍然有效 — 只是额外一些 forward pass overhead
```

## 量化差异

假设 15-turn trajectory, KL penalty 使得 KL ≈ 0.03/step:

| 算法 | Effective ε | E[accepted turns] | TLSR speedup |
|------|------------|-------------------|--------------|
| GRPO (β=0.04) | 0.03 | 8-10 | 2.5-3.5x |
| DAPO (wide clip) | 0.05 | 6-8 | 2.0-2.5x |
| PPO (clip=0.2) | 0.03 | 8-10 | 2.0-3.0x* |
| PPO + KL (β=0.01) | 0.02 | 10-12 | 3.0-4.5x |

*PPO lower because of value estimation overhead for accepted turns

## GRPO + TLSR 的完整 pipeline

```
Epoch N:
  For each prompt p:
    Generate G responses (autoregressive + env calls)
    Store trajectories in cache: cache[p] = [traj_1, ..., traj_G]
    Compute rewards: [r_1, ..., r_G]
    Train with GRPO
    
Epoch N+1:
  For each prompt p:
    # TLSR Phase
    For each cached traj_i in cache[p]:
      verified_turns = tlsr_verify(traj_i, π_{N+1})
      if all turns accepted:
        # Zero-cost trajectory! Reuse entirely.
        reuse traj_i with same reward r_i
      else:
        # Partially reuse, then re-generate
        regenerate from rejection point
        Re-execute env from rejection point
        Compute new reward
    
    # GRPO computation
    advantages = compute_group_relative_advantage(rewards)
    update policy with GRPO objective
```

关键效率：如果 TLSR 能在 epoch N+1 中 fully accept 6/8 trajectories:
- 只需要重新生成 2/8 trajectories
- 那 2 个也从 rejection point 开始（不是从头）
- 总 generation compute: ~25% of baseline → 4x speedup
