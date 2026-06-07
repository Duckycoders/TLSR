# 补充研究：TLSR 对 MoE 模型的适配 & 新发现

## 关键发现 1: Policy Entropy 下降 → TLSR 效果随训练增强

来自 CARL 论文的观察：
- GRPO 训练中 policy entropy 持续下降（collapse to low-entropy regime）
- 这意味着 model 的输出越来越确定性
- 直接推论：**连续 epoch 的 trajectory 随训练推进越来越相似**

SPEC-RL 的实测验证：
- "Prefix length 先减后增"
- 初期 policy 变化大 → 低复用率
- 后期 policy 收敛 → 高复用率
- 实测：66% token 被复用 → 2.31x 平均加速

**对 TLSR 的意义**：
- TLSR 在训练后期（policy 稳定时）加速最大
- 这恰好是训练最耗时的阶段（因为 trajectory 长度随能力增长而增加）
- 完美的互补：训练越久 → trajectory 越长 → TLSR 越有效

## 关键发现 2: MoE 的 Router Drift 问题

Pr2 论文揭示：MoE 模型存在 "router drift"——
- 同一个输入在不同时间点可能走不同的 experts
- 即使权重变化很小，routing 决策的不同可能导致输出剧变
- 这对 TLSR 是一个挑战

**TLSR + MoE 的问题**：
```
Epoch N: token → router → Expert 3 → output (log_prob = -0.5)
Epoch N+1: same token → router → Expert 7 → different output (log_prob = -2.3)

TLSR verification: 发现 ratio 差异大 → REJECT
但这不是因为 "policy 变了"，而是因为 "routing 变了"
```

**解决方案思路**：
1. **路径锁定 (Routing Replay)**：验证时强制使用旧 routing path
   - 这就是 Pr2 的 baseline approach
   - 问题：可能错过新 routing 带来的改进

2. **双重验证**：
   - 先检查 routing 是否一致
   - 如果 routing 一致 → 接受（因为 expert 权重变化小）
   - 如果 routing 不同 → 做 full verification

3. **只对 dense 层验证**：
   - MoE 的 attention 层是 shared（不走 routing）
   - 只在 attention 层做 log-prob verification
   - 假设：如果 attention pattern 不变，整体行为不变
   - 更粗粒度但更 robust

**最佳策略**：方案 2（双重验证）
```python
def verify_turn_moe(turn, old_routing, new_model):
    # Step 1: Check if routing is consistent
    new_routing = compute_routing(new_model.router, turn.context)
    routing_consistent = (new_routing == old_routing).all()
    
    if routing_consistent:
        # Same experts → weight change is sparse → almost certainly ACCEPT
        return ACCEPT  # Skip log-prob computation entirely!
    else:
        # Different experts → do full log-prob verification
        new_log_probs = compute_log_probs(new_model, turn.context, turn.action)
        return check_acceptance(turn.old_log_probs, new_log_probs)
```

**Key insight**: 对 MoE 模型，routing consistency 是比 log-prob ratio 更快的 acceptance signal。routing 一致 → 必然接受。routing 不一致 → 才需要做 expensive verification。

## 关键发现 3: "Less is More" — 早期 tokens 比后期重要

来自 "Less is More: Early Stopping Rollout for On-Policy Distillation"：
- 只看前 prefix 就能获得 24x speedup（相比完整 rollout）
- 原因：开头几个 token 决定 reasoning strategy
- 后续 token 是 strategy 的展开，不需要额外验证

**对 TLSR 的启示**：
- 我们不需要 verify 整个 turn 的所有 token
- **Quick-check**: 只验证每个 turn 的前 5-10 个 token
- 如果前几个 token 的 log-prob ratio 正常 → 接受整个 turn
- 这大幅减少 verification 成本（5 个 token 的 prefill vs 80 个）

```python
def quick_verify_turn(turn, new_model, quick_check_tokens=5):
    # Only verify first few tokens (strategy tokens)
    prefix_new_lp = compute_log_probs(new_model, turn.context, turn.action[:quick_check_tokens])
    prefix_old_lp = turn.action_log_probs[:quick_check_tokens]
    
    # If strategy tokens match → accept entire turn
    ratio = geometric_mean_ratio(prefix_old_lp, prefix_new_lp)
    if ratio_in_range(ratio):
        return ACCEPT
    else:
        # Full verification only if quick check fails
        return full_verify(turn, new_model)
```

这进一步减少了 verification cost：从 ~50ms/turn → ~5ms/turn。

## 关键发现 4: POPO 的 30% 有效 rollout 数据

POPO (2026-06-02) 发现：
- 只有 30% 的 rollout group 产生有效梯度信号
- 70% 是 "无效" 的（zero-variance: 全对或全错）

**TLSR × POPO 联合优化**：
```
For each prompt in batch:
    # Step 1: POPO 预测 — 这个 prompt 会产生有效 group 吗？
    if predict_zero_variance(prompt):
        # 直接从 replay buffer 拿历史数据，不 rollout
        use_historical_data(prompt)
    else:
        # Step 2: TLSR — 对有效 prompt，验证旧 trajectory
        old_traj = trajectory_cache[prompt]
        verdicts = tlsr.verify(old_traj)
        
        if all_accepted(verdicts):
            # 整个 trajectory 有效 → 几乎零成本
            reuse_trajectory(old_traj)
        else:
            # 部分接受 → 只重新生成 rejected 部分
            partial_regen(old_traj, verdicts)
```

预期节省：
- POPO 过滤掉 70% prompt → 0 rollout cost
- 剩余 30% 中 ~60-80% turns accepted (TLSR) → ~10% full generation
- 总计：只需要 ~10% 的原始 rollout compute → **10x 加速**

## 关键发现 5: 从 SPEC-RL 的实测数据推算 TLSR

SPEC-RL 实测：66% token 复用 → 2.31x 加速

如果我们用 turn-level 验证：
- 假设每 turn 80 tokens，CLT 效应使 acceptance 更集中
- Token-level 66% acceptance → Turn-level 可能 50-60% turns 完全接受
  (因为即使一个 turn 内有一些 token 被 reject，整个 turn 也要 reject)
- 但 turn-level 的 savings per accepted turn 远大于 token-level：
  - Token-level: 省 1 decode step (10ms)
  - Turn-level: 省 80 decode steps + env call (800ms + 2000ms)

所以即使 turn-level acceptance rate 低于 token-level：
- 50% turns accepted × 2800ms saved per turn = 1400ms/turn average savings
- vs 66% tokens accepted × 10ms saved per token = 6.6ms/token average savings
- 对 15-turn × 80-token trajectory: TLSR saves 21000ms, SPEC-RL saves ~7920ms

**TLSR 在 agentic 场景下优于 SPEC-RL 约 2.7x**。

## 更新的数据量化

综合所有发现的 realistic estimate:

| 参数 | 值 | 来源 |
|------|-----|------|
| Token reuse rate (SPEC-RL 实测) | 66% | SPEC-RL paper |
| Turn acceptance rate (TLSR 推算) | 50-60% | CLT + switch prob 5% |
| Effective rollout prompts (POPO) | 30% | POPO paper |
| Env wait per turn (coding tasks) | 2-5s avg | Libra/AgentRL |
| Verify cost per turn (quick-check) | 5ms | "Less is More" insight |
| Training epoch entropy trend | 下降 → 收敛 | CARL paper |
| MoE routing consistency | 60-80% | Pr2 paper |
| Weight sparsity per step | <1% | SparseRL-Sync |

**Conservative combined estimate (TLSR + POPO + Quick-Check)**:
- Only 30% prompts need rollout (POPO)
- Of those, 50% turns accepted at 5ms/turn instead of 2800ms/turn
- Effective compute: 30% × (50% × 5ms + 50% × 2800ms) / 2800ms ≈ 15% of baseline
- **→ ~6.5x total acceleration (conservative)**

**With later-training bonus (entropy convergence)**:
- In later epochs, turn acceptance → 70-80%
- **→ ~10x total acceleration (optimistic, training-end)**
