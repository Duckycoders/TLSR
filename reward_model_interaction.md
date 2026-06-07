# Reward Model Changes & TLSR

## 场景分类

### Case 1: Verifiable Reward (most agentic RL)
- SWE-Bench: test suite pass/fail (确定性)
- Math: answer correct/incorrect (确定性)
- WebArena: task completion check (确定性)

对 TLSR 的影响: **无**
- Reward 由环境决定，不是模型
- 如果 trajectory 被 TLSR 接受 → 同样的 actions → 同样的 env response → 同样的 reward
- Reward 完全可以复用

### Case 2: Learned Reward Model (RLHF)
- Reward model 是一个 neural network
- 可能在训练过程中被 fine-tune / update
- 如果 reward model 变了 → 旧 trajectory 的 reward 可能不对

对 TLSR 的影响: **需要 re-score**
- TLSR 接受的 trajectory 的 action sequence 仍然有效
- 但 reward 需要用新 reward model 重新计算
- 开销: 一次 reward model forward pass per trajectory (~比 generation 快 10x)

解决方案:
```python
def tlsr_with_learned_reward(cached_traj, new_reward_model):
    # TLSR verification 正常进行（检查 policy log-prob）
    accepted_turns = tlsr_verify(cached_traj)
    
    # 即使 trajectory 被 accept，reward 需要重新计算
    # 因为 reward model 可能已 update
    new_reward = new_reward_model.score(accepted_turns)
    
    # 开销: 1 forward pass of reward model
    # (much cheaper than generation: ~50ms vs ~800ms × 15 turns)
    
    return accepted_turns, new_reward
```

### Case 3: Self-Reward (model 自己评估)
- 有些方法用 policy model 本身做 reward
- 训练时 policy 变 → self-reward 也变
- 即使同样的 trajectory → reward 可能不同

对 TLSR 的影响: **reward 必须重新计算，但 trajectory 仍可复用**
- 关键: TLSR 验证的是 "action generation"，不是 "reward"
- Accept/reject 决策基于 log-prob ratio (policy)
- Reward 重算是独立步骤

### Case 4: Online Reward Update (reward 和 policy 同步训练)
- 有些方法交替训练 reward model 和 policy
- 每几步更新一次 reward model

对 TLSR 的影响:
- 如果 reward model 不变 → 完全无影响 (Case 1)
- 如果 reward model 小幅变化 → reward re-score (Case 2)
- 开销: reward model forward pass (negligible vs generation)

## 结论

TLSR 的核心贡献是 **generation skipping**，不是 **reward skipping**。

- Generation: TLSR 省掉（用 verify 替代）✓
- Environment execution: TLSR 省掉（确定性场景）✓  
- Reward computation: 通常仍然需要做，但开销很小（<<generation）

唯一例外: Verifiable reward (SWE-Bench test pass) — reward 完全由 env 状态决定
→ 如果 env 状态相同（确定性 + accepted turns）→ reward 也相同
→ 不需要重新计算 reward → 完全零 overhead reuse!

## 这对论文意味着什么

论文应该分两种情况讨论:
1. **Verifiable reward (primary use case)**: TLSR 复用 trajectory + reward → 完全零开销
2. **Learned reward**: TLSR 复用 trajectory, re-score reward → 轻微开销 (~50ms/trajectory)

两种情况下 generation savings 都是一样的 → 主要加速不受影响。
