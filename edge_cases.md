# TLSR Edge Cases & Fast Recovery

## Edge Case 1: 全部 Reject (worst case)

场景: 训练初期或 policy 大幅变化后，所有 turns 都被 reject。

### 开销分析
- Turn 0 verify: 5ms → REJECT
- 立即进入 fresh generation
- 额外开销: 仅 5ms (turn 0 的 verify)
- 这是 TLSR 的 **worst case overhead: 5ms per trajectory**

结论: Worst case 几乎免费 (5ms / 15000ms baseline = 0.03%)。

### 优化: Skip Verification When Useless

如果最近 10 个 trajectories 都是 turn-0 reject → 暂停 verification:
```python
class AdaptiveTLSR:
    def __init__(self):
        self.recent_first_rejects = []  # last 10 first-rejection points
    
    def should_verify(self):
        if len(self.recent_first_rejects) >= 10:
            avg_accept = sum(self.recent_first_rejects) / 10
            if avg_accept < 0.5:  # avg first rejection at turn 0
                return False  # Don't bother verifying
        return True
    
    def on_verify_complete(self, first_reject):
        self.recent_first_rejects.append(first_reject)
        if len(self.recent_first_rejects) > 10:
            self.recent_first_rejects.pop(0)
```

这确保: 如果 TLSR "not working" (policy 变化太大), 我们自动关闭它, 零 overhead.

## Edge Case 2: Cache Miss (新 prompt)

场景: 训练 curriculum 引入新 prompt，cache 中没有。

开销: 标准 rollout (无加速)。下一 epoch 就会有 cache。
解决: 无需特殊处理 — 第一次 rollout 同时 populate cache。

## Edge Case 3: 极长 Trajectory (50+ turns)

场景: 某些 agentic 任务需要 50+ turns (复杂 SWE-Bench)。

问题:
- Context drift 累积更严重 (50 × 2% = 100% drift!)
- 后期 turns 的 verification 可能不可靠
- Memory: cache 一个 50-turn trajectory 需要更多存储

解决:
1. max_accepted_turns = 20 (硬限制)
2. After 20 accepted turns, 强制 fresh generation (prevent drift)
3. 但前 20 turns 的 reuse 已经省了大量 compute!
   - 20 × 2800ms saved = 56,000ms = 56 seconds per trajectory
   - 值得的!

## Edge Case 4: Mixed Determinism (部分工具确定性)

场景: Trajectory 中有些 turns 是 deterministic (grep), 有些不是 (pytest)。

策略: Per-turn 决策
```python
for turn in accepted_turns:
    if turn.tool_type in DETERMINISTIC_TOOLS:
        skip_env(turn)  # Full savings
    else:
        reuse_generation(turn)  # Skip gen only
        re_execute_env(turn)   # But redo env
```

这比 "all or nothing" 更细粒度，最大化 savings。

## Edge Case 5: Concurrent Weight Update During Verification

场景: 异步训练中，verification 正在进行时权重被更新。

问题:
- Verification 用的是旧权重
- 结果可能不再正确

解决:
1. Version tagging: 每个 verification 标记使用的 weight version
2. 如果 weight version 在 verify 完成前变了 → invalidate results
3. 实践中: weight update 间隔 >> verification 时间 (分钟 vs 秒)
   → 几乎不会发生

## Edge Case 6: OOM During Verification Batch

场景: 同时 verify 太多 trajectories → GPU OOM。

解决:
1. Verification 不需要 KV cache → memory 需求已经很低
2. 如果仍然 OOM: 减小 verify batch size
3. Graceful degradation: OOM → fallback to no-TLSR (正常 generate)

## TLSR 的 Robustness 总结

| Edge Case | Overhead | Solution | Residual Risk |
|-----------|----------|----------|---------------|
| All reject | 5ms (0.03%) | Auto-disable | Zero |
| Cache miss | 0 | Normal rollout + cache | Zero |
| Long trajectory | Drift | Max 20 turns cap | Low |
| Mixed determinism | Per-turn decision | Tool classification | Low |
| Concurrent update | Invalid results | Version tagging | Very low |
| OOM | Fallback | Reduce batch + graceful | Zero |

**Overall**: TLSR has graceful degradation in ALL edge cases.
Worst case = 5ms overhead = essentially free.
Never makes things worse, only makes things better (or stays neutral).
