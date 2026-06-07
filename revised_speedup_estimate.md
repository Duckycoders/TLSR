# 修正：基于 CodeScout 的真实 Tool Usage Pattern

## 发现

CodeScout (2603.17829) 报告：RL 训练后的 coding agent 主要用:
- `rg` (ripgrep): 搜索代码
- `sed`: 编辑文件
- `cat`: 读文件
- `find`: 查找文件

这些都是：
1. ✅ 确定性的
2. ✅ 非常快 (< 200ms)
3. ✅ 占大部分 turn

## 对 TLSR 加速估算的修正

### 之前的假设（基于 "typical agentic tasks"）：
- avg env time: 2000ms
- avg gen time: 800ms
- Total per turn: 2800ms
- TLSR 的 env savings 是大头

### 修正后（基于 CodeScout 真实数据）：
- avg env time: ~150ms（大部分是 rg/cat/sed/find）
- avg gen time: 800ms
- Total per turn: 950ms
- TLSR 的 generation savings 是大头

### 修正后的 speedup 计算

对 15-turn trajectory, 60% acceptance rate:
- 9 accepted turns: savings = 9 × (800ms gen + 150ms env) - 9 × 5ms verify = 8505ms
- 6 rejected turns: cost = 6 × (800ms + 150ms) = 5700ms
- Baseline: 15 × 950ms = 14250ms
- TLSR: 9 × 5ms + 6 × 950ms = 45ms + 5700ms = 5745ms
- **Speedup: 14250 / 5745 = 2.48x**

这比之前的 1.75x（moderate 条件）更好！因为：
- env time 短 → total per turn 小 → verification cost fraction 更低
- 5ms verify vs 950ms total = 0.5% overhead per turn

### 关键 insight

**在快速确定性环境下（SWE-Bench coding），TLSR 的主要价值不是省 env calls，而是省 generation time。**

每个 accepted turn 省 800ms generation + 150ms env = 950ms
只花 5ms verification
净省 945ms per accepted turn

### 对比 SPEC-RL (同场景)

SPEC-RL 在同场景下：
- Token-level: 66% token reuse
- 但每个 accepted token 只省 ~10ms (one decode step)
- 对 80-token turn: 省 66% × 80 × 10ms = 528ms per turn

TLSR:
- Turn-level: 60% turn acceptance
- 省 950ms per accepted turn

对 60% 的 turns (9 turns): TLSR 省 9 × 945 = 8505ms
对 100% 的 turns (15 turns): SPEC-RL 省 15 × 528 = 7920ms

**TLSR 和 SPEC-RL 在快速 env 下 speedup 相当（~2.5x），但 TLSR：**
- 不需要逐 token 验证（更简单的实现）
- 验证成本更低（1 prefill vs N prefills）
- 可以跳过 env calls（SPEC-RL 不行）
- 更好的理论保证（CLT concentration）

### 在 slow env 场景下 (WebArena, Docker tasks)

- avg env time: 5000ms
- Total per turn: 5800ms
- 9 accepted turns: savings = 9 × (5800 - 5) = 52155ms
- 6 rejected turns: cost = 6 × 5800ms = 34800ms
- Baseline: 15 × 5800 = 87000ms
- TLSR: 45ms + 34800ms = 34845ms
- **Speedup: 87000 / 34845 = 2.50x**

有趣：speedup 大致不变（~2.5x），因为 verification cost (5ms) 在两种情况下都 negligible。
关键是 **acceptance rate** 决定加速，而不是 env speed。

## 结论

TLSR 的 speedup 主要由 **acceptance rate** 决定，对 env speed 不敏感：
- Fast env (SWE-Bench coding): 2.5x
- Slow env (WebArena, Docker): 2.5x
- Very slow env (full CI pipeline): 2.5x

这是因为 verification cost (5ms) << 任何 env time。
唯一影响是 EPPWS 的收益：slow env 给更多 idle time → EPPWS 更有效。

最终建议：
- **TLSR 单独**: ~2.5x (所有场景)
- **TLSR + EPPWS**: ~2.5x × 1.3x = ~3.2x (slow env 场景)
- **TLSR + POPO (30% filtering)**: 有效 compute = 30% × (40% gen + 60% × 0.5%) ≈ 12% → ~8x
- **TLSR + all**: 叠加效果约 5-8x (保守)
