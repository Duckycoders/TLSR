# TLSR 在 Multi-Agent RL 中的适用性分析

## Multi-Agent RL 的独特问题

From "RL for LLM-based Multi-Agent Systems" (2605.02801):

1. **"The slowest sub-agent gates the whole trace"** — 长尾问题加剧
2. **Credit diffusion** — team reward 难以归因到个体 agent
3. **Non-identifiability** — 未选择的 agent spawn/delegation 路径无法推断
4. **Variable graph structure** — 不同 epoch 可能有不同的 agent 拓扑

## TLSR 在 Multi-Agent 中能 work 吗？

### 情况 1: 固定拓扑 (parallel agents, same task decomposition)
例如: Agent A 做搜索, Agent B 做编码, Agent C 做测试

TLSR 可以 per-agent 独立验证:
- 如果 Agent A 的 policy 没变 → 复用 A 的 trajectory
- 即使 Agent B 的 policy 变了 → B 重新生成
- 只要 A 和 B 之间的交互是通过 env/orchestrator 传递 → 独立性成立

### 情况 2: 动态拓扑 (variable agent spawn)
例如: Orchestrator 决定产生几个 sub-agent

这里 TLSR 很难直接应用:
- 不同 epoch 的 agent 数量可能不同
- 拓扑变了 → 所有下游 turn 的 context 变了
- 基本上只有 orchestrator 的 turn 0 (spawn decision) 可以验证

### 情况 3: 协作 debate (agents 交替对话)
例如: Agent A 提出方案, Agent B 质疑, Agent A 修改

TLSR 的 turn 概念可以映射到 "agent 发言":
- Turn 0: A 的第一次发言
- Turn 1: B 对 A 的回应
- Turn 2: A 的修改

验证: 如果 A 的 policy 没变 → Turn 0 大概率 accept
      如果 B 的 policy 没变 → Turn 1 大概率 accept (given Turn 0 相同)
      链式: 只要任何一方的 policy 大变 → 从该点 reject

### 结论: 固定拓扑 multi-agent 直接适用 TLSR

主要场景 (ROLL Co-Design 论文的设置):
- 多个 agents 处理不同子任务
- 每个 agent 有自己的 policy (可能是同一模型的不同 prompt)
- Per-agent TLSR: 每个 agent 独立维护 trajectory cache

## Multi-Agent TLSR 的独特优势

### "Slowest Agent Gating" 问题的缓解

标准: 所有 agents 都重新 rollout → 等最慢的
TLSR: 快速 agents 的 trajectory 被 verify+reuse → 不需要等它们重新生成
      只有 policy 变化大的 agent 需要重新生成
      → 等待时间 = max(变化大的 agents) 而非 max(all agents)

如果只有 1/4 agents 的 policy 大变:
- Standard: 等所有 4 个 agents 完成 → bottleneck = slowest agent
- TLSR: 3 个 agents 几乎 instant (verify only) → bottleneck = 那 1 个需要重新生成的

加速 = 可能远超 single-agent 的 2.5x！

### Orchestrator-Level TLSR

最高级别的优化:
- Orchestrator 决定 "派哪些 agents 做什么"
- 如果 orchestrator policy 没变 → 整个任务分解相同
- → 所有 sub-agents 的 context 相同 → 可以按 single-agent 方式 verify

```python
# Multi-Agent TLSR 伪代码
async def multi_agent_tlsr_rollout(task, agent_caches, agent_verifiers):
    # Step 1: Verify orchestrator's task decomposition
    orch_cache = agent_caches["orchestrator"]
    orch_plan = orch_cache.get(task)
    
    if orch_plan and orchestrator_verifier.accept(orch_plan):
        # Same decomposition → verify each sub-agent independently
        sub_results = await asyncio.gather(*[
            single_agent_tlsr(subtask, agent_caches[agent_id], agent_verifiers[agent_id])
            for agent_id, subtask in orch_plan.items()
        ])
    else:
        # Orchestrator changed → fresh decomposition → fresh everything
        sub_results = await fresh_multi_agent_rollout(task)
    
    return aggregate(sub_results)
```

## 这是否值得单独写？

可能不够一篇独立论文，但作为 TLSR 论文的 Section 5.X (Extensions) 很有价值:
- 展示 TLSR 的思想不局限于 single-agent
- Multi-agent 场景下加速可能更大 (slowest-agent-gating 缓解)
- 固定拓扑直接适用，动态拓扑是 future work
