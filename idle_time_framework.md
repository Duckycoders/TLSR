# Idle Time Utilization: A Unified Framework

## 观察：Agent RL 有大量 "idle" GPU 时间

来自多篇论文的独立观察：
- Heddle: "severe straggler effect" from tool calls
- Libra: env execution 期间 GPU 闲置
- ROSE: serving GPU 的空闲周期可做 RL
- VeRL: sleep/wake 机制切换 GPU 用途

所有这些都在说同一件事：**多轮 agent 的 tool execution 创造了大量 GPU 空闲时间**。

## 空闲时间可以做什么？

### 现有方案的利用方式：

| 方案 | 做什么 | 空闲源 | 收益 |
|------|--------|--------|------|
| Heddle | 迁移 KV cache 到更好节点 | tool execution | 减少下一 turn 的 prefill |
| ROSE | 在 serving GPU 做 training | serving idle | 弹性算力 |
| VeRL Sleep/Wake | 切换给 training | rollout 结束后 | GPU 复用 |
| ROLL Flash | 开始处理下一个 batch | 当前 batch 的 env wait | 吞吐提升 |
| Seer | 预测性调度（提前安排） | 预估的 idle 时间 | 减少等待 |

### EPPWS 的独特位置：

| 我们的方案 | 做什么 | 空闲源 | 收益 |
|------------|--------|--------|------|
| EPPWS | weight sync | tool execution | 消除 sync stall |

**为什么 EPPWS 没有人做**：
1. Weight sync 传统上是一次性操作（训练结束后 broadcast）
2. 没人想到可以把它拆分成 "分桶" 在多次 idle 时间内完成
3. SparseRL-Sync 刚出来（2026.05），之前 sync 太慢（45s for 106B）做不了渐进式
4. 只有在 agentic RL（有多次 env idle）+ sparse sync（数据量小到能分桶）的组合下才有意义

## 更激进的想法：Idle Time Computing Marketplace

如果我们把 agent 的 tool execution idle time 看作一个 "资源池"：
- 每次 env call 创造一个 idle slot：(GPU_id, duration_estimate)
- 一个 "idle scheduler" 把各种任务分配到这些 slot 里

可以做的事情（按优先级）：
1. **Weight sync buckets** (EPPWS) — 最高优先级，直接影响下一步生成
2. **KV cache prefetch** (Heddle) — 提前准备下一 turn 的 prefix
3. **Value function estimation** — PPO 需要的 V(s) forward pass
4. **Speculative pre-verification** — 提前验证下一 epoch 可能的 trajectory
5. **Batch scoring** — 计算 replay buffer 中数据的 staleness

## 形式化

```
DefineIdleSlot = {
    gpu_id: int,
    start_time: float,
    estimated_duration: float,  # predicted env wait
    actual_duration: float,     # real env wait (unknown until done)
    preemptible: bool,          # can be interrupted if env returns early
}

class IdleTimeScheduler:
    """Schedules background tasks into env-execution idle slots."""
    
    def __init__(self, tasks_by_priority):
        self.tasks = tasks_by_priority  # sorted by urgency
    
    def schedule(self, idle_slot):
        """Given a new idle slot, assign the highest-priority task that fits."""
        for task in self.tasks:
            if task.estimated_time <= idle_slot.estimated_duration * 0.8:
                # 80% safety margin
                assign(task, idle_slot)
                return
        # No task fits → leave GPU idle (rare for long env calls)
```

## 与 TLSR 的联合

```
TLSR + EPPWS + Idle Scoring:

1. Epoch N trains → new weights
2. Before starting Epoch N+1 rollout:
   
   [Verify T0] → [Env T0: sync bucket 1] → [Verify T1] → [Env T1: sync bucket 2]
   → ... → [Verify Tk: REJECT] → [Env Tk: sync remaining buckets]
   → [Generate T_{k+1}..T_N with FULLY SYNCED new weights]
   
   Timeline:
   - Verification: 5ms × 15 turns = 75ms total
   - Env execution (for accepted turns): 2s × k turns (happening regardless)
   - Weight sync: hidden entirely in env execution time
   - Fresh generation: only T_{k+1}..T_N (with new weights already loaded!)
   
   Net visible time: 75ms + k × 2000ms + (N-k) × 2800ms
   vs baseline: 2s (sync) + N × 2800ms
   
   Savings: 2s (sync elimination) + k × (2800 - 2000 - 5)ms ≈ 2s + k × 795ms
```

## 这组合的真正价值

不是每个单独方法的加速（TLSR 2x, EPPWS 1.3x），而是它们的 **synergy**：
- EPPWS 需要 idle time → TLSR 的 accepted turns 提供了 env execution idle time
- TLSR 需要 new weights → EPPWS 在 idle time 里就把 sync 做完了
- 结果：zero-stall pipeline where verification, env execution, and weight sync all overlap
