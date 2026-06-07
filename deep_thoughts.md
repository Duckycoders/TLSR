# 深层思考：Agentic RL Rollout 加速的统一视角

## 元问题

所有 rollout 加速方案本质上都在回答一个问题：

**"在不降低训练质量的前提下，如何最小化 'useful gradient signal per unit compute'？"**

分解为三个子问题：
1. **哪些 rollout 产生 useful gradient?** (Sample Efficiency)
2. **如何更快地完成一次 rollout?** (Generation Efficiency)  
3. **如何更好地利用等待时间?** (Resource Utilization)

```
                    ┌──────────────────────────────────┐
                    │    Useful Gradient per GPU-Hour   │
                    └──────────────────────────────────┘
                              │
              ┌───────────────┼───────────────────────┐
              ▼               ▼                       ▼
    ┌─────────────┐  ┌──────────────────┐   ┌──────────────────┐
    │ WHICH       │  │ HOW FAST         │   │ RESOURCE         │
    │ rollouts    │  │ each rollout     │   │ utilization      │
    │ matter?     │  │ completes?       │   │ during waits?    │
    └─────────────┘  └──────────────────┘   └──────────────────┘
         │                   │                       │
    POPO, DARTS,       SPEC-RL, TLSR,          EPPWS, ROSE,
    Freshness-Aware,   Seer, SortedRL,         Sleep/Wake,
    ESPO, TSR          SpecActor,              Libra
                       Prefix Reuse
```

## 被忽视的第四维度：减少 rollout 的 NEED

所有现有方案都假设 "我们需要 N 个 rollout"，然后优化如何更快完成它们。
但更根本的问题是：**能不能减少 N 本身？**

### 方向 A: "World Model" 替代部分环境调用

如果我们能预测环境响应（不执行），就能：
- 在 "想象" 中做 exploration → 找到有前途的方向
- 只对有前途的方向做真实 rollout → 验证

这就是 TSR (Tree Search Rollout) 的思路：先搜索，再验证。
但 TSR 没有用 world model，它用 beam search。

**新想法**: 对 coding agent，大量环境响应是可预测的：
- `ls` 的输出 = 文件系统状态（已知，agent 自己修改的）
- `cat file` = 上次 write 的内容
- `grep pattern file` = 可以内部计算
- 只有 `pytest`, `build`, `runtime error` 需要真实执行

如果 agent 自己维护一个 "mental model of file system state"：
- 大部分 bash/file 操作可以内部模拟
- 只在 "需要真实验证" 时调用环境
- 减少 50-70% 环境调用

### 方向 B: "Compressed Exploration"

Agent 的多轮交互中有大量重复模式：
- 编辑文件 → 运行测试 → 看错误 → 修改 → 再测试 (循环)
- 大部分循环中，只有 "修改" 那一步不同

如果我们能识别这些循环：
- 只改变 "修改" 步骤，其他步骤复用
- 这就是 TLSR 的特例：循环内部的非变化步骤自动 accept

### 方向 C: "Hierarchical Rollout"

当前所有方案都在 token/turn 级别优化。
但 agent 决策有层次：
- **策略层**: 决定解决方案路径 (少数几个 high-level decisions)
- **执行层**: 具体的 tool calls 和参数 (大量 low-level tokens)

如果我们可以：
- 在策略层做 exploration (少量 rollout 确定方向)
- 在执行层做 exploitation (用模板/cache 快速生成)

类似 "macro-action" RL：
- 识别 "编辑函数X" 作为一个 macro-action
- 策略 RL 只在 macro-action 之间做选择
- 每个 macro-action 的执行细节可以缓存/模板化

---

## 一个真正新颖的想法："Trajectory Diffing"

### 观察

SPEC-RL 发现连续 epoch 的输出 ~66% token 相同。
在 agentic RL 中，这个比例可能更高——因为大部分 turns 是 "套路化" 的。

但 SPEC-RL 做的是 "逐 token 验证，第一个 rejection 后重新生成"。
TLSR 做的是 "逐 turn 验证，第一个 rejection 后重新生成"。

**两者都有一个问题：rejection 之后完全放弃旧 trajectory。**

### 新想法：跳过 rejection 继续验证

```
Old trajectory: [Turn 0][Turn 1][Turn 2*][Turn 3][Turn 4][Turn 5]
                                    ↑ rejected (policy switch)

TLSR: Accept T0, T1. Reject T2. Re-generate T2-T5 entirely.

NEW: Accept T0, T1. Reject T2. 
     BUT: Check T3 under the assumption that T2 will generate similar context.
     If T3 would also be accepted → skip T3 too!
     Only re-generate T2 (the divergence point).
```

这就像 "git rebase" 的冲突解决：
- 大部分 patch 可以 clean apply
- 只有冲突点需要手动解决
- 冲突点之后的 patch 可能仍然适用

### 为什么这可能 work

Policy switch 通常是局部的：
- Epoch N: agent 用 tool A 在 turn 2
- Epoch N+1: agent 用 tool B 在 turn 2
- 但 turn 3-5 的逻辑（"检查结果 → 处理错误"）可能相同

如果 turn 3 的 action 只依赖于 "环境状态" 而不是 "具体用了哪个 tool"：
- 比如 turn 3 是 "cat output.log" — 这跟 turn 2 用了什么工具无关

### 挑战

- 环境状态可能因 turn 2 的不同而不同 → turn 3 的 env response 不同
- 需要更精细的 "context dependency analysis"
- 可能是一个好的 future work 而不是立即可做的

---

## 另一个新想法："Predictive Abort with Credit Reassignment"

### 观察

ESPO abort 失败 trajectory，省了 token。AGCR 在此基础上重新分配 compute。
但都没有考虑：**abort 的 trajectory 里可能有好的 sub-trajectory**。

### 新想法

```
Trajectory: [T0: good][T1: good][T2: MISTAKE][T3: bad][T4: bad]
Final reward: 0 (failure)

ESPO: Abort at T3, save T4. Total signal: nothing useful.
AGCR: Abort + reallocate. But still no signal from this trajectory.

NEW: Decompose trajectory at T2 (the mistake point).
     - Sub-trajectory [T0, T1]: positive signal (correct actions before mistake)
     - Sub-trajectory [T2-T4]: negative signal (learn to avoid T2's action)
     
     This requires STEP-LEVEL CREDIT ASSIGNMENT (like StepPO/GiGPO).
     But the system optimization is: 
     DON'T abort just because final reward is 0.
     Instead, CONTINUE generating to collect the full negative signal,
     but prioritize the abort if compute is needed elsewhere.
```

这实际上是 "ESPO + StepPO" 的结合：
- StepPO 告诉我们每个 step 的 value
- ESPO 用它来决定何时 abort
- 但如果 step value 是 "bad at this step but good info for learning" → don't abort

Trade-off: 
- 更多 tokens 生成（不abort）→ 更多 gradient signal
- vs 更少 tokens 生成（abort）→ 更多 trajectories 可以跑

最优解取决于 gradient signal density。

---

## 最终总结：我认为最有价值的贡献方向

1. **TLSR (Turn-Level Speculative Rollout)** — 独特定位、理论清晰、实验可验证
   - 可以写论文
   - 可以实现到 SGLang/veRL
   - 不需要 GPU 做理论分析和 POC

2. **SGLang /batch_verify_logprobs API** — 生态基础设施
   - 使能 TLSR + SPEC-RL + PPO log_prob
   - 不需要 GPU 做 API 设计和调度逻辑
   - 直接贡献到 SGLang #24119

3. **EPPWS** — 观察简单但没人做
   - 可以是论文的一个 section 或 workshop paper
   - 纯调度逻辑，不需要 GPU
   - 贡献到 AgentRL 或 Relax

4. **Trajectory Diffing** — 最 novel 但最有风险
   - "跳过 rejection 继续验证" 的 idea
   - 需要更多理论工作来证明可行性
   - 可以作为 future work 在 TLSR 论文里讨论
