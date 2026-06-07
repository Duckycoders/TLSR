# TLSR Beyond Training: Inference-Time Agent Acceleration

## 新方向: "Agent Response Caching" for Production Serving

### 观察

在 production 中，coding agents 经常处理相似的任务:
- 多个用户遇到相同类型的 bug
- CI/CD pipeline 重复运行类似的修复
- 同一 codebase 的不同 PR 有相似的 review pattern

如果之前的 agent session 的 trajectory 被缓存:
- 新的相似请求可以 "warm start" from cached trajectory
- 验证 cached actions 在新 context 下是否仍然有效
- 这就是 **inference-time TLSR**!

### Training-Time vs Inference-Time TLSR

| | Training TLSR | Inference TLSR |
|---|---|---|
| Cache source | Same prompt, prev epoch | Similar prompt, prev request |
| Verification | π_new vs π_old (weight change) | Same model, different context |
| Accept criterion | IS ratio (policy change) | Semantic similarity + logprob |
| Benefit | Training speedup | Serving latency reduction |
| Risk | Slight off-policy | Incorrect action for new context |

### Inference-Time 的 Verification Challenge

Training TLSR: 完全相同的 prompt → 只需检查 policy change
Inference TLSR: 相似但不同的 prompt → 需要检查 context relevance

两种方案:
1. **Exact match**: 完全相同的 prompt → 直接复用 (like HTTP cache)
2. **Semantic match**: 相似的 prompt → verify actions under new context

对 coding agents:
- Bug fix pattern: "TypeError in function X" → 之前修过类似的
- 完全相同: 重新打开同一个 issue → 完全复用
- 语义相似: 不同文件但相同 pattern → 需要 contextual verification

### 与 "Policy-Driven Runtime Layer" (2605.27744) 的关系

那篇论文做了:
- "Speculative agent execution": 预测下一步并预执行
- "Survival-based eviction": 基于 agent identity 的 cache
- "Between-step prefetch": 在 turns 之间预加载

TLSR 可以为它提供:
- 更精确的 "speculative execution" 基础（基于 log-prob verification 而非 heuristic prediction）
- Turn-level 的 cache granularity（而非整个 trajectory 或单个 step）

### 产品化场景

#### Scenario 1: Coding Copilot with TLSR Cache

```
User 1: "Fix the TypeError in auth.py"
Agent trajectory: [read auth.py] → [find error] → [edit line 42] → [test] → ✓
→ Cache: key=("TypeError", "auth.py"), value=trajectory

User 2 (next day): "Fix the TypeError in auth.py" (same issue reopened)
→ Cache HIT! Verify: read auth.py → same content? → same edit needed? → REUSE
→ Latency: 100ms (verify) vs 30s (full agent loop)
```

#### Scenario 2: CI/CD Auto-Fix with Pattern Cache

```
CI fails: "test_payment.py::test_refund FAILED - AssertionError"
Agent trajectory pattern: [read test] → [read source] → [fix assertion] → [rerun] → ✓
→ Cache: key=("assertion_fail", "test_payment"), value=trajectory_pattern

Next CI fail: Same test, different assertion
→ Cache HIT! Verify: similar pattern? → adapt edit → PARTIAL REUSE
→ Latency: 5s (adapted) vs 60s (full agent loop)
```

#### Scenario 3: Multi-Tenant SWE Platform

```
Tenant A: "Add input validation to API endpoint /users"
Full trajectory: [find endpoint] → [add validation] → [add tests] → [test] → ✓

Tenant B: "Add input validation to API endpoint /orders"  
→ Semantic similarity detected!
→ Verify: same validation pattern applicable? → adapt field names → REUSE
→ Latency: 10s vs 60s
```

### 这是一个完全独立的研究方向

Training TLSR 和 Inference TLSR 共享核心算法 (turn-level verification)
但 inference version 有独特挑战:
- 语义匹配 (不是精确 prompt match)
- Context adaptation (不同 codebase)
- Safety (不能在 production 做错误的 action)

这可以是 TLSR 论文的 Future Work section，或者一篇独立的 follow-up paper。

### 市场价值

如果 inference TLSR 能减少 50% 的 agent 调用延迟:
- Cursor/GitHub Copilot Workspace: 用户体验从 30s 变 15s
- Devin/OpenHands: 任务完成时间减半
- CI/CD auto-fix: 更快的反馈循环

这不仅是研究贡献，还有直接的产品价值。

## 连接: Training TLSR → Inference TLSR

训练时积累的 trajectory cache 可以直接用于 inference:
1. Training: 验证 + 缓存数千条 trajectory
2. Deployment: 新请求匹配 cached trajectory → 快速响应
3. 反馈: 如果 cached action 在 production 失败 → 从 cache 中移除

这是 "training data as serving cache" 的理念——training byproduct 变成 inference asset。
