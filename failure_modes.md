# TLSR Failure Modes & Mitigations

## Failure Mode 1: Numerical Inconsistency (TP Mismatch)

### Problem
SGLang deterministic inference 论文 (2511.17826) 发现：
- 不同 TP 配置下，同一输入的 log_prob 存在数值差异
- 原因：浮点加法不满足结合律，batch size 变化改变 reduction order
- 即使 zero-temperature generation 也不一致（因为 dynamic batching + caching）

### 对 TLSR 的影响
如果 epoch N 的 log_prob 用 TP=4 计算，epoch N+1 的 verification 用 TP=8：
- 两者的 log_prob 可能有 ~1e-3 到 1e-2 的差异
- 这会导致 acceptance criterion 的误判
- 可能 false reject（损失 reuse 机会）或 false accept（引入不该接受的数据）

### Mitigation
1. **使用 SGLang deterministic mode**: 确保跨 TP 一致性
   - 代价: 34% latency overhead
   - 但 verification 只有 5ms → 6.7ms，几乎无影响
   - 结论: **总是开启 deterministic mode for verification**

2. **Tolerance margin**: 在 acceptance criterion 中加入 numerical tolerance
   ```python
   # Instead of exact comparison:
   # mean_log_ratio = new_lp - old_lp
   # Add tolerance:
   effective_ratio = exp(mean_log_ratio) * lenience
   # Accept if in range (already generous enough to absorb numerical noise)
   ```
   
3. **Same-config verification**: 确保 generation 和 verification 用相同的 TP/PP 配置
   - 最简单的解决方案
   - 实践中通常如此（同一个 SGLang 实例做 generation 和 scoring）

## Failure Mode 2: Non-Deterministic Environment

### Problem
即使 action 相同，某些环境可能返回不同结果：
- Network requests: 响应内容/时间不同
- Time-dependent: `date`, `time.time()` 变化
- Random seeds: `random.choice()` 不同
- Resource state: 磁盘空间、进程列表变化
- External state: API rate limits, dependency versions

### 对 TLSR 的影响
如果 TLSR 接受一个 turn 并跳过 env execution：
- 但真实 env 此时会返回不同内容
- 后续 turns 的 context 就是错误的
- 训练数据质量受损

### Mitigation
1. **工具分类** (已在 empirical_parameters.md 中讨论):
   ```
   确定性: rg, cat, ls, find, sed, git diff → 可以跳过 env
   不确定: pytest*, curl, time → 必须重新执行 env
   ```
   *pytest 如果代码没变是确定性的；如果代码变了（rejected turn 之后）不确定

2. **Conservative mode**: 只跳过 generation，仍然执行 env
   - 失去 env time savings
   - 但仍然省 generation time (800ms vs 5ms per turn)
   - 适用于不确定环境

3. **Hybrid**: 
   - Turn-by-turn decision: 确定性工具 → skip env; 不确定 → execute env
   - 即使不确定工具，如果 TLSR accepted → action 相同 → env response 通常也相同
   - 只有在极端情况下（时间相关、网络相关）才真正出问题

## Failure Mode 3: Context Drift Accumulation

### Problem
TLSR 验证 turn i 时，用的是 "old context"（包含所有之前 accepted turns 的旧数据）。
但新 policy 在相同 prompt 下可能生成略有不同的 token 分布。
即使每个 turn 都在 acceptance 范围内，累积的微小差异可能导致后期 turns 的 context
与新 policy 真正会生成的 context 显著不同。

### 量化
Per-turn drift: ~ε (acceptance threshold) ≈ 0.03
After k accepted turns: drift ≈ k × ε = k × 0.03
After 15 turns: drift ≈ 0.45 → significant!

### Mitigation
1. **Periodic re-verification** (Variant B):
   - 每 5 个 accepted turns，重新执行 env 以 "ground" context
   - 确保 context 不会 drift 太远
   - 代价: 每 5 turns 一次额外 env call (2000ms / 5 = 400ms amortized overhead)

2. **Exponential confidence decay**:
   - 随着连续 accept 次数增加，收紧 lenience factor
   - turn 0: lenience = 1.5
   - turn 5: lenience = 1.2
   - turn 10: lenience = 1.0
   - 越往后越 conservative → 自动在 drift 严重前 reject

3. **Context checksum** (lightweight):
   - 记录 key context features (文件内容 hash, 目录结构等)
   - 如果 env 执行后 context features 与预期不同 → 立即 reject
   - 零模型开销，只需要 env-level 检查

## Failure Mode 4: Policy Switch at Non-First-Token Position

### Problem
SPEC-RL 假设 policy switch 发生在 turn 开头（第一个 token 就不同）。
但实际上，policy 可能在 turn 中间 switch：
- 前 20 个 token 相同（"I will now edit the file..."）
- 但 token 21 开始不同（不同的编辑内容）

### 对 TLSR 的影响
如果 quick-check 只看前 5 个 token → 可能 miss 中间的 switch → false accept

### Mitigation
1. **Full-turn verification** (而非 quick-check):
   - 验证整个 turn 的所有 token
   - 代价: 50ms per turn (而非 5ms)
   - 仍然远小于 generation (800ms)
   - 推荐: 在高 KL / 训练初期使用 full verification

2. **Quick-check + confidence**:
   - Quick-check 通过后，计算 "confidence score"
   - 如果 mean abs(log_ratio) for first 5 tokens 很小 (<0.01) → high confidence → accept
   - 如果 mean abs(log_ratio) 在 0.01-0.05 → medium → do full check
   - 如果 >0.05 → reject immediately

3. **Adaptive check length**:
   - 根据 historical accept/reject 模式动态调整 check length
   - 如果最近 10 次 quick-check 都 accept → 减少 check 长度到 3 tokens
   - 如果最近出现 false accepts → 增加到 10 或 full

## Failure Mode 5: Group-Level Bias

### Problem (specific to GRPO)
GRPO 需要 group 内的 relative advantage 计算。
如果 TLSR 接受了 group 中的 6/8 trajectories：
- 这 6 个可能都是 "easy" 的（policy 没变 = 不学习）
- 2 个 re-generated 的可能是 "hard" 的（policy 变了 = 有学习信号）
- Group advantage 的方差被人为压低
- 学习信号减弱

### Mitigation
1. **Group-aware verification**:
   - 如果 group 中 ALL 被 accept → 检查 reward variance
   - If reward variance = 0 → 这个 group 本来就没信号 → 跳过整个 group (POPO)
   - If reward variance > 0 → 有信号 → 使用 (与不用 TLSR 完全等价)

2. **Ensure diversity**:
   - 在 group 中至少强制 re-generate 1-2 个 (即使它们通过验证)
   - 确保每个 group 有一些新的 exploration
   - 代价: 略微降低 TLSR 的 reuse rate (从 75% → 62%)
   - 收益: 保证 learning signal quality

3. **Progressive TLSR**:
   - Group 中第一个 response 总是 fresh (baseline)
   - 其余 responses 用 TLSR verify + reuse
   - 这样 advantage 至少有一个 fresh 参照点

## Summary: Failure Mode Severity vs Mitigation Cost

| Failure Mode | Severity | Mitigation Cost | Residual Risk |
|-------------|----------|-----------------|---------------|
| Numerical inconsistency | Low | 0 (use deterministic mode) | Near zero |
| Non-deterministic env | Medium | Low (classify tools) | Low |
| Context drift | Medium | Low (periodic re-verify) | Low |
| Mid-turn switch | Low-Med | Low (full verify: +45ms) | Very low |
| Group-level bias | Low | Low (force 1 fresh) | Very low |

**Overall assessment**: All failure modes have cheap mitigations.
TLSR's robustness can be achieved with <10% additional overhead.
