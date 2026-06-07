# 新增发现 (2026年6月最新)

## 1. Libra (2026-06-04) - 因果驱动调度器

**核心思想**: 不预测 trajectory 长度，而是根据 tool execution 的中间结果动态路由任务。
- C-MLFQ (Causality-Driven Multi-Level Feedback Queue): 监控每个 tool call 的实际执行情况
- 如果某个 trajectory 执行了一个慢 tool → 动态迁移到更宽并行度的 GPU group
- 3.0x 吞吐提升，91.1% 路由准确率

**与我们想法的关系**:
- Libra 的 "根据 tool 结果路由" 验证了我的 EPPWS "根据 tool 类型预测延迟" 想法
- 但 Libra 是被动的（等结果出来再路由），我们可以做主动的（预测 + 提前安排）
- 两者可以结合：预测 → 提前安排 sync，实际结果 → 动态调整

## 2. Experience Replay for LLM RL (2026-04)

**核心发现**: 把 trajectory 存入 replay buffer 重复使用，可以省 40% compute。
- 关键 insight: "optimal strategy shifts further towards replay when inference is expensive"
- 这正好是 agentic RL 的情况！inference + env 调用非常贵
- 也证明了一定程度的 off-policy 是可以接受的

**与 TLSR 的关系**:
- Experience Replay 存储完整 trajectory 随机采样
- TLSR 更精细：逐 turn 验证是否仍然 on-policy
- TLSR 可以看作 "verified experience replay" — 只重用验证通过的部分

## 3. POPO (2026-06-02) - 只用 30% rollout budget

**核心思想**: 大部分 rollout 产生的是"无效样本"（所有 response 都对或都错 → zero variance）。
只训练有效的 group，无效的用历史数据替换。
- 只需 30% rollout budget, ~50% runtime
- FIFO queue 存储有效历史数据
- Temporal proximity 替代显式 KL filtering

**关键启示**: 
- 30% 的 rollout 产生有效梯度信号 → 70% 是浪费！
- 如果我们能预测哪些 prompt 会产生 zero-variance group → 直接跳过
- 结合 TLSR: 对有效 prompt 做 TLSR 加速生成，对无效 prompt 直接复用历史

## 4. Freshness-Aware Prioritized Experience Replay (2026-04)

**核心技术**: 指数衰减权重 × staleness 衰减
- 数据越旧 → 采样概率指数下降
- 后台线程持续更新 age-dependent 权重
- 比无衰减的 replay 稳定得多

**与 TLSR 的关系**:
- TLSR 的 verification 实际上就是精确版的 "freshness check"
- 而不是用启发式的时间衰减来近似 policy 距离
- TLSR 直接计算 π_new/π_old ratio → 精确的 on-policy 判定

## 5. EvoTrainer (2026-06-04) - 诊断共进化

有意思但不直接相关。核心是让 AI 自己调整训练 recipe（包括 reward 设计、过滤策略等）。

---

## 更新后的 Insight: TLSR 的理论定位

TLSR 可以被理解为：

```
Experience Replay (粗粒度重用) 
  → Freshness-Aware Replay (加时间衰减)
    → POPO (只重用有效样本)
      → TLSR (逐 turn 精确验证后重用)
```

TLSR 是这条线上的最精细粒度方案：
- 不是 "所有旧数据都能用"（Experience Replay）
- 不是 "按时间衰减决定能不能用"（Freshness-Aware）
- 不是 "按 reward variance 决定能不能用"（POPO）
- 而是 "逐 turn 计算精确的 importance ratio 决定能不能用"

**trade-off**: 精度更高，但 verification 有成本。
- 当 verification 很便宜时（prefill ≈ 1% generation cost）：TLSR 显然优于启发式方法
- 当 verification 昂贵时（大模型、长 turn）：可能退化到 POPO 的水平

---

## 最终创新定位（更新）

**论文 pitch**:

"Turn-Level Speculative Verification for Agentic RL: 
Bridging On-Policy Quality and Off-Policy Efficiency"

核心 contributions:
1. 提出 Turn-Level verification：在 SPEC-RL (token) 和 Experience Replay (trajectory) 之间找到最优粒度
2. 利用环境确定性：首次指出 accepted turns 可以省掉环境调用
3. CLT 理论分析：证明 turn-level geometric mean 具有良好的浓度性质
4. Policy Switch 影响建模：解释为什么实际 acceptance rate 低于理论
5. EPPWS synergy：在 verified turns 的环境等待期间做 weight sync

Related work positioning:
- vs SPEC-RL: turn-level > token-level for multi-turn; saves env calls
- vs Experience Replay: verified > unverified; no quality degradation  
- vs POPO: complementary (POPO filters prompts, TLSR verifies within prompts)
- vs ROLL Flash: orthogonal (ROLL async pipeline, TLSR reduces work per pipeline stage)
- vs Libra: complementary (Libra routes, TLSR reduces what needs routing)
