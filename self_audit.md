# 研究自我审视: 有什么我可能遗漏的？

## 已覆盖的完整列表

### Theory
- [x] CLT concentration for turn-level acceptance
- [x] Bias bound O(ε²) → O(ε⁴) with IS correction
- [x] Exact unbiasedness via GRPO/PPO IS correction
- [x] Convergence rate preservation
- [x] Diversity preservation (entropy bound)
- [x] Advantage collapse mitigation
- [x] Connection to rejection sampling / speculative decoding
- [x] U-statistic framework (GRPO gradient)
- [x] Turn-level correlation effects

### System Design
- [x] Minimal implementation (130 lines)
- [x] VeRL integration
- [x] All major frameworks (VeRL/OpenRLHF/slime/AReaL/PrimeRL)
- [x] SGLang /v1/score existing infrastructure
- [x] KV cache memory optimization (no persistent KV needed)
- [x] Pipeline overlap (OPPO-style)
- [x] Distributed training (FSDP/DeepSpeed)
- [x] Batch verification throughput
- [x] Trajectory cache design (LRU, memory analysis)
- [x] Adaptive lenience scheduling

### Applications
- [x] Coding agents (SWE-Bench) — primary
- [x] Web agents (WebArena) — secondary
- [x] GUI agents — partial applicability
- [x] Search/QA agents
- [x] Scientific agents
- [x] Multi-agent RL
- [x] VLM agents (screenshot-based)

### Interactions
- [x] × LoRA/QLoRA (synergy)
- [x] × MoE (routing drift challenge)
- [x] × Temperature (all regimes work)
- [x] × GRPO/PPO/DAPO (algorithm co-design)
- [x] × SPEC-RL (complementary for fresh gen)
- [x] × POPO/prompt filtering (orthogonal)
- [x] × ROLL Flash/async (orthogonal)
- [x] × DyJR/diversity methods (complementary)
- [x] × Experience Replay (TLSR is "verified replay")
- [x] × EPPWS (idle time sync)
- [x] × Cross-Epoch Adaptive (prompt allocation)
- [x] × Deterministic inference (SGLang)
- [x] × Reward model changes
- [x] × Tool call format differences
- [x] × Context window limits
- [x] × Speculative pre-warming

### Robustness
- [x] Edge cases (all-reject, cache miss, long traj, OOM)
- [x] Failure modes (5 types + mitigations)
- [x] Graceful degradation (worst case 5ms)
- [x] Numerical precision (deterministic inference)
- [x] Cold start strategies

### Economics & Strategy
- [x] $67K savings for 70B model
- [x] Scaling analysis (7B → 405B)
- [x] Publication strategy (ArXiv → Workshop → Conference)
- [x] Timeline (2-week ArXiv, Aug 29 NeurIPS workshop)
- [x] Experiment design (Colab free → $50 cloud → $500 full)

## 可能遗漏的方向

### 1. Safety / Alignment 角度
- TLSR 复用旧数据 → 如果旧数据包含有害内容?
- 在 RLHF (alignment) 中使用 TLSR → reward model 评估有害性
- 答案: Verifiable reward (pass/fail) 不涉及安全; RLHF 场景需要 re-score

### 2. Curriculum Learning 的更深入分析
- 如果 training curriculum 动态改变 prompt 分布
- 新 prompt 没有 cache → 只有旧 prompt 获得 TLSR 加速
- 可能导致 "旧 prompt 过度训练, 新 prompt 不够训练"
- 解决: 确保新 prompt 获得足够 compute allocation

### 3. Checkpointing & Fault Tolerance
- 如果训练 crash → cache 也丢失?
- 需要 cache persistence (save to disk periodically)
- 或: 从 checkpoint 重建 cache (用保存的 trajectories)

### 4. Hyperparameter Sensitivity
- lenience factor 的最优值是什么?
- 需要 grid search: ℓ ∈ {1.0, 1.1, 1.2, 1.3, 1.5, 2.0}
- 或 adaptive: 根据当前 epoch 的 measured KL 自动调整

### 5. 与 Data Augmentation 的交互
- Prompt augmentation (添加 few-shot examples, 改写 instructions)
- 如果 prompt 被 augment 了 → cached trajectory 的 context 不匹配
- 解决: Cache key 应该用 original prompt (不含 augmentation)
- 或: 每种 augmentation 独立 cache

### 6. Gradient Accumulation + TLSR
- 如果用 gradient accumulation (多个 micro-batch):
  - Micro-batch 1: 全部 TLSR-accepted (fast)
  - Micro-batch 2: 全部 fresh generation (slow)
  - 总时间被最慢的 micro-batch 决定!
- 解决: 均匀分配 accepted/rejected 到各 micro-batch

### 7. 与 Process Reward Model (PRM) 的交互
- PRM 对每个 step 给 reward (不是只有最终)
- TLSR accepted turns 的 step reward 可以复用 (if PRM 没变)
- 或需要 re-compute (if PRM 在训练中 update)

## 结论: 遗漏的方向

Most of these are minor details that belong in an Appendix or "Limitations" section.
None of them fundamentally challenge TLSR's viability.

The main "risk" is #6 (gradient accumulation load balancing) — easy to fix with even distribution of accepted/rejected across micro-batches.

## 这篇研究 NOW 还缺什么?

1. **一个真实数据点**: 需要跑 Colab 实验获取 empirical acceptance rate
   - 这是 "theory → empirical validation" 的 bridge
   - 没有这个, 论文只能说 "we predict X" 而不能说 "we measured X"

2. **End-to-end wall-clock 对比**: 需要有 GPU 跑 VeRL + TLSR
   - 这是 reviewer 最关心的
   - 没有这个, 论文的 "2.5x speedup" 只是 projected

3. **Diversity 效果的实证**: 需要跑 training curve 展示 entropy 差异
   - 这验证 "anti-collapse" claim
   - 是与 "just a systems paper" 的关键区别

以上三个都需要 GPU access (至少 Colab T4)。
Priority: (1) > (2) > (3)
如果只能做一个: 做 (1) — 验证 acceptance rate 即可发 ArXiv preprint。
