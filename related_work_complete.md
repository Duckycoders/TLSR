# Additional Related Work: Buffer Matters & Reset Replay

## Buffer Matters (2602.20722) — 直接支撑

Key quote: "curated older data can outperform strictly fresh but homogeneous batches"

与 TLSR 的关系:
- Buffer Matters: 显式存储旧数据 + 按难度筛选 + 混入训练
- TLSR: 验证旧数据的 on-policy 性 + 混入训练
- 两者的共同点: "策略性地混合新旧数据优于纯 fresh data"
- TLSR 的额外保证: 验证确保了旧数据是 near-on-policy 的

论文可以 cite 说:
"Buffer Matters (Wan et al., 2026) empirically demonstrates that curated 
historical data outperforms fresh homogeneous samples. TLSR formalizes this 
insight by providing exact verification of historical data's on-policy-ness, 
combining the efficiency of replay with the quality guarantees of on-policy training."

## 完整的 Related Work Section (for paper)

### Data Reuse in LLM RL
- Experience Replay (Arnal et al., 2026): Persistent buffer, 40% compute savings
- Buffer Matters (Wan et al., 2026): Curated replay outperforms fresh data  
- POPO (Mao et al., 2026): Replace zero-variance groups with historical data
- Freshness-Aware Replay (Ma et al., 2026): Temporal decay for staleness
- Tool-R1 (Zhang et al., 2026): Dynamic sample queue + difficulty filtering
- **TLSR (ours)**: Verified turn-level reuse with IS-corrected unbiased gradients

### Rollout Acceleration Systems
- SPEC-RL (Liu et al., 2025): Token-level speculative, 2.88x
- ROLL Flash (阿里, 2025): Async + tail batching, 2.72x  
- Seer (Qin et al., 2025): Online context learning, 2.04x
- SortedRL (Zhang et al., 2026): Length-aware scheduling, 39.48%
- DARTS (Wang et al., 2026): Distribution-aware shaping, 1.77x
- Libra (Chen et al., 2026): Causality-driven scheduler, 3.0x
- Heddle (Zhang et al., 2026): Distributed orchestration, 2.5x
- ROSE (Gao et al., 2026): Serving GPU cooperation, 1.3-3.3x
- OPPO (2025): Pipeline overlap for PPO, 1.8-2.8x

### Weight Synchronization
- SparseRL-Sync (Hu et al., 2026): <1% weight change → 100x less comm
- TensorHub (Ye et al., 2026): Reference-oriented storage, 6.7x stall reduction
- Pr2 (Dong et al., 2026): Predictive routing replay for MoE

### Diversity Preservation
- DyJR (Li et al., 2026): JS divergence penalty for diversity
- CARL (He et al., 2025): Criticality-aware, preserves entropy
- Advantage Collapse (He et al., 2026): Diagnosis + synthetic reward injection
- CAT (2026): Compute-aligned training for test-time scaling

### Turn-Level Credit Assignment
- SO-PPO/ST-PPO (Li et al., 2025): Turn-level geometric mean IS ratio
- StepPO (Wang et al., 2026): Step-level MDP formulation
- PRAISE (Zhang et al., 2026): Prefix-based reward decomposition

### Agentic RL Frameworks
- AgentRL (THUDM): 3-pool async + NCCL streaming
- Uni Agent (verl-project): Unified agent build/run/train
- Relax (华为): Streaming micro-batch + fault isolation
- VeRL (字节): HybridFlow + sleep/wake

---

Total: ~35 references in related work. This positions TLSR at the intersection
of "data reuse methods" and "rollout acceleration systems", uniquely combining
verification-based quality with system-level efficiency.
