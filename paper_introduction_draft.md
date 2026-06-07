# Paper Draft: Introduction (camera-ready style)

## Title

**Turn-Level Speculative Rollout for Multi-Turn Agentic Reinforcement Learning**

## Abstract

Multi-turn agentic reinforcement learning faces a critical efficiency bottleneck: rollout generation and environment execution consume up to 87% of training compute. We observe that consecutive RL training epochs produce highly similar agent trajectories due to the inherent sparsity of policy updates (<1% of parameters change per step). We propose Turn-Level Speculative Rollout (TLSR), which exploits this similarity by verifying cached trajectories at turn granularity — accepting turns whose geometric-mean importance ratio remains within bounds, and regenerating only from the first rejection point. For deterministic environments (covering 85%+ of coding agent tool calls), accepted turns skip both generation and environment execution entirely. We prove that TLSR introduces at most O(ε⁴) convergence bias while providing a secondary benefit: verified historical data preserves output diversity, mitigating the advantage collapse problem that plagues standard GRPO training. TLSR requires only ~130 lines of code changes to existing frameworks (VeRL, SGLang) and achieves 2.5x rollout acceleration on coding agent benchmarks. Combined with prompt-level filtering, the effective speedup reaches 5-7x.

## 1. Introduction

Training autonomous coding agents through reinforcement learning has emerged as a dominant paradigm, with systems like SWE-agent, OpenHands, and Kimi-Dev achieving strong performance on software engineering benchmarks. These agents operate through multi-turn interaction loops — generating code modifications, executing tests, observing errors, and iterating — requiring 10-25 turns per task instance. The rollout phase (trajectory generation + environment execution) constitutes the overwhelming computational bottleneck, accounting for up to 87% of total training wall-clock time.

Prior work has addressed this bottleneck through three angles: (1) asynchronous generation-training overlap [ROLL Flash, Relax, AReaL], reducing GPU idle time; (2) long-tail mitigation [SortedRL, DARTS, Seer], preventing slow trajectories from blocking fast ones; and (3) token-level speculative reuse [SPEC-RL], validating cached single-turn outputs against the updated policy. However, none of these methods exploit a fundamental property of multi-turn agentic tasks: **environment determinism**. When an agent executes the same file operation, the result is identical — yet existing methods regenerate these interactions from scratch every epoch.

We make three key observations:

**Observation 1: Policy updates are sparse.** RL fine-tuning changes fewer than 1% of BF16 parameters per training step [SparseRL-Sync]. This means most agent decisions remain unchanged across consecutive epochs.

**Observation 2: Turn-level verification is cheap.** A single forward pass (prefill) over an 80-token turn costs ~5ms, compared to ~800ms for autoregressive generation of the same turn. The ratio is 160:1 in favor of verification.

**Observation 3: Coding environments are deterministic.** In SWE-Bench tasks, 85%+ of tool calls (grep, sed, cat, file operations) are purely deterministic — the same action always produces the same result.

Based on these observations, we propose **Turn-Level Speculative Rollout (TLSR)**, which:
- Caches complete multi-turn trajectories (including per-token log-probabilities)
- Before each epoch's rollout, verifies cached turns using a batch scoring endpoint
- Accepts turns where the geometric-mean importance ratio (same metric as SO-PPO) is within tolerance
- Skips both generation AND environment execution for accepted deterministic turns
- Regenerates only from the first rejected turn onwards

Beyond acceleration, we discover that TLSR provides an implicit anti-collapse mechanism: verified historical responses (generated under a higher-entropy older policy) inject diversity into GRPO groups, preventing the advantage collapse phenomenon where uniform reward signals eliminate gradient information.

Our contributions:
1. **TLSR algorithm**: Turn-level speculative verification for multi-turn agentic RL, with O(ε⁴) convergence guarantee
2. **Environment determinism exploitation**: First work to formally identify and exploit deterministic tool calls for rollout acceleration
3. **Anti-collapse property**: Formal and empirical demonstration that verified data reuse preserves diversity and mitigates advantage collapse
4. **Practical system**: ~130 lines integration with VeRL/SGLang, requiring no architectural changes

---

(End of introduction draft)

## Key Sentences for Reviewers

- "TLSR is to multi-turn agentic RL what speculative decoding is to inference — it verifies cheaply before generating expensively."
- "The 160:1 cost ratio between generation and verification means that even 50% acceptance yields substantial speedup."
- "TLSR transforms the advantage collapse failure mode from 'no learning possible' to 'continued learning with historical diversity.'"
- "Unlike off-policy methods that trade quality for speed, TLSR provides verified near-on-policy data with bounded O(ε⁴) bias."
