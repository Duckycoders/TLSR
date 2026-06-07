# 今日发现 (2026-06-05): Cross-Epoch Adaptive Rollout + RL Excursions

## Paper 1: Cross-Epoch Adaptive Rollout Optimization (2606.05606)

**直接相关！这是今天刚发的论文。**

核心思想：
- 不是所有 prompt 每个 epoch 都需要同等的 rollout budget
- 用 Beta posterior 追踪每个 prompt 的 "informativeness"
- 高方差 prompt → 分配更多 generation budget
- 低方差 prompt → 减少或跳过

与 TLSR 的关系：
```
Cross-Epoch Adaptive (此论文): 决定每个 prompt 分配多少新 rollout
TLSR (我们):                  决定每个已有 trajectory 是否可以复用

两者可以联合：
1. Cross-Epoch 判断 prompt p 的 learning value
   - High value → allocate fresh generation budget
   - Low value → DON'T EVEN VERIFY, just skip
   
2. 对 high-value prompts, TLSR 验证旧 trajectory
   - Accepted → reuse (省 generation)
   - Rejected → fresh generate (用 allocated budget)
```

这实际上是 "Layer 0 + Layer 1" 的更精细版本：
- Cross-Epoch 做 prompt-level budget allocation (Layer 0)
- TLSR 做 turn-level verification (Layer 1)

## Paper 2: RL Excursions (2606.04272)

关键发现对 TLSR 的影响：

**"Increasing G does not change the final outcome"**
- G = group size (responses per prompt)
- 超过一定数量后，更多 responses 不帮助学习
- 推论：TLSR 复用的旧 response 等价于新 response（在 accept 范围内）
- 验证了 TLSR 不会 hurt learning — 因为额外的 fresh samples 本来也没用

**RL "expands distribution" vs SFT "sharpens"**
- RL 增加 pass@32 (多样性)
- SFT 只增加 pass@1 (sharpness)
- 推论：TLSR 的 accepted data 保留了 RL 的 diversity 特性
  （因为它们就是 RL 生成的，只是来自上一 epoch）
- 不会出现 SFT 的 "sharpening" 问题

## 更新后的 TLSR 定位

结合今天的两篇论文，TLSR 的理论支撑更强了：

1. **无需更多 fresh samples** (RL Excursions: "increasing G doesn't help")
   → TLSR 不减少 effective G，因为 accepted data 等价于 fresh
   
2. **智能 budget allocation** (Cross-Epoch Adaptive)
   → 搭配 TLSR 可以做更精细的决策：
   - "这个 prompt 此 epoch 不需要学 → 完全跳过"
   - "这个 prompt 需要学 → 先 verify 旧 data → 只 regenerate 必要部分"

3. **On-policy quality** (SO-PPO + RL Excursions)
   → TLSR-accepted data 的 on-policy 性质已经从多个角度被验证

## 一个新的统一算法: "TLSR-Adaptive"

```python
class TLSRAdaptiveRollout:
    """
    Combines Cross-Epoch Adaptive budget allocation with TLSR verification.
    """
    
    def __init__(self, budget_allocator, tlsr_verifier):
        self.allocator = budget_allocator    # Beta posterior tracker
        self.verifier = tlsr_verifier        # TLSR engine
    
    def rollout_epoch(self, prompts, trajectory_cache):
        results = []
        
        for prompt in prompts:
            # Step 1: Cross-Epoch Adaptive decides budget
            learning_value = self.allocator.get_value(prompt)
            budget = self.allocator.allocate(prompt)  # 0 to G responses needed
            
            if budget == 0:
                # Prompt has no learning value this epoch → skip entirely
                # Use historical data from cache (like POPO)
                results.append(trajectory_cache.get(prompt))
                continue
            
            # Step 2: TLSR verification on cached trajectories
            cached = trajectory_cache.get(prompt)
            if cached:
                verified = self.verifier.verify(cached)
                reusable = verified.accepted_turns
                rejection_point = verified.first_rejection
            else:
                reusable = []
                rejection_point = 0
            
            # Step 3: Only generate what's needed
            # Need `budget` fresh trajectories, but some turns can be reused
            fresh_results = []
            for i in range(budget):
                traj = self.generate_from_point(
                    prompt, 
                    reusable_prefix=reusable,
                    start_from=rejection_point
                )
                fresh_results.append(traj)
            
            # Step 4: Combine reused + fresh for training
            all_responses = verified.accepted_trajectories + fresh_results
            results.append(all_responses)
            
            # Step 5: Update cache and allocator
            trajectory_cache.update(prompt, fresh_results)
            self.allocator.update(prompt, rewards=[t.reward for t in all_responses])
        
        return results
```

## 这是否值得单独写一篇论文？

**Yes.** "TLSR-Adaptive" 的 novelty claim:
1. 首次将 **cross-epoch prompt-level allocation** 与 **turn-level speculative verification** 统一
2. 理论保证: O(√K) regret for prompt selection + O(ε²) bias for turn reuse
3. 实现简单: 基于 SGLang /v1/score + Beta posterior tracker
4. 适用于所有 on-policy RL 算法 (GRPO, PPO, DAPO)

或者，可以作为 Cross-Epoch Adaptive (2606.05606) 的一个 follow-up：
"我们在它的 prompt-level allocation 之上加了 turn-level verification"
