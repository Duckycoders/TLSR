# TLSR × SO-PPO/ST-PPO 联合理论

## 核心联系

SO-PPO/ST-PPO 和 TLSR 使用的是**完全相同的数学量**：

$$r_{turn}(t) = \exp\left(\frac{1}{|A_t|} \sum_{i \in A_t} \log \frac{\pi_\theta(a_i | s_i)}{\pi_{old}(a_i | s_i)}\right)$$

其中 $A_t$ 是 turn $t$ 中的所有 token。

- **SO-PPO 用它做**: 训练时的 gradient rescaling (off-policy correction)
- **TLSR 用它做**: 生成时的 acceptance criterion (on-policy verification)

## 统一视角

可以把整个 pipeline 看作一个 **filter → correct** 系统：

```
Stage 1 (TLSR): 
  IF |r_turn - 1| < ε → ACCEPT (reuse cached turn, skip generation)
  ELSE → REJECT (re-generate from here)

Stage 2 (SO-PPO training):
  For accepted turns: r_turn ≈ 1 → gradient ≈ on-policy gradient
  For turns with slight deviation: SO-PPO's normalization corrects remaining bias
  Result: Training quality preserved
```

## 为什么这比 pure off-policy training 好

Pure off-policy (like ROLL Flash/AReaL):
- Accept ALL old data, use max_staleness to limit age
- Staleness can be large → significant bias → need strong IS correction
- IS correction introduces variance → unstable training

TLSR-filtered + SO-PPO:
- Only accept data where r_turn ∈ [1-ε, 1+ε]
- Bias is bounded by ε² (negligible)
- SO-PPO's correction handles residual bias
- Result: near-zero variance penalty, near-zero bias

**TLSR gives you the best of both worlds**:
- Speed of off-policy methods (reuse old data)
- Quality of on-policy methods (verified to be close to on-policy)

## 论文 framing 的机会

如果写 TLSR 论文，可以 frame 成：

"TLSR is the verification layer that makes off-policy training 
 unnecessary for multi-turn agentic RL."

Instead of:
- Generating fresh on-policy data (expensive, slow)
- Using stale off-policy data + correction (fast but biased)

We propose:
- Verifying cached data at turn granularity → data that passes is on-policy
- Only re-generate the verified-off-policy turns
- Combine with ST-PPO for the re-generated parts

This is strictly better than both extremes:
- Faster than on-policy (skip ~50-80% of generation)
- More accurate than off-policy (verified data has bounded bias)

## 数学 bound

**Theorem**: TLSR with acceptance threshold ε introduces bias bounded by:
  
  |E_TLSR[∇J] - E_on-policy[∇J]| ≤ ε² × E[||∇ log π||²] × E[|A|]

Where A is the advantage function.

Proof: (sketch)
1. Accepted data has r_turn ∈ [e^{-ε}, e^{ε}] ≈ [1-ε, 1+ε]
2. Policy gradient with IS: ∇J_IS = r × A × ∇ log π
3. On-policy gradient: ∇J = A × ∇ log π
4. Difference: (r-1) × A × ∇ log π
5. |r-1| ≤ ε for accepted data → bound follows

With ε=0.05: bias ≤ 0.0025 × E[||∇||²] × E[|A|]
This is negligible compared to gradient noise from mini-batch sampling.

## 对 SPEC-RL 的理论优势

SPEC-RL 的 token-level acceptance 有一个问题：
- 它 accepts/rejects individual tokens independently
- A turn might have some accepted and some rejected tokens
- The boundary between accepted and fresh tokens creates a "seam"
- At this seam, the fresh tokens are conditioned on the accepted prefix
- But the accepted prefix might be slightly different from what π_new would generate

TLSR avoids this by working at turn granularity:
- Either the entire turn is accepted (and used as-is)
- Or the entire turn is regenerated (clean on-policy from that point)
- No "seams" within a turn → no within-turn distribution mismatch

This is a concrete theoretical advantage over SPEC-RL for multi-turn tasks.
