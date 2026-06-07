# TLSR 与 Policy Collapse 的潜在负反馈循环

## 发现的风险

从 CAT (Compute Aligned Training, 2604.24957) 的观察:
"Standard RL exhibits poor test-time scaling because it collapses output diversity."

联系 TLSR:
1. RL training → entropy 下降 → policy collapse
2. Policy collapse → trajectories 变得更一致
3. TLSR acceptance rate 提高（好处：更快）
4. 更多 reuse → training 看到的 diversity 更少
5. Diversity 更少 → 进一步 collapse
6. 回到 2 → **正反馈循环!**

## 严重程度评估

### 定量分析

假设:
- TLSR 复用了 60% 的 turns
- 这些 turns 来自上一 epoch（entropy 较高）
- 新生成的 40% turns 来自当前 epoch（entropy 较低）

Training data 的 effective entropy:
- Without TLSR: entropy = H(π_current) [低，但这是 standard RL 的问题]
- With TLSR: entropy = 0.6 × H(π_old) + 0.4 × H(π_current)
  - π_old 的 entropy 比 π_current 高（因为它是上一个 epoch 的）
  - 所以 TLSR 的 training data 实际上 entropy 更高!

### 结论: TLSR 实际上 HELPS diversity!

等等——这个分析翻转了我们的担忧：
- TLSR 复用的是 **旧 policy** 的 data
- 旧 policy 有 **更高的 entropy** (因为 entropy 随训练下降)
- 所以 TLSR data 实际上比 fresh data 更 diverse!
- TLSR 起到了 **implicit diversity preservation** 的作用!

这跟 Experience Replay 的 "stabilization" 效果一致：
- Experience Replay paper (2604.08706): "stabilizes training, preventing crashes"
- 原因同上: 旧数据有更多 diversity → 防止 collapse

## TLSR 的隐含 Anti-Collapse 效果

```
Standard RL: 
  Epoch 1: entropy = 2.5 → generate diverse data → train
  Epoch 2: entropy = 2.3 → generate less diverse data → train
  ...
  Epoch 10: entropy = 1.0 → collapsed → poor test-time scaling

TLSR-enhanced RL:
  Epoch 1: entropy = 2.5 → generate diverse data → cache
  Epoch 2: entropy = 2.3 → verify: 60% of epoch-1 data still valid
           → training sees 60% epoch-1 (entropy=2.5) + 40% epoch-2 (entropy=2.3)
           → effective training entropy = 0.6×2.5 + 0.4×2.3 = 2.42 > 2.3!
  Epoch 3: entropy = 2.1 → verify epoch-2 data (entropy=2.3-2.5)
           → effective = 0.6×2.4 + 0.4×2.1 = 2.28 > 2.1!
  ...
  → Entropy decline is SLOWED by TLSR!
```

## 新的 Selling Point for TLSR

不仅是 "加速" — TLSR 还 **隐式保护了输出多样性**：

> "TLSR acts as an implicit entropy regularizer by mixing verified 
>  historical data (which has higher entropy) with fresh on-policy 
>  data (which has lower entropy due to ongoing training)."

这可以成为论文中一个额外的 contribution:
- Contribution 1: Rollout acceleration (2.5x)
- Contribution 2: Environment call elimination (determinism)
- Contribution 3: Implicit diversity preservation (anti-collapse)

## 验证方法

要验证这个效果，只需要比较:
- Vanilla GRPO: 追踪 entropy 随 epoch 的下降曲线
- TLSR-GRPO: 追踪同样的曲线

预测: TLSR-GRPO 的 entropy 下降更慢 → test-time performance (pass@32) 更好。

## 与 CAT 的联合

CAT 的核心：重新加权 gradient 来保持 diversity。
TLSR 的隐含效果：混入旧数据来保持 diversity。
两者互补:
- CAT: 在 gradient 层面优化 diversity
- TLSR: 在 data 层面保持 diversity (as a byproduct of efficiency)

如果同时使用 CAT + TLSR:
- CAT 确保 training objective 鼓励 diversity
- TLSR 确保 training data 包含足够 diversity
- 双重保护 → 更好的 test-time scaling

## 这改变了论文的 narrative

从: "TLSR 加速 rollout，同时不损害质量"
到: "TLSR 加速 rollout，同时隐式保护多样性，改善 test-time scaling"

后者是更强的 claim，因为它暗示 TLSR 可能 **提升** 最终性能（不仅仅是中性的）。
SPEC-RL 已经报告了这个现象: "Accuracy remains stable or IMPROVES" — 可能就是因为 diversity preservation。
