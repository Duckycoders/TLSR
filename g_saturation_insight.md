# 深度思考: "Increasing G Doesn't Help" 的 TLSR 解释

## RL Excursions (2606.04272) 的发现

"Increasing G does not change the final outcome."

G = GRPO 中每个 prompt 生成的 response 数量。直觉上 G 越大，advantage estimation 越准。
但实际上超过一定值后收益消失。

## 为什么 G 的收益会饱和？

### 标准解释:
- G responses 中的 diversity 饱和
- 当 policy entropy 低时，所有 G 个 response 可能非常相似
- 相似的 responses → 相似的 rewards → low advantage variance → no learning signal

### TLSR 视角的解释:
如果 policy 已经 converged → 连续 epoch 的 responses 高度相似
→ 增加 G 只是生成更多重复的 trajectory
→ 不如复用旧的（它们反而更 diverse，因为来自 higher-entropy policy）

### 推论:
**TLSR 的 "旧数据 reuse" 可能比 "fresh 大 G sampling" 更有价值！**

因为:
- Fresh G responses (current policy, low entropy): 低 diversity
- TLSR-verified old responses (old policy, higher entropy): 高 diversity
- 高 diversity 的 advantage estimation variance 更大 → 更强的学习信号

## 数学直觉

GRPO advantage: A_i = (r_i - mean(r_1..G)) / std(r_1..G)

- Low diversity group: r_i ≈ r_j for all i,j → std ≈ 0 → A_i ≈ 0 → no learning
- High diversity group: r_i varies → std > 0 → A_i has signal → learning happens

TLSR mixes old (diverse) + new (less diverse) responses:
- Some responses from epoch N (verified, higher entropy): 更可能有不同 rewards
- Some responses from epoch N+1 (fresh, lower entropy): 更可能相似
- Mixed group: higher effective diversity than pure fresh

## 激进想法: "Deliberately Accept Diverse Old Responses"

如果 TLSR 的目标不仅是 "正确性" (on-policy) 而且是 "多样性":
- 在 acceptance criterion 中加入 diversity bonus
- 如果旧 response 与其他 accepted responses 不同 → 更倾向 accept
- 即使 IS ratio 略超阈值 → 如果它增加 group diversity → still accept

```python
def accept_with_diversity(old_lp, new_lp, existing_responses, lenience):
    """Accept criterion with diversity bonus."""
    # Standard IS ratio check
    ratio = compute_geometric_mean_ratio(old_lp, new_lp) * lenience
    
    if ratio < 0.3 or ratio > 3.0:
        return False  # Too far off-policy, never accept
    
    if 0.5 <= ratio <= 2.5:
        return True  # Standard accept
    
    # Borderline case (0.3-0.5 or 2.5-3.0): accept if adds diversity
    diversity_gain = compute_diversity_gain(old_response, existing_responses)
    return diversity_gain > threshold
```

这把 TLSR 从 "passive reuse" 变成 "active diversity management"。

## 是否值得做？

Pro:
- 直接 address "increasing G doesn't help" 的 root cause
- 把 TLSR 的 diversity preservation 从 "implicit" 变成 "explicit"
- 更强的论文 story

Con:
- 增加实现复杂度
- diversity_gain 的计算需要定义（embedding 距离？reward 差异？）
- 可能引入 bias (accept off-policy data for diversity)
- 需要与 DyJR 的 JS penalty 方法对比

结论: 作为 extension / future work 写入论文，但主要 contribution 仍然是标准 TLSR。

## 更精炼的 insight

标准 RL 的 compute 分配:
- G=1: 不够 diverse → no learning
- G=4: 一些 diversity → learning
- G=8: diversity 饱和 → marginal
- G=16: 浪费 compute → same as G=8

TLSR 的 compute 分配:
- G=4 fresh + 4 verified-old: 比 G=8 fresh 更 diverse（因为 old 有 higher entropy）
- Cost: G=4 + 4 × verify_cost ≈ G=4.02 (verify 几乎免费)
- Diversity: > G=8 (因为包含 old-policy samples)
- Learning signal: > G=8 (因为更 diverse → 更高 advantage variance)

**TLSR 让你用 G=4 的 compute 获得 > G=8 的 learning signal！**

这是比 "2.5x 加速" 更深刻的贡献:
- 不只是 "做同样的事更快"
- 而是 "用更少的 compute 做更好的事"
