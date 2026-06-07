# TLSR × Thinking Models (Long CoT + Tool Use)

## 2026 Paradigm: Thinking + Acting

现代 agentic model (Qwen3, Claude, GPT-5) 的 generation pattern:
```
<think>
Let me analyze this error. The test fails because the function
returns None when input is empty. I should add a check at the
beginning of the function...
[200-500 internal reasoning tokens]
</think>
<tool_call>
{"name": "file_edit", "args": {"file": "src/main.py", "content": "..."}}
</tool_call>
```

一个 "turn" 现在包含:
- **Thinking tokens** (internal reasoning, 200-500 tokens) 
- **Action tokens** (tool call, 20-50 tokens)

Total tokens per turn: 220-550 (vs 之前假设的 80)

## 对 TLSR 的影响

### 影响 1: Verification 成本增加

之前假设 80 tokens/turn → prefill 5ms
Thinking model: 300 tokens/turn → prefill ~15-20ms

但 generation 也更慢:
- 300 tokens × 10ms/token = 3000ms (vs 之前 800ms)

Ratio: 20ms verify / 3000ms generate = 0.67% → 仍然极小!

### 影响 2: Thinking tokens 更容易变

Internal reasoning (thinking) 可能比 action 更容易变:
- Action 通常是结构化的 (tool call format) → 稳定
- Thinking 是自由文本 → 更多样、更容易在不同 epoch 产生不同推理路径

但关键观察:
- 即使 thinking 文本不同，如果最终 action 相同 → 结果相同
- TLSR 需要整个 turn (thinking + action) 都 pass verification
- 如果 thinking 变了但 action 没变 → 仍然 REJECT (因为 verification 看 all tokens)

### 影响 3: "Thinking-Only TLSR" 变体

一个更精细的方案:
- 只验证 action tokens (20-50 tokens) — 极快 (2ms)
- 如果 action 相同 → 接受整个 turn (包括不同的 thinking)
- Thinking tokens 不参与 acceptance decision

```python
def verify_action_only(turn, score_fn, context):
    """
    Only verify the action part (tool call).
    Thinking tokens are ignored for acceptance.
    """
    # Find action boundary
    action_start = find_action_start(turn.action_ids)  # e.g., <tool_call> position
    action_ids = turn.action_ids[action_start:]
    action_old_lps = turn.action_log_probs[action_start:]
    
    # Verify only action tokens
    # Context includes thinking tokens (as given)
    new_lps = score_fn(context + turn.action_ids[:action_start], action_ids)
    
    ratio = geometric_mean_ratio(action_old_lps, new_lps)
    return ratio_in_range(ratio)
```

优势: 更高 acceptance rate (只看 action, 不看 thinking)
劣势: Log-probs for thinking tokens 没有被验证 → 训练用的 log-probs 可能不准

### 影响 4: "Response Mask" 与 TLSR

VeRL/uni-agent 已经有 `response_mask`:
- Model tokens (thinking + action): mask = 1 (参与训练)
- Environment tokens: mask = 0 (不参与训练)

对 TLSR, response_mask 的意义:
- 只有 mask=1 的 tokens 的 log-probs 影响 training gradient
- 所以 verification 也应该只关注 mask=1 tokens
- Environment tokens 的 acceptance 无所谓 (它们不贡献 gradient)

但 context 仍然需要包含 all tokens (mask=0 的也影响后续 logits)。

### 影响 5: 长 Thinking 更有利于 CLT

CLT: n 越大, geometric mean 越集中。
Thinking model: 300 tokens/turn → n=300 → 方差 = σ²/300 (vs σ²/80 for short turns)

更大的 n → 更集中的 ratio → **更高的 acceptance probability!**

反直觉结论: **Thinking models 对 TLSR 更友好** (因为 turn 更长 → CLT 更强)

### 量化

| Model Type | Tokens/Turn | Verify Cost | Gen Cost | Ratio | CLT factor |
|-----------|-------------|-------------|----------|-------|------------|
| Standard | 80 | 5ms | 800ms | 0.6% | √80=8.9 |
| Thinking | 300 | 20ms | 3000ms | 0.7% | √300=17.3 |
| Deep Thinking | 1000 | 60ms | 10000ms | 0.6% | √1000=31.6 |

CLT factor (√n) 越大 → variance 越小 → acceptance 越高。
Deep thinking models: variance 极小 → 几乎所有 turns 都 accept!

## "Thinking Budget" 的优化

Thinking models 有一个有趣的 property:
- 不同 epoch 的 "thinking" 可能不同（推理路径变了）
- 但 "action" 通常相同（最终决定一致）

如果我们只 cache action + env_response (不 cache thinking):
- 节省 cache memory (300 → 50 tokens per turn cached)
- 但需要为 accepted turn 重新生成 thinking tokens

"Hybrid TLSR":
```
For each turn:
  1. Quick-check: verify action tokens only (2ms)
  2. If action accepted:
     - Option A: reuse old thinking (save 3000ms) → slight log-prob mismatch
     - Option B: regenerate thinking, skip action+env (save 50ms gen + 150ms env)
  3. If action rejected:
     - Full fresh generation (thinking + action + env)
```

Option A 更快但有 quality concern (thinking 的 log-probs 用于 training)。
Option B 更安全但 savings 减少（仍然要生成 thinking）。

**推荐: Option A (reuse everything, including thinking)**
理由: 
- 如果 geometric mean ratio (including thinking) 在范围内 → 整体 near-on-policy
- Thinking tokens 的 variance 被 CLT 平均掉了
- SO-PPO IS correction 处理剩余 bias

## 结论

| Claim | Evidence |
|-------|----------|
| Thinking models 更适合 TLSR | 更长 turns → 更强 CLT → 更高 acceptance |
| Verify cost 仍然极低 | 20ms verify vs 3000ms gen = 0.67% |
| Action-only verify 是可行变体 | 适用于 thinking 高度变化但 action 稳定的场景 |
| Cache memory 增加 | 300 tokens/turn vs 80 → ~3.7x more cache → 仍然 <1GB for SWE-Bench |

**TLSR 在 thinking model 范式下不仅有效，而且效果更好。**
