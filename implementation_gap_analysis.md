# SGLang /v1/score 与 TLSR 需求的差距分析

## 当前 /v1/score API

```python
# 当前设计
POST /v1/score
{
    "model": "model-name",
    "query": "The capital of France is",   # context/prompt
    "items": ["Paris", "London"],           # candidates to score
    "label_token_ids": [9454, 2753],        # FIXED token ids to extract prob for
    "apply_softmax": false,
    "item_first": false
}

# Response: probability of label_token_ids given (query + item)
# Returns scores[i][j] = P(label_token_j | query + item_i)
```

## TLSR 需要什么

```python
# TLSR needs: per-token log-prob for the ENTIRE response sequence
POST /v1/score  (proposed extension)
{
    "model": "model-name",
    "prompt_token_ids": [1, 2, 3, ...],     # context tokens
    "response_token_ids": [10, 11, 12, ...], # tokens to score
    "return_per_token_logprob": true          # NEW: return P(token_i | prompt + tokens_0..i-1)
}

# Response: 
{
    "logprobs": [-0.5, -1.2, -0.3, ...],    # per-token log-prob
    "total_logprob": -15.7                    # sum
}
```

## 差距

| 需求 | 当前 /v1/score | TLSR 需要 |
|------|---------------|-----------|
| Input | text query + text items | token IDs (no re-tokenization) |
| Output | P(fixed_label_token) | P(each response token | prefix) |
| 粒度 | 每个 item 一个/几个 score | 每个 token 一个 score |
| Batch | 多个 items per call | 多个 (prompt, response) pairs |
| Prefix cache | 未明确 | 必须 (同 prompt 多 response) |

## 三种实现路径

### 路径 A: 用现有 /v1/completions + logprobs=True + max_tokens=0

SGLang 的 completions API 支持 `logprobs` 参数。如果我们：
- 把 `prompt = context + response` 作为 input
- 设置 `max_tokens=0`（不生成新 token）
- 设置 `echo=True` + `logprobs=True`

这会返回 input 中每个 token 的 log-prob！

```python
# 可能已经能工作的方案!
response = requests.post(f"{url}/v1/completions", json={
    "model": "model-name",
    "prompt": context_tokens + response_tokens,  # 完整序列
    "max_tokens": 0,                             # 不生成
    "echo": True,                                # 返回 input 的 logprobs
    "logprobs": len(response_tokens),            # 返回多少 top logprobs
})
# 从结果中提取 response 部分的 per-token logprobs
```

**优势**: 不需要任何 SGLang 代码修改！
**劣势**: 
- 可能有 overhead（分配 KV cache 给完整序列）
- 不确定 `echo=True + max_tokens=0` 是否被支持
- `logprobs` 参数可能只返回 top-K 而非指定 token 的

### 路径 B: 用 VeRL 的 compute_log_prob()

VeRL 的 SGLang worker 已经有 `compute_log_prob()` 方法：
```python
# verl/workers/sglang_worker.py (概念)
def compute_log_prob(self, data):
    """Compute per-token log-probs for given sequences."""
    outputs = self.actor.infer_batch(data=data)
    return outputs.logprobs
```

这就是 TLSR 需要的！但它是 internal API（不通过 HTTP）。

**优势**: 已实现、已测试、直接可用
**劣势**: 只在 VeRL 内部可用，不是通用的 HTTP endpoint

### 路径 C: 新 endpoint /v1/logprobs (最佳长期方案)

设计一个专用的 log-prob 计算 endpoint：
```python
POST /v1/logprobs
{
    "prompt_token_ids": [1, 2, 3],
    "response_token_ids": [10, 11, 12],
    # Optional: batch multiple responses for same prompt (prefix sharing)
    "batch_responses": [[10, 11, 12], [20, 21, 22], [30, 31, 32]],
    "priority": "low"  # don't preempt generation
}

# Response:
{
    "logprobs": [[-0.5, -1.2, -0.3], [-0.8, -0.9, -1.1], ...],
    "total_logprobs": [-2.0, -2.8, ...]
}
```

## 推荐实现策略

### 短期 (1-2天): 验证路径 A
1. 启动 SGLang server (需要 GPU，或用 mock)
2. 测试 `max_tokens=0 + echo=True + logprobs` 是否 work
3. 如果 work → TLSR 可以立即实现，无需任何 SGLang PR

### 中期 (1周): 用 VeRL 的 compute_log_prob (路径 B)
1. 在 VeRL 的 agent loop 中添加 TLSR verification
2. 直接调用现有的 `compute_log_prob()` 做 turn-level 检查
3. 这是最快的端到端 POC 路径

### 长期: 提 PR 到 SGLang (路径 C)
1. 新 endpoint 专为 RL verification 设计
2. 内置 prefix sharing (RadixAttention)
3. 低优先级调度（不阻塞 generation）
4. 连接到 #24119 (RL inner loop)

## 关键验证：echo + max_tokens=0 是否支持

从 SGLang 文档和 OpenAI-compatible API 规范：
- `echo`: 返回 prompt 的 token 信息（包括 logprobs）
- `max_tokens=0`: 不生成新 token
- `logprobs`: 返回 log probabilities

如果 SGLang 完全兼容 OpenAI API spec → 路径 A 应该直接 work。
但实际可能有 edge cases（某些组合未被测试）。

## 结论

**最大的好消息**：VeRL 已经有 `compute_log_prob()` — 直接可以用！

TLSR 的实际实现难度：
- 不需要写新的 SGLang endpoint
- 只需要在 VeRL agent loop 中添加：
  1. Trajectory cache (~50 行代码)
  2. Turn-level verification using compute_log_prob (~30 行)
  3. Conditional generation skip (~20 行)
  
**总代码量估计: ~100 行核心逻辑**，加上配置和 logging。
这是一个 weekend project 级别的实现难度。
