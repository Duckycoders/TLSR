# 重大更新：SGLang /v1/score 已存在！

## 发现

SGLang 已经有 `/v1/score` endpoint:
- 计算给定 token sequence 的 log-probabilities
- 不做 autoregressive generation
- 支持 `label_token_ids` 和 `apply_softmax`
- 为 "computing log-probabilities and validating predefined continuations" 设计

## 对 TLSR 的影响

这意味着 TLSR 的实现难度大幅降低！

### 之前的计划:
1. 设计 scoring API (RFC)
2. 实现 scoring endpoint from scratch
3. 集成到 RL loop
4. 验证性能

### 更新后的计划:
1. ~~设计 scoring API~~ ← 已存在！
2. 验证 `/v1/score` 对 TLSR use case 的适用性
3. 可能需要的小改动:
   - Batch 支持（同时 score 多个 turn）
   - Prefix caching（同 prompt 的多个 response 共享 KV cache）
   - Priority scheduling（不阻塞 generation）
4. 在 VeRL agent loop 中集成

### 具体调用方式 (TLSR 使用 /v1/score):

```python
import requests

def verify_turn(sglang_url, context_tokens, action_tokens):
    """
    Use SGLang's existing /v1/score to verify a cached turn.
    """
    response = requests.post(f"{sglang_url}/v1/score", json={
        "text": context_tokens,  # or prompt text
        "label_token_ids": action_tokens,  # tokens to score
        "apply_softmax": False,  # we want raw log-probs
    })
    
    log_probs = response.json()["log_probs"]  # per-token log P
    return log_probs


def tlsr_verify_trajectory(sglang_url, cached_trajectory, lenience=1.2):
    """
    Verify entire trajectory using existing SGLang infrastructure.
    """
    context = cached_trajectory.prompt_tokens
    accepted_turns = []
    
    for turn in cached_trajectory.turns:
        # Use /v1/score to compute new log-probs
        new_log_probs = verify_turn(sglang_url, context, turn.action_tokens)
        
        # Check geometric mean IS ratio
        old_lp = turn.cached_log_probs
        mean_log_ratio = sum(n - o for n, o in zip(new_log_probs, old_lp)) / len(old_lp)
        geo_mean_ratio = math.exp(mean_log_ratio) * lenience
        
        if 0.5 <= geo_mean_ratio <= 2.5:
            # ACCEPT: skip generation + env for this turn
            accepted_turns.append(turn)
            context.extend(turn.action_tokens)
            context.extend(turn.env_response_tokens)
        else:
            # REJECT: re-generate from here
            break
    
    return accepted_turns
```

## 需要验证的问题

1. **`/v1/score` 的性能**: 它有多快？batch 支持如何？
   - 如果内部实现是 chunked prefill → 非常快（一次 forward pass）
   - 如果每个请求独立处理 → 可能需要 batch 优化

2. **Prefix caching**: `/v1/score` 是否利用 RadixAttention？
   - 如果是 → 同 prompt 的多次 score 只需 prefix KV 一次
   - 如果不是 → 需要提 PR 添加

3. **与 RL weight update 的交互**: 
   - Weight update 后 `/v1/score` 自动使用新权重？
   - 还是需要显式触发 reload？

4. **Memory overhead**: 
   - scoring 是否分配 KV cache？
   - 由于不需要 decode，理论上不需要 KV cache（只需要 prefill 一次）

## 下一步行动（真正可执行）

1. **Fork SGLang + 读 /v1/score 源码** (1天)
   - `python/sglang/srt/entrypoints/` 下找 score endpoint
   - 理解内部实现：是走 scheduler 还是独立路径？
   - 看看 batch/prefix cache 支持情况

2. **写 benchmark 脚本** (半天)
   - 测量 /v1/score 的 latency (single request vs batch)
   - 对比 generation 时间
   - 验证 prefix caching 是否 work

3. **实现 TLSR wrapper** (1天)
   - Python 包：接受 trajectory cache + SGLang URL
   - 调用 /v1/score 做 turn-by-turn verification
   - 返回 accepted turns + rejection point

4. **集成到 VeRL** (2-3天)
   - Hook into agent loop
   - Add trajectory caching logic
   - End-to-end test with mock environment

这个路径不需要 GPU — 只需要一个跑 SGLang 的服务器做 API 调用测试。
如果没有 GPU，可以用 mock 数据测试逻辑正确性，等有 GPU 时再跑端到端。
