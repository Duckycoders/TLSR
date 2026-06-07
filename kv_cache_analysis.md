# TLSR × KV Cache: Memory-Optimal Verification

## 核心问题

TLSR verification = 一次 prefill (forward pass)。
问题: 这个 prefill 是否需要分配 KV cache？

### 标准 prefill 流程:
1. Forward pass: 计算 attention (需要临时 KV)
2. 存储 KV cache (为后续 decode 准备)
3. 输出 logits

### TLSR verification 需要:
1. Forward pass: 计算 logits for response tokens ✓
2. 存储 KV cache: **不需要!** (不做 decode) ✗
3. 输出 per-token log-probs ✓

## Memory-Optimal Verification: Discard KV After Scoring

```python
# 标准 generation:
kv_cache = model.prefill(input_ids)  # Allocate KV
output_ids = model.decode(kv_cache)   # Autoregressive

# TLSR verification (no KV cache needed!):
logits = model.forward_no_cache(input_ids)  # Just compute logits
log_probs = logits.log_softmax(-1)          # Extract log-probs
# Done! No KV cache allocation!
```

### Memory savings:

KV cache per sequence (7B model, 4K context):
- 2 (K+V) × 32 layers × 4096 dim × 4K tokens × 2 bytes = ~2 GB

TLSR verification per sequence:
- Only activation memory during forward pass
- ~0.5 GB for 4K token forward pass
- Released immediately after (no persistent allocation)

**TLSR verification 用 forward-only mode 可以节省 ~75% 的 GPU memory。**

## Implications

### 1. 更高的 batch size for verification

Since verification doesn't need persistent KV cache:
- 标准 generation: 8×H100 can handle ~64 concurrent sequences (KV-limited)
- TLSR verification: same GPUs can handle ~256 concurrent verifications!

→ Verification throughput = 4x higher than generation throughput
→ 120K turns 的 verification 在更短时间内完成

### 2. Verification 可以在 KV-full 时进行

Even when the SGLang server's KV cache is full (serving generation requests):
- Verification 不需要新的 KV allocation
- 可以在不抢 KV cache budget 的情况下进行
- 只需要 activation memory (临时的, forward pass 结束就释放)

### 3. 与 RadixAttention 的交互

SGLang 的 RadixAttention:
- 缓存之前 seen 的 prefix 的 KV
- 如果 verification request 的 context 已经在 radix cache 中 → 免费的 prefix!
- 特别是: 同一 prompt 的多个 response verification 共享 prompt KV

最优策略:
```
Step 1: Prefill prompt (allocate KV in radix cache)
Step 2: For each cached turn's verification:
  - Reuse prompt KV from radix cache ✓ (free!)
  - Forward pass only for response tokens (no new KV needed for output)
  - Get logits → compute log-probs → done
  
Memory cost: 1 × prompt_KV + 0 × response_KV = minimal!
```

### 4. 新的 SGLang API suggestion

```python
# Proposed: /v1/logprobs endpoint with no_cache=True
POST /v1/logprobs
{
    "prompt_token_ids": [...],
    "response_token_ids": [...],
    "no_cache": true,  # Don't allocate persistent KV for this request
    "use_prefix_cache": true,  # But DO use radix cache for prefix
}
```

This tells SGLang:
- Use cached prefix KV if available (radix hit)
- But don't store new KV entries for this request
- Just return logprobs and free all temporary memory

## 实现层面

SGLang 内部已有类似机制:
- `release_memory_occupation` / `resume_memory_occupation` (sleep/wake)
- 这些用于在 generation 和 training 之间切换
- Verification 可以用类似机制: "lightweight forward pass without KV persistence"

VeRL 的 `compute_log_prob()` 可能已经是这样实现的:
- 它做 forward pass 返回 log-probs
- 不太可能为每个 scoring request 持久化 KV cache
- 需要确认具体实现

## Summary

| 操作 | KV Cache 需求 | GPU Memory | Throughput |
|------|--------------|-----------|------------|
| Generation (1 seq) | 2GB persistent | High | Limited by KV budget |
| TLSR Verification | 0 persistent | Low (activation only) | 4x higher batch |
| Verify with prefix cache | Reuse existing | Minimal | Near-free for same-prompt |

**结论: TLSR verification 是 memory-friendly 的操作。它不与 generation 争抢 KV cache 资源，可以高效地在 generation 的间隙执行。**
