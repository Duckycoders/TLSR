# TLSR Verification Throughput Optimization

## 问题：大规模训练中 Verification 的吞吐需求

典型配置: 1000 prompts × 8 responses × 15 turns = 120,000 turn verifications per epoch
每次 verification: 1 prefill pass for ~80 tokens

如果串行执行: 120,000 × 5ms = 600s = 10 minutes (可接受但不理想)
如果 batch 执行: 可以大幅减少到 <1 minute

## Batched Verification Strategy

### Level 1: Same-Prompt Batch (Group Sampling)

GRPO 中同一 prompt 有 G=8 个 responses。
它们的 turn 0 验证共享完全相同的 context (= prompt)。

```
Prompt P: [Response_1, Response_2, ..., Response_8]
         Turn 0: all 8 have same context (just the prompt)
         → Batch verify all 8 turn-0 actions in ONE prefill

SGLang 可以利用 RadixAttention:
- Prompt KV cache 只计算一次
- 8 个 turn-0 verification 只需要 append 8 个 action sequences
- 总成本 ≈ 1 × prefill(prompt) + 8 × prefill(turn_action) ≈ 5ms + 8×1ms = 13ms
- vs 串行: 8 × 5ms = 40ms → 3x speedup just from batching turn 0
```

### Level 2: Cross-Prompt Batch (Scheduler-Level)

不同 prompt 的 verification 互不依赖 → 可以完全并行。
SGLang 的 continuous batching 天然支持:
- 同时处理多个 scoring requests
- 每个 request 是一次 short prefill
- GPU 利用率: 80 tokens × batch_size << GPU 容量

```
Typical H100 capacity: prefill ~50K tokens/batch
TLSR verification: 80 tokens/request
→ 可以同时处理 50000/80 = 625 verifications per batch
→ 120,000 turns / 625 per batch = 192 batches
→ 192 × ~2ms per batch (GPU pipeline) = 384ms total!
```

### Level 3: Overlapped Verification (Pipeline with Generation)

不需要等所有 verification 完成再开始 generation:
```
Time:  [Verify batch 1..100] [Verify batch 101..200] [Generate rejected...]
                              ↑ As soon as a prompt's verification is done,
                                start its generation immediately
```

SGLang 的 scheduler 已经支持这种混合 workload:
- Scoring requests (short prefill) 和 Generation requests (long decode) 共存
- Short prefills 可以插入 decode steps 的 gaps
- "Chunked prefill" 确保不会 starve decode

## Verification 对 GPU 的影响

关键问题：Verification 会不会抢占 generation 的 GPU 资源？

分析:
- Verification = short prefill (80 tokens)
- Generation = long decode (80 tokens autoregressive)
- Prefill 是 compute-bound, Decode 是 memory-bandwidth-bound
- 两者使用 GPU 的不同资源 → 可以一定程度并行!

SGLang 的 chunked prefill 策略:
- 把 long prefill 分成 chunks
- 在 decode batches 的间隙执行 prefill chunks
- TLSR verification 的 80-token prefill 恰好是一个 small chunk
- 可以完全隐藏在 decode pipeline 的 bubble 中

## 极限吞吐估算

在 8×H100 (TP=8) for 70B model:
- Prefill throughput: ~100K tokens/s
- TLSR 验证 120K turns × 80 tokens = 9.6M tokens
- Time: 9.6M / 100K = 96 seconds

但这是 dedicated 计算。如果与 generation pipeline overlap:
- Generation 一个 epoch 需要 ~30 分钟 (for non-accepted turns)
- Verification 需要 96 秒 (如果单独计算)
- 96s / 1800s = 5.3% of generation time → 完全可以隐藏

**结论: Verification overhead is negligible at scale (<5% of generation time)**

## 实现优化列表

| 优化 | 效果 | 实现复杂度 |
|------|------|-----------|
| Same-prompt batch (RadixAttention) | 3x for turn 0 | 低 (SGLang 已支持) |
| Cross-prompt parallel | Near-zero latency | 低 (async requests) |
| Chunked prefill overlap | Hide in decode gaps | 零 (SGLang 已做) |
| Quick-check (5 tokens) | 16x less compute | 低 (截短 input) |
| Skip if KL < threshold | 零 compute for stable epochs | 低 (simple check) |
| MoE routing pre-check | Avoid full forward for routing match | 中 |

## 总结

TLSR verification 的计算开销在实际部署中是 **可以忽略的**：
- 理论最坏情况: 96s for 120K turns (< 5% of epoch time)
- 实际 (with overlap + batching): <1% of epoch time
- 这意味着 TLSR 的加速 ≈ pure acceptance rate gains, 几乎无 overhead
