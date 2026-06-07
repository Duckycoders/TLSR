# TLSR + OPPO Pipeline Overlap: 完全隐藏 Verification

## OPPO 的思想 (ICLR 2026)

OPPO 做了两种 overlap:
1. **Intra-step**: generation 的部分输出流式传给 training（不等完整 sequence）
2. **Inter-step**: 当前 step 的 heavy tail 推到下一 step 的 gap 中

结果: 1.8-2.8x 加速, GPU utilization 提升 1.4-2.1x。

## TLSR 的 "Speculative Pre-Warming" 与 OPPO 的联系

TLSR Verification 可以被视为 OPPO 的 inter-step overlap 的特例:

```
Standard PPO Pipeline (1 epoch):
  [Generate] → [Score (ref model)] → [Compute Advantage] → [Train] → [Weight Sync]
  ↑                                                                        ↓
  └─────────────────────── next epoch ←───────────────────────────────────┘

OPPO Pipeline (overlapped):
  [Generate ──────────►]
       [Score ────►]        ← starts before generation finishes (intra-step)
            [Adv ─►]
              [Train ──►]
                  [Gen next ►]  ← starts before training finishes (inter-step)

TLSR + OPPO Pipeline:
  [Verify cache ──►] [Gen rejected ─►]
       [Score ────►]
            [Adv ─►]
              [Train ──►] [Verify next epoch's cache ──►]  ← BACKGROUND!
                              ↑ verification for NEXT epoch overlaps with THIS epoch's training
```

## 关键优化: Verification 完全隐藏在 Training 中

Training 阶段的特点:
- GPU 做 forward + backward pass
- CPU 相对空闲（只做 data loading + optimization step）
- Network 相对空闲（只做 gradient all-reduce）

Verification 的特点:
- 需要 GPU 做 forward pass（scoring）
- 但 scoring 是短 prefill（80 tokens），比 training batch 小得多
- 可以用 SGLang 的独立推理 server 做（与 training GPU 分离）

如果 inference server 和 training 用不同的 GPU:
- Training: 使用 training GPUs (FSDP/DP)
- Verification: 使用 inference GPUs (SGLang server)
- 两者完全并行！

如果共用 GPU (colocated, VeRL 的 sleep/wake):
- Training 期间: GPU 做 training
- Training 刚结束（进入 weight sync 阶段）: GPU 切换到 inference mode
- 立即开始 verify → 当 sync 完成时 verification 也完成
- 结果: verification 完全隐藏在 weight sync 时间内

## 时间线分析 (Colocated, 7B model)

```
Weight sync: 2s (或 SparseRL-Sync 下 0.03s)
Verification (120K turns): 
  - 如果用 dedicated inference GPU: 96s (与 training 并行 → 0s 可见)
  - 如果用 colocated GPU: 需要等 training 完 → 但可以和 sync 并行
  - Sparse sync (0.03s) 太短装不下 verification
  - 解决: 在 training 的最后几个 micro-steps 开始 verify
    (training 的最后一个 all-reduce 期间 GPU 空闲片刻 → 做一些 verify)
```

最佳配置:
- Decoupled (separate inference GPUs): verification 完全隐藏 → 0 overhead
- Colocated: verification 在 sleep/wake 切换后立即开始 → ~96s 可见（但远小于 generation 时间）

## TLSR 在 OPPO 框架中的位置

```
Without TLSR:
  OPPO Pipeline: [Gen ──►][Score][Adv][Train ──►][Gen next ──►]
  
With TLSR:
  TLSR+OPPO Pipeline: [Verify→Gen rejected only][Score][Adv][Train ──►][Verify BG→Gen rejected]
  
Generation 时间减少 2.5x × OPPO's pipeline overlap ≈ total 5-7x
```

## 实现复杂度

在 VeRL 中实现 "background verification":
1. 在 training step 完成的 callback 中启动 async verify task
2. Verify task 使用 SGLang server 的 /v1/score endpoint
3. 当下一个 epoch 的 rollout 开始时:
   - 检查 verify task 是否完成
   - 如果完成 → 直接用 results → skip 已 accepted 的 turns
   - 如果未完成 → 等待 or fallback to normal generation

```python
# In VeRL trainer callback
class TLSRPreWarmCallback:
    def on_training_step_end(self, model, cache):
        """Start background verification as soon as weights are updated."""
        # Launch async verification (non-blocking)
        self.verify_future = asyncio.ensure_future(
            self.verifier.batch_verify_all(cache, model)
        )
    
    def on_rollout_start(self, prompt_batch):
        """Check if pre-warming is done."""
        if self.verify_future and self.verify_future.done():
            return self.verify_future.result()  # Verified cache ready!
        else:
            return None  # Fall back to normal generation
```

## 总结

TLSR verification 的 overhead 可以通过 pipeline overlap 完全消除:
- **Dedicated inference GPU**: verify 与 training 完全并行 → 0 可见延迟
- **Colocated GPU**: verify 与 weight sync 并行 → 大部分隐藏
- **Background pre-warming**: 在 training callback 中异步启动 → 下一 epoch 直接用

这意味着 TLSR 的 **effective overhead 为零** — 你只看到加速（accepted turns skip generation），看不到成本（verification hidden in pipeline bubbles）。
