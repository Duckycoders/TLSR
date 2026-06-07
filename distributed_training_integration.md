# TLSR × Distributed Training: Framework-Specific Integration

## 各框架的 Scoring 架构 (from "Anatomy of RL Frameworks")

| 框架 | 训练-推理模式 | Scoring 位置 | TLSR 集成点 |
|------|-------------|-------------|-------------|
| VeRL | Colocated (3D redistribution) | Central driver | Driver 的 rollout 调度层 |
| OpenRLHF | Ray placement groups | Dedicated DeepSpeed processes | Scoring process |
| slime | HTTP service + buffer | Training service internal | Buffer 入口处 |
| AReaL | Fully decoupled pools | Async reward services | Buffer/queue 层 |
| PrimeRL | Standalone executables | HTTP API services | 独立 verification service |

## TLSR 的通用集成模式

### Pattern A: "Verification as Pre-Filter at Buffer Entry"

适用: AReaL, slime, PrimeRL (有 centralized buffer 的)

```
Standard:
  [Rollout Workers] → [experiences] → [Buffer] → [Training]

TLSR-Enhanced:
  [Rollout Workers] → [experiences] → [TLSR Verifier] → [Buffer] → [Training]
                                            ↑
                              [Trajectory Cache] ←──── [Buffer (previous epoch)]
                              
  TLSR Verifier decides:
    - This trajectory matches cache AND passes verification → SKIP rollout next time
    - This trajectory doesn't match → normal flow
```

### Pattern B: "Verification inside Rollout Worker"

适用: VeRL (colocated), OpenRLHF (dedicated workers)

```
Standard Rollout Worker:
  for prompt in batch:
    trajectory = generate_full_trajectory(prompt)
    send_to_trainer(trajectory)

TLSR Rollout Worker:
  for prompt in batch:
    cached = cache.get(prompt)
    if cached:
      accepted = verify(cached)  # Uses same GPU doing generation!
      trajectory = resume_from(accepted)
    else:
      trajectory = generate_full_trajectory(prompt)
    cache.put(prompt, trajectory)
    send_to_trainer(trajectory)
```

### Pattern C: "Verification as Separate Service"

适用: PrimeRL, 任何支持 HTTP API 的框架

```
[TLSR Verification Service] ← lightweight, can run on CPU or small GPU
       ↕ HTTP
[Rollout Orchestrator]
       ↕
[SGLang/vLLM Inference Servers]
       ↕
[Training Workers]
```

优势: 完全解耦，不影响现有架构
劣势: 网络开销（但 verification 数据量很小: token IDs + log-probs）

## VeRL 具体集成 (最详细)

VeRL 的 colocated 模式:
1. Training 阶段: GPU 做 FSDP forward + backward
2. Inference 阶段: GPU reshape 为 TP layout，跑 SGLang

TLSR verification 应该在哪个阶段?

**Option 1: 在 inference 阶段开头 (推荐)**
```
[Training epoch N complete] → [Weight sync] → 
[TLSR Verify (still in inference mode)] → [Generate only rejected turns] →
[Training epoch N+1]
```

优势:
- 已经在 inference mode → SGLang server 已启动
- 可以用 SGLang 的 batch scoring (/v1/score 或 compute_log_prob)
- Verification 完成后直接 generation → 无切换开销

**Option 2: 在 training 结束后、inference 开始前 (pipeline overlap)**
```
[Training epoch N] + [Async TLSR Verify (background on CPU or separate GPU)] →
[Inference: skip verified turns] → [Training epoch N+1]
```

优势: Verification 与 training 重叠 → zero visible overhead
劣势: 需要额外的 compute resource for background verify

**推荐: Option 1** (简单，利用现有 SGLang，几乎零延迟)

## OpenRLHF 集成

OpenRLHF 分离了:
- vLLM: 做 generation
- DeepSpeed: 做 scoring (reference log-prob)

TLSR verification = scoring operation → **直接用现有的 DeepSpeed scoring process!**

```python
# OpenRLHF already has this pattern:
ref_log_probs = scoring_process.compute_log_prob(prompts, responses)

# TLSR addition:
new_log_probs = scoring_process.compute_log_prob(contexts, cached_actions)
accepted = verify(old_log_probs, new_log_probs)
```

OpenRLHF 的 scoring process 就是 TLSR 需要的基础设施!
Integration: 在 scoring process 的调用前加一步 "check cache, verify if hit".

## slime 集成

slime 用 SGLang 做推理 + APRIL (partial completion):

```
Standard slime:
  1. Send 1.5x prompts to SGLang
  2. Wait for first 1.0x to complete
  3. Abort remaining 0.5x
  4. Train on completed trajectories

TLSR + slime:
  1. Check cache for all prompts
  2. Verify cached trajectories (SGLang scoring)
  3. For verified: skip generation entirely
  4. For unverified: send to SGLang for fresh generation
  5. APRIL still applies to fresh generation
  6. Train on verified + fresh trajectories
```

slime 的 APRIL 和 TLSR 互补:
- TLSR: 跳过已验证的 (from cache)
- APRIL: 对需要 fresh generation 的，多发一些然后 abort 慢的
- 两者同时减少 generation time

## FSDP 的权重 Gathering 问题

FSDP 在 forward pass 时需要 all-gather parameters:
- Training: 每个 micro-batch all-gather → forward → backward → reduce
- Inference: reshape to TP (或 gather full model on each rank)

TLSR verification 是一个 forward pass (scoring):
- 如果在 FSDP training mode → 需要 all-gather → 开销大
- 如果在 inference mode (SGLang) → 已经有完整模型 → 零额外开销

**关键: TLSR verification 应该在 inference mode 下执行 (不是 FSDP training mode)**

VeRL 的 sleep/wake 机制恰好支持这个:
1. Training 结束 → sleep (释放 training memory)
2. Wake inference mode → load/reshape weights for SGLang
3. **这时做 TLSR verification** (SGLang 已启动，模型已加载)
4. 然后做 generation (只对 rejected turns)
5. Sleep inference → wake training → next epoch

## DeepSpeed ZeRO Stage 3 + TLSR

ZeRO-3 分片参数到不同 GPU:
- Forward pass 时 all-gather needed parameters
- 每个 layer 的参数只在计算该 layer 时 gather

对 TLSR verification:
- 需要 full forward pass → 需要 all-gather all layers
- 但这跟正常 scoring 一样 (reference log-prob 也需要 full forward)
- 所以: TLSR 的开销 = 正常 scoring 的开销 → 已被框架优化过

## 总结

| 框架 | 集成方式 | 额外代码 | 利用现有能力 |
|------|---------|---------|-------------|
| VeRL (colocated) | Rollout worker 内 | ~130 行 | SGLang compute_log_prob |
| VeRL (server) | Pre-filter at rollout start | ~130 行 | SGLang /v1/score |
| OpenRLHF | Scoring process 前 | ~100 行 | DeepSpeed scoring |
| slime | Buffer 入口 | ~100 行 | SGLang scoring |
| AReaL | Async verification service | ~150 行 | Standalone scoring |
| PrimeRL | HTTP verification service | ~200 行 | HTTP API |

**核心发现: 所有主流 RL 框架都已经有 "scoring/log-prob computation" 的基础设施。TLSR 只需要在 scoring 之前加一个 cache lookup + acceptance check。实际改动 100-200 行。**
