# TLSR 在 VeRL Async Agent Loop 中的精确集成点

## VeRL Agentic RL 架构 (from docs)

```
                    ┌──────────────┐
                    │  Ray Trainer │
                    └──────┬───────┘
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
    ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
    │ Rollout      │ │ Rollout      │ │ Rollout      │
    │ Worker 0     │ │ Worker 1     │ │ Worker N     │
    └──────┬───────┘ └──────┬───────┘ └──────┬───────┘
           │                │                │
           ▼                ▼                ▼
    ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
    │ SGLang       │ │ SGLang       │ │ SGLang       │
    │ Server 0     │ │ Server 1     │ │ Server N     │
    └──────────────┘ └──────────────┘ └──────────────┘
```

Each Rollout Worker runs:
```python
async def rollout_episode(prompt):
    context = prompt
    turns = []
    while not done:
        # 1. Generate action (SGLang server)
        action = await sglang.generate(context)  ← TLSR intercepts HERE
        
        # 2. Execute environment
        env_response = await env.execute(action)
        
        # 3. Append to context
        context += action + env_response
        turns.append((action, env_response))
    
    return trajectory
```

## TLSR 精确集成

```python
async def tlsr_rollout_episode(prompt, cache, verifier, sglang, env):
    """TLSR-enhanced version of VeRL's async agent loop."""
    
    prompt_key = TLSRCache.hash_prompt(prompt.token_ids)
    cached = cache.get(prompt_key)
    
    context = list(prompt.token_ids)
    turns = []
    
    # ═══ TLSR PHASE: Verify cached turns ═══
    if cached:
        for turn in cached["turns"]:
            # Use SGLang's compute_log_prob (already exists in VeRL)
            new_lp = await sglang.compute_log_prob(context, turn["token_ids"])
            
            if verifier.accept(turn["old_logprobs"], new_lp):
                # ACCEPT: Skip generation AND env execution
                context.extend(turn["token_ids"])
                context.extend(turn["env_response_ids"])
                turns.append(turn)
            else:
                break  # Start fresh generation from here
    
    # ═══ GENERATION PHASE: Normal agent loop for remaining turns ═══
    while not done and len(turns) < max_turns:
        action = await sglang.generate(context)
        if action.is_done:
            break
        
        env_response = await env.execute(action)
        
        turn = {
            "token_ids": action.token_ids,
            "old_logprobs": action.logprobs,
            "env_response_ids": env_response.token_ids,
        }
        turns.append(turn)
        context.extend(turn["token_ids"])
        context.extend(turn["env_response_ids"])
    
    # ═══ CACHE UPDATE ═══
    cache.put(prompt_key, {"turns": turns})
    
    return Trajectory(prompt=prompt, turns=turns)
```

## 关键问题: compute_log_prob 的 async 性质

VeRL 的 agent loop 是 async 的（asyncio coroutines）。
`compute_log_prob` 也必须是 async 的——它需要把请求发给 SGLang server。

好消息：VeRL 已经有 async SGLang 接口：
- `generate()` 是 async
- `compute_log_prob()` 也是 async (从 docs 推断)

所以 TLSR 的 verification 调用自然融入 async 架构。
而且：**多个 trajectory 的 verification 可以并发执行**（不同 prompt 的 verify 互不依赖）。

## 并发 Verification 优化

```python
# 标准: 顺序 verify 每个 trajectory
for prompt in batch:
    await verify_and_rollout(prompt)  # 串行

# 优化: 并发 verify 所有 trajectories 的 turn 0
# (因为 turn 0 的 context 都是 prompt — 可以 batch)
turn0_results = await batch_verify_turn0(all_prompts, all_cached_turn0s)

# 然后对每个 trajectory 独立继续
tasks = []
for i, prompt in enumerate(batch):
    if turn0_results[i].accepted:
        tasks.append(continue_verify_from_turn1(prompt, cached[i]))
    else:
        tasks.append(fresh_generate(prompt))
await asyncio.gather(*tasks)
```

这种 "batch verify turn 0 → parallel verify rest" 的模式利用了：
1. GRPO group sampling: 同一 prompt 的 G 个 response 的 turn 0 context 相同
2. SGLang RadixAttention: 共享 prompt prefix 的 KV cache
3. asyncio: 并发处理多个独立 trajectory

## 不需要修改 VeRL 的哪些部分

以下 VeRL 组件 **完全不需要改动**:
- Training loop (PPO/GRPO loss computation)
- Value function estimation
- Advantage calculation
- Weight update
- Weight synchronization
- Model parallelism configuration
- Logging and checkpointing

需要改动的只是:
1. Rollout worker 的 agent loop function (~50 行)
2. 添加 TLSRCache class (~30 行)
3. 添加 TLSRVerifier class (~40 行)
4. Configuration file 添加 TLSR 参数 (~10 行)

**总改动: ~130 行 Python，零架构变更。**
