# [RFC] Turn-Level Speculative Rollout (TLSR) for Agentic RL Acceleration

## Summary

Propose adding trajectory caching + turn-level verification to VeRL's agent loop, enabling 2-3x rollout speedup by reusing verified turns from previous epochs instead of regenerating them.

## Motivation

Agentic RL rollout is the dominant bottleneck (87% of training time). In multi-turn tasks like SWE-Bench:
- Most turns don't change between consecutive epochs (RL fine-tuning changes <1% of params per step)
- Environment calls are expensive (100ms - 30s each)
- Verifying a turn (one prefill pass) is ~100x cheaper than regenerating it

SPEC-RL (2509.23232) demonstrated 66% token reuse / 2.88x speedup for single-turn tasks.
TLSR extends this to multi-turn agentic settings by working at turn granularity.

## Design

### Core Idea
After each training step, instead of regenerating all trajectories from scratch:
1. Cache trajectories from the current epoch
2. Next epoch: verify each cached turn under the updated policy using `compute_log_prob`
3. Accept turns where the geometric mean IS ratio is within bounds
4. Only regenerate from the first rejected turn onwards

### Key Insight: Environment Determinism
For accepted turns, both generation AND environment calls can be skipped:
- If the agent generates the same action → environment gives the same response
- This saves env execution time on top of generation time

### Integration Point
Modify the async agent loop in rollout workers. No changes to training, loss computation, or weight sync.

```python
# Before (standard agent loop):
async def rollout(prompt):
    while not done:
        action = await sglang.generate(context)
        env_resp = await env.execute(action)
        context += action + env_resp

# After (TLSR-enhanced):
async def rollout(prompt):
    cached = cache.get(prompt)
    # Phase 1: Verify cached turns
    for turn in cached.turns:
        new_lp = await sglang.compute_log_prob(context, turn.tokens)
        if accept(turn.old_lp, new_lp):
            context += turn.tokens + turn.env_tokens  # Skip gen + env!
        else:
            break
    # Phase 2: Generate remaining turns normally
    while not done:
        action = await sglang.generate(context)
        env_resp = await env.execute(action)
        context += action + env_resp
```

### Acceptance Criterion
Turn-level geometric mean IS ratio (same as SO-PPO/ST-PPO):
```
r_turn = exp(mean(log π_new(a_i) - log π_old(a_i)))
Accept if 0.5 ≤ r_turn × lenience ≤ 2.5
```

### Configuration
```yaml
tlsr:
  enabled: true
  lenience_factor: 1.2
  max_accepted_turns: 20
  cache_max_entries: 5000
```

## Theoretical Justification

1. **Bias bound**: TLSR introduces O(ε²) bias where ε ≈ 0.03 — within PPO's clip tolerance
2. **CLT concentration**: Turn-level (80+ tokens) acceptance is more reliable than token-level due to CLT
3. **SO-PPO compatibility**: The same mathematical quantity is used for off-policy correction — no additional correction needed
4. **SPEC-RL precedent**: 66% token reuse with no quality degradation in single-turn RL

## Expected Impact

| Metric | Value |
|--------|-------|
| Turn acceptance rate | 50-70% (varies with training stage) |
| Speedup (coding agent, 15 turns) | 2.0-3.0x |
| Memory overhead (cache) | 0.1-0.5 GB |
| Code changes | ~130 lines |
| Compatibility | GRPO, PPO, DAPO |

## Prior Art

- SPEC-RL: Token-level speculative rollout (single-turn only)
- POPO: Prompt-level filtering (orthogonal, can combine)
- Experience Replay: Full trajectory reuse without verification
- SO-PPO: Turn-level IS ratio for off-policy correction (same math, different purpose)

## Implementation Plan

1. Add `TLSRCache` class (LRU cache for trajectories)
2. Add `TLSRVerifier` class (acceptance criterion)
3. Modify `rollout_episode()` to check cache before generating
4. Add configuration options
5. Add logging/metrics for acceptance rate tracking

## Why VeRL is the Ideal Target

1. **`compute_log_prob` already exists** — VeRL's rollout workers already compute per-token log-probs for the policy gradient. TLSR verification is a single call to this existing function.
2. **SGLang `/v1/score` endpoint** — VeRL's default serving backend already exposes batch scoring with prefix caching, making verification essentially free.
3. **Async agent loop architecture** — VeRL's sleep/wake design naturally accommodates the verify-then-generate two-phase pattern.
4. **Active agentic RL development** — VeRL/Uni-Agent is the community's primary platform for multi-turn RL; TLSR addresses its most expensive phase.

## Prototype Available

A working implementation (~130 lines, pip-installable) is available at `tlsr/` in this repository. Unit tests pass. The integration requires modifying only `rollout_episode()` in VeRL's rollout worker.

## Open Questions

1. Should we re-execute env for accepted turns with stochastic tools (pytest)?
2. What's the optimal lenience factor for different KL regimes?
3. Should we force at least 1 fresh response per GRPO group for diversity?
4. Should TLSR metrics (accept rate, cache hit ratio) be exposed via VeRL's existing telemetry?
