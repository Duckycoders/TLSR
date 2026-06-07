# RFC Draft: SGLang Batch Scoring API for RL Verification

## Motivation

Multiple RL training frameworks need efficient batch log-probability computation:

1. **PPO/GRPO training**: Computing log_prob(response | prompt) under the current policy for KL penalty and advantage estimation
2. **SPEC-RL verification**: Checking if cached tokens are still valid under updated policy  
3. **TLSR (proposed)**: Turn-level verification of multi-turn trajectories
4. **Off-policy correction**: Computing importance weights for replay buffer data

Currently, VeRL uses SGLang's `compute_log_prob()` method, but it's designed for single-request evaluation. For RL inner loops, we need:
- **Batch processing**: Score hundreds of (prompt, response) pairs simultaneously
- **Prefix sharing**: Multiple responses to the same prompt should share prefix KV cache
- **Priority scheduling**: Scoring requests shouldn't block generation requests
- **Streaming results**: Return results as they complete, don't wait for full batch

## Proposed API

### Endpoint: POST /v1/scoring

```json
{
  "requests": [
    {
      "prompt_token_ids": [1, 2, 3, ...],    // or "prompt": "text"
      "response_token_ids": [10, 11, 12, ...], // tokens to score
      "group_id": "prompt_abc",                // for prefix sharing
      "return_per_token": true                  // per-token or sum
    },
    // ... batch of requests
  ],
  "priority": "low",           // don't preempt generation
  "prefix_cache": true,        // use RadixAttention for shared prefixes
  "streaming": false           // return all at once vs SSE stream
}
```

### Response

```json
{
  "results": [
    {
      "log_probs": [-0.5, -1.2, -0.3, ...],  // per-token log probs
      "total_log_prob": -15.7,                 // sum
      "num_tokens": 80
    },
    // ...
  ]
}
```

## Implementation Strategy

### Phase 1: Minimal — Scoring as "Generation with 0 new tokens"

The simplest implementation: a scoring request is just a prefill (forward pass on all tokens) with no decoding step.

```python
# In sglang/srt/managers/scheduler.py
class ScoringRequest:
    """A request that only computes log-probs, no generation."""
    def __init__(self, prompt_ids, response_ids, group_id=None):
        self.all_token_ids = prompt_ids + response_ids
        self.prompt_len = len(prompt_ids)
        self.response_len = len(response_ids)
        self.group_id = group_id  # for prefix cache lookup
    
    def execute(self, model):
        # Single forward pass over all tokens
        logits = model.forward(self.all_token_ids)
        # Extract log-probs for response tokens only
        response_logits = logits[self.prompt_len - 1 : -1]  # shifted by 1
        log_probs = compute_log_probs(response_logits, self.all_token_ids[self.prompt_len:])
        return log_probs
```

Key insight: This is computationally identical to a prefill operation.
SGLang already has optimized prefill with:
- Chunked prefill for long sequences
- RadixAttention for prefix cache hits
- Flash attention for the actual computation

### Phase 2: Prefix-Aware Batching

For RL with group sampling (same prompt, N responses):
- First request: full prefill (prompt + response)
- Subsequent requests (same prompt): only prefill response tokens, reuse prompt KV

This is exactly what Schedule-Level Prefix Reuse does in training.
For scoring, it means: O(prompt_len) once + O(response_len) × N times.

### Phase 3: Priority Queue Integration

Scoring requests should not block generation:
- Add `ScoringBatch` alongside existing `RunBatch`
- Schedule scoring only when GPU has spare cycles
- Use smaller batch sizes for scoring to fit in gaps
- Preemptable: if generation request arrives, pause scoring

### Relationship to Existing SGLang Features

| Feature | Status | Relevance |
|---------|--------|-----------|
| RadixAttention | Exists | Prefix sharing for scoring |
| Chunked Prefill | Exists | Long sequence scoring |
| /v1/completions logprobs=True | Exists | Returns log_probs during generation |
| compute_log_prob() in VeRL | Exists | Single-request scoring |
| /pause_generation | Exists | Can protect scoring from preemption |
| Deterministic inference | Exists | Ensures scoring matches generation |

### Connection to SGLang #24119

Issue #24119 asks for:
1. Scheduler drain for safe weight updates → scoring benefits from this
2. IPC weight transfer → scoring needs current weights
3. Better RL inner loop → scoring IS the inner loop

Our contribution: The scoring endpoint is a concrete building block for #24119.

## Use Cases

### Use Case 1: TLSR Turn-Level Verification

```python
# After weight update, verify cached trajectories
scoring_requests = []
for traj in cached_trajectories:
    context = traj.prompt_tokens
    for turn in traj.turns:
        scoring_requests.append({
            "prompt_token_ids": context,
            "response_token_ids": turn.action_tokens,
            "group_id": f"traj_{traj.id}"
        })
        context = context + turn.action_tokens + turn.env_tokens

results = sglang.batch_score(scoring_requests)

# Check acceptance
for i, (turn, result) in enumerate(zip(all_turns, results)):
    ratio = exp(result.total_log_prob - turn.old_log_prob)
    if ratio < threshold:
        # Reject from here; re-generate remaining turns
        break
```

### Use Case 2: SPEC-RL Integration

```python
# Verify cached tokens from previous epoch
for response in cached_responses:
    new_log_probs = sglang.score(prompt, response.tokens)
    # Token-by-token acceptance check
    for i, (old_lp, new_lp) in enumerate(zip(response.log_probs, new_log_probs)):
        if random() > min(1, lenience * exp(new_lp - old_lp)):
            # Reject at position i; continue generation from here
            break
```

### Use Case 3: PPO Reference Log-Prob Computation

```python
# Compute log_prob under reference model (for KL penalty)
ref_log_probs = sglang.batch_score(
    prompts=prompts,
    responses=responses,
    model="reference"  # separate model instance
)
kl_penalty = actor_log_probs - ref_log_probs
```

## Next Steps

1. **RFC discussion**: Post on SGLang GitHub Discussions
2. **Prototype**: Fork SGLang, implement Phase 1 (scoring as prefill)
3. **Benchmark**: Compare throughput vs. existing compute_log_prob()
4. **PR**: Submit to SGLang main, reference #24119
