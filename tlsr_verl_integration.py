"""
TLSR Integration Design for VeRL Agent Loop

This file outlines how Turn-Level Speculative Rollout would integrate
with VeRL's existing agent-loop architecture.

VeRL's current agent loop (from verl docs):
  1. Send prompt to SGLang server
  2. Get model response (generation)
  3. Execute tool call in environment
  4. Append env response to context
  5. Repeat 2-4 until done
  6. Compute reward
  7. Send trajectory to trainer

TLSR-enhanced loop:
  1. Check trajectory cache for this prompt
  2. If cache hit: run turn-by-turn verification
  3. For accepted turns: skip generation + env execution
  4. For first rejected turn: resume normal generation
  5. Continue normal agent loop from rejection point
  6. Cache the new trajectory for next epoch
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict, Any
from enum import Enum
import time


@dataclass
class CachedTurn:
    """A cached turn from a previous epoch's trajectory."""
    turn_index: int
    action_token_ids: List[int]
    action_log_probs: List[float]  # per-token log P under π_old
    env_response_token_ids: List[int]
    tool_type: str
    tool_args: str
    env_deterministic: bool  # whether this tool call is deterministic


@dataclass
class CachedTrajectory:
    """A complete cached trajectory from a previous epoch."""
    prompt_token_ids: List[int]
    turns: List[CachedTurn]
    total_reward: float
    epoch: int
    policy_version: int  # which training step produced this


class TLSRVerdict(Enum):
    ACCEPT = "accept"
    REJECT = "reject"
    SKIP = "skip"  # pre-filtered, no verification needed


class TLSRConfig:
    """Configuration for TLSR in VeRL agent loop."""
    
    def __init__(
        self,
        enabled: bool = True,
        lenience_factor: float = 1.2,
        quick_check_tokens: int = 5,  # only verify first N tokens
        max_accepted_turns: int = 20,  # re-verify after this many
        min_epoch_gap: int = 1,        # minimum epoch gap for cache
        env_deterministic_tools: set = None,  # tools we trust are deterministic
        sparse_skip_threshold: float = 0.005,  # skip if weight change < this
    ):
        self.enabled = enabled
        self.lenience_factor = lenience_factor
        self.quick_check_tokens = quick_check_tokens
        self.max_accepted_turns = max_accepted_turns
        self.min_epoch_gap = min_epoch_gap
        self.env_deterministic_tools = env_deterministic_tools or {
            "bash_read", "cat", "ls", "find", "grep",
            "file_write", "file_read", "git_diff", "git_status",
            "python_deterministic",
        }
        self.sparse_skip_threshold = sparse_skip_threshold


class TLSRAgentLoop:
    """
    Enhanced VeRL agent loop with TLSR.
    
    Integrates with VeRL's existing SGLangRollout worker.
    Requires: SGLang batch scoring endpoint (RFC proposed above).
    """
    
    def __init__(self, config: TLSRConfig, sglang_client, env_client):
        self.config = config
        self.sglang = sglang_client    # SGLang inference server
        self.env = env_client          # Environment sandbox
        self.trajectory_cache: Dict[str, CachedTrajectory] = {}
        self.stats = {
            "total_prompts": 0,
            "cache_hits": 0,
            "turns_verified": 0,
            "turns_accepted": 0,
            "turns_rejected": 0,
            "env_calls_saved": 0,
            "generation_calls_saved": 0,
        }
    
    async def run_episode(
        self,
        prompt_tokens: List[int],
        max_turns: int = 30,
        current_epoch: int = 0,
    ) -> Dict[str, Any]:
        """
        Run one agent episode with TLSR optimization.
        
        Returns trajectory data compatible with VeRL's trainer.
        """
        self.stats["total_prompts"] += 1
        prompt_key = str(hash(tuple(prompt_tokens)))
        
        # Phase 1: Check cache and attempt speculative verification
        cached = self.trajectory_cache.get(prompt_key)
        
        if cached and self.config.enabled:
            # Attempt turn-by-turn verification
            accepted_turns, rejection_point = await self._verify_cached(
                cached, current_epoch
            )
            self.stats["cache_hits"] += 1
        else:
            accepted_turns = []
            rejection_point = 0
        
        # Phase 2: Build context from accepted turns
        context_tokens = list(prompt_tokens)
        trajectory_turns = []
        
        for turn in accepted_turns:
            context_tokens.extend(turn.action_token_ids)
            context_tokens.extend(turn.env_response_token_ids)
            trajectory_turns.append(turn)
        
        # Phase 3: Continue generation from rejection point
        for turn_idx in range(rejection_point, max_turns):
            # Normal VeRL agent loop: generate → execute → append
            action_result = await self.sglang.generate(
                context_tokens,
                max_new_tokens=512,
                return_log_probs=True,
            )
            
            action_tokens = action_result["token_ids"]
            action_log_probs = action_result["log_probs"]
            
            # Parse tool call from generated tokens
            tool_type, tool_args = self._parse_tool_call(action_tokens)
            
            if tool_type is None:
                # Model generated end-of-episode
                break
            
            # Execute environment
            env_result = await self.env.execute(tool_type, tool_args)
            env_tokens = env_result["token_ids"]
            
            # Record turn
            new_turn = CachedTurn(
                turn_index=turn_idx,
                action_token_ids=action_tokens,
                action_log_probs=action_log_probs,
                env_response_token_ids=env_tokens,
                tool_type=tool_type,
                tool_args=tool_args,
                env_deterministic=tool_type in self.config.env_deterministic_tools,
            )
            trajectory_turns.append(new_turn)
            
            # Update context
            context_tokens.extend(action_tokens)
            context_tokens.extend(env_tokens)
        
        # Phase 4: Compute reward
        reward = await self._compute_reward(prompt_tokens, trajectory_turns)
        
        # Phase 5: Cache for next epoch
        new_cached = CachedTrajectory(
            prompt_token_ids=prompt_tokens,
            turns=trajectory_turns,
            total_reward=reward,
            epoch=current_epoch,
            policy_version=current_epoch,
        )
        self.trajectory_cache[prompt_key] = new_cached
        
        # Return in VeRL-compatible format
        return {
            "prompt_ids": prompt_tokens,
            "response_ids": self._flatten_turns(trajectory_turns),
            "log_probs": self._flatten_log_probs(trajectory_turns),
            "reward": reward,
            "turns": trajectory_turns,
            "tlsr_stats": {
                "accepted_turns": len(accepted_turns),
                "total_turns": len(trajectory_turns),
                "rejection_point": rejection_point,
            },
        }
    
    async def _verify_cached(
        self, cached: CachedTrajectory, current_epoch: int
    ) -> Tuple[List[CachedTurn], int]:
        """
        Verify cached trajectory turn-by-turn.
        Uses quick-check (first N tokens) for efficiency.
        
        Returns (list of accepted turns, index of first rejection).
        """
        accepted = []
        context_tokens = list(cached.prompt_token_ids)
        
        for turn in cached.turns:
            self.stats["turns_verified"] += 1
            
            # Quick-check: verify only first few tokens
            check_len = min(
                self.config.quick_check_tokens,
                len(turn.action_token_ids)
            )
            
            # Call SGLang scoring endpoint
            # This is a single prefill pass for check_len tokens — very fast
            new_log_probs = await self.sglang.score(
                context_tokens,
                turn.action_token_ids[:check_len],
            )
            
            # Acceptance criterion: geometric mean IS ratio
            old_lp = turn.action_log_probs[:check_len]
            accepted_turn = self._check_acceptance(old_lp, new_log_probs)
            
            if accepted_turn:
                self.stats["turns_accepted"] += 1
                self.stats["generation_calls_saved"] += 1
                
                if turn.env_deterministic:
                    self.stats["env_calls_saved"] += 1
                
                accepted.append(turn)
                context_tokens.extend(turn.action_token_ids)
                context_tokens.extend(turn.env_response_token_ids)
                
                # Safety: don't accept too many turns without re-verification
                if len(accepted) >= self.config.max_accepted_turns:
                    break
            else:
                self.stats["turns_rejected"] += 1
                break
        
        return accepted, len(accepted)
    
    def _check_acceptance(
        self, old_log_probs: List[float], new_log_probs: List[float]
    ) -> bool:
        """Geometric mean IS ratio acceptance check."""
        if not old_log_probs:
            return True
        
        sum_log_ratio = sum(
            new_lp - old_lp
            for old_lp, new_lp in zip(old_log_probs, new_log_probs)
        )
        mean_log_ratio = sum_log_ratio / len(old_log_probs)
        
        import math
        geo_mean_ratio = math.exp(mean_log_ratio) * self.config.lenience_factor
        
        return 0.5 <= geo_mean_ratio <= 2.5
    
    def _parse_tool_call(self, tokens: List[int]) -> Tuple[Optional[str], str]:
        """Parse tool call from generated tokens. Placeholder."""
        return ("bash_read", "ls -la")  # Simplified
    
    async def _compute_reward(self, prompt, turns) -> float:
        """Compute reward. Placeholder."""
        return 0.0
    
    def _flatten_turns(self, turns: List[CachedTurn]) -> List[int]:
        """Flatten turns into a single token sequence."""
        result = []
        for turn in turns:
            result.extend(turn.action_token_ids)
            result.extend(turn.env_response_token_ids)
        return result
    
    def _flatten_log_probs(self, turns: List[CachedTurn]) -> List[float]:
        """Flatten log probs (only for model-generated tokens)."""
        result = []
        for turn in turns:
            result.extend(turn.action_log_probs)
            # env tokens don't have log probs (response_mask = 0)
            result.extend([0.0] * len(turn.env_response_token_ids))
        return result
    
    def get_stats(self) -> Dict[str, Any]:
        """Return acceleration statistics."""
        total_turns = self.stats["turns_accepted"] + self.stats["turns_rejected"]
        if total_turns == 0:
            return {"message": "No turns processed yet"}
        
        accept_rate = self.stats["turns_accepted"] / total_turns
        
        # Estimate time savings
        avg_gen_ms = 800  # 80 tokens × 10ms/token
        avg_env_ms = 2000
        verify_ms = 5     # quick-check: 5 tokens prefill
        
        time_saved_gen = self.stats["generation_calls_saved"] * avg_gen_ms
        time_saved_env = self.stats["env_calls_saved"] * avg_env_ms
        time_spent_verify = self.stats["turns_verified"] * verify_ms
        
        net_savings = time_saved_gen + time_saved_env - time_spent_verify
        
        return {
            "total_prompts": self.stats["total_prompts"],
            "cache_hit_rate": f"{self.stats['cache_hits'] / max(self.stats['total_prompts'], 1):.1%}",
            "turn_accept_rate": f"{accept_rate:.1%}",
            "generation_calls_saved": self.stats["generation_calls_saved"],
            "env_calls_saved": self.stats["env_calls_saved"],
            "estimated_time_saved_ms": net_savings,
            "estimated_speedup": f"{(time_saved_gen + time_saved_env) / max(time_spent_verify + (total_turns - self.stats['turns_accepted']) * (avg_gen_ms + avg_env_ms), 1):.2f}x",
        }


# =============================================================================
# Integration points with VeRL
# =============================================================================

"""
Where TLSR hooks into VeRL's architecture:

1. verl/trainer/ppo/workers/rollout_worker.py
   - Replace standard rollout loop with TLSRAgentLoop
   - Cache management (LRU, size limits)
   
2. verl/trainer/ppo/workers/sglang_worker.py  
   - Add `score()` method that calls SGLang's batch scoring endpoint
   - Batch multiple scoring requests for efficiency
   
3. verl/trainer/ppo/ray_trainer.py
   - After weight update, broadcast "weight version" to rollout workers
   - Workers use version to decide cache validity

4. SGLang (new):
   - POST /v1/scoring endpoint
   - Batch prefill for multiple (context, response) pairs
   - Priority: lower than generation requests
   
Required SGLang change (minimal):
   - Add a code path that does forward pass without any decoding
   - Return logits at specified token positions
   - Reuse existing RadixAttention for prefix caching
   - This is literally "generation with max_new_tokens=0, return_logprobs=True"
"""
