"""
tlsr - Turn-Level Speculative Rollout Library
=============================================

A framework-agnostic Python library for accelerating multi-turn agentic RL training.
Works with any RL framework that provides:
1. A scoring function (context → logprobs for given tokens)
2. A generation function (context → new tokens + logprobs)
3. An environment function (action → observation)

Installation: pip install tlsr (future)
Usage: See examples at bottom of file.

License: Apache 2.0
"""

__version__ = "0.1.0"

import math
import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Callable, Any, Protocol
from enum import Enum


# ============================================================
# Protocols (interface contracts for framework integration)
# ============================================================

class ScoringFunction(Protocol):
    """Any function that computes log-probs for given tokens."""
    def __call__(self, context_ids: List[int], token_ids: List[int]) -> List[float]:
        """Returns per-token log P(token_i | context + tokens_0..i-1)."""
        ...


class GenerationFunction(Protocol):
    """Any function that generates tokens autoregressively."""
    def __call__(self, context_ids: List[int], max_tokens: int) -> Dict[str, Any]:
        """Returns {"token_ids": [...], "log_probs": [...], "text": "..."}."""
        ...


class EnvironmentFunction(Protocol):
    """Any function that executes an action in the environment."""
    def __call__(self, action_text: str) -> Dict[str, Any]:
        """Returns {"token_ids": [...], "text": "...", "done": bool, "reward": float}."""
        ...


# ============================================================
# Data Structures
# ============================================================

class Verdict(Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    SKIPPED = "skipped"


@dataclass
class Turn:
    """One turn of agent-environment interaction."""
    index: int
    action_ids: List[int]
    action_log_probs: List[float]
    env_response_ids: List[int]
    tool_type: str = ""
    deterministic: bool = True

    @property
    def total_tokens(self) -> int:
        return len(self.action_ids) + len(self.env_response_ids)


@dataclass
class CachedTrajectory:
    """A complete cached trajectory with metadata."""
    prompt_ids: List[int]
    turns: List[Turn]
    reward: float
    epoch: int
    timestamp: float = field(default_factory=time.time)


@dataclass
class VerificationResult:
    """Result of verifying a cached trajectory."""
    verdicts: List[Verdict]
    first_rejection: int  # index of first rejected turn (len(turns) if all accepted)
    accepted_turns: List[Turn]
    mean_ratios: List[float]  # geometric mean ratio per turn
    verification_time_ms: float


@dataclass 
class TLSRStats:
    """Accumulated statistics for monitoring."""
    total_prompts: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    total_turns_verified: int = 0
    turns_accepted: int = 0
    turns_rejected: int = 0
    total_gen_time_saved_ms: float = 0
    total_env_time_saved_ms: float = 0
    total_verify_time_ms: float = 0

    @property
    def accept_rate(self) -> float:
        if self.total_turns_verified == 0:
            return 0.0
        return self.turns_accepted / self.total_turns_verified

    @property
    def estimated_speedup(self) -> float:
        total_saved = self.total_gen_time_saved_ms + self.total_env_time_saved_ms
        if total_saved == 0:
            return 1.0
        non_cached_time = total_saved  # proxy: assume equal time would have been spent
        original = non_cached_time + total_saved
        actual = non_cached_time + self.total_verify_time_ms
        return original / max(actual, 1.0)

    def summary(self) -> str:
        return (
            f"TLSR Stats: {self.total_prompts} prompts, "
            f"{self.accept_rate:.1%} accept rate, "
            f"~{self.estimated_speedup:.1f}x effective speedup"
        )


# ============================================================
# Configuration
# ============================================================

@dataclass
class TLSRConfig:
    """Configuration for TLSR behavior."""
    enabled: bool = True
    lenience: float = 1.2
    min_ratio: float = 0.5
    max_ratio: float = 2.5
    max_accepted_turns: int = 20
    cache_max_entries: int = 10000
    adaptive_lenience: bool = True
    auto_disable_threshold: int = 10  # disable after N consecutive all-rejects
    deterministic_tools: List[str] = field(default_factory=lambda: [
        "bash", "cat", "ls", "grep", "find", "sed", "awk",
        "git_diff", "git_status", "file_read", "file_write",
        "python_deterministic", "rg", "head", "tail", "wc",
    ])
    avg_gen_time_ms: float = 800.0  # for stats estimation
    avg_env_time_ms: float = 150.0


# ============================================================
# Core Engine
# ============================================================

class TLSREngine:
    """
    Main TLSR engine. Framework-agnostic.
    
    Usage:
        engine = TLSREngine(config)
        result = engine.rollout(prompt_ids, score_fn, generate_fn, env_fn)
    """

    def __init__(self, config: TLSRConfig = None):
        self.config = config or TLSRConfig()
        self.cache = _LRUCache(self.config.cache_max_entries)
        self.stats = TLSRStats()
        self._consecutive_all_rejects = 0
        self._disabled = False

    def rollout(
        self,
        prompt_ids: List[int],
        score_fn: ScoringFunction,
        generate_fn: GenerationFunction,
        env_fn: EnvironmentFunction,
        max_turns: int = 30,
        epoch: int = 0,
    ) -> Dict[str, Any]:
        """
        Execute one episode with TLSR optimization.
        
        This is the main entry point. It:
        1. Checks cache for this prompt
        2. Verifies cached turns if available
        3. Generates fresh turns from rejection point
        4. Caches the result for next epoch
        
        Returns dict compatible with standard RL training pipelines.
        """
        self.stats.total_prompts += 1

        if not self.config.enabled or self._disabled:
            return self._fresh_rollout(prompt_ids, generate_fn, env_fn, max_turns, epoch)

        # Check cache
        key = self._hash(prompt_ids)
        cached = self.cache.get(key)

        if cached is None:
            self.stats.cache_misses += 1
            result = self._fresh_rollout(prompt_ids, generate_fn, env_fn, max_turns, epoch)
            self.cache.put(key, CachedTrajectory(
                prompt_ids=prompt_ids,
                turns=result["turns"],
                reward=result["reward"],
                epoch=epoch,
            ))
            return result

        # Verify cached trajectory
        self.stats.cache_hits += 1
        verification = self._verify(cached, prompt_ids, score_fn)

        # Auto-disable check
        if verification.first_rejection == 0:
            self._consecutive_all_rejects += 1
            if self._consecutive_all_rejects >= self.config.auto_disable_threshold:
                self._disabled = True
        else:
            self._consecutive_all_rejects = 0

        # Build result from accepted + fresh
        context = list(prompt_ids)
        all_turns = []

        for turn in verification.accepted_turns:
            context.extend(turn.action_ids)
            context.extend(turn.env_response_ids)
            all_turns.append(turn)

        # Generate remaining
        for _ in range(verification.first_rejection, max_turns):
            gen_result = generate_fn(context, self.config.avg_gen_time_ms)
            if gen_result is None or gen_result.get("done", False):
                break

            action_ids = gen_result["token_ids"]
            action_lps = gen_result["log_probs"]
            action_text = gen_result.get("text", "")

            env_result = env_fn(action_text)
            if env_result is None:
                break

            turn = Turn(
                index=len(all_turns),
                action_ids=action_ids,
                action_log_probs=action_lps,
                env_response_ids=env_result["token_ids"],
                tool_type=env_result.get("tool_type", ""),
                deterministic=env_result.get("tool_type", "") in self.config.deterministic_tools,
            )
            all_turns.append(turn)
            context.extend(action_ids)
            context.extend(env_result["token_ids"])

            if env_result.get("done", False):
                break

        reward = env_result.get("reward", 0.0) if env_result else 0.0

        # Update cache
        self.cache.put(key, CachedTrajectory(
            prompt_ids=prompt_ids, turns=all_turns, reward=reward, epoch=epoch
        ))

        return {
            "prompt_ids": prompt_ids,
            "turns": all_turns,
            "reward": reward,
            "all_token_ids": context,
            "tlsr": {
                "accepted": len(verification.accepted_turns),
                "total": len(all_turns),
                "first_rejection": verification.first_rejection,
                "verify_time_ms": verification.verification_time_ms,
            },
        }

    def _verify(
        self, cached: CachedTrajectory, prompt_ids: List[int], score_fn: ScoringFunction
    ) -> VerificationResult:
        """Verify cached turns sequentially."""
        start = time.time()
        context = list(prompt_ids)
        accepted = []
        verdicts = []
        ratios = []

        for turn in cached.turns:
            if len(accepted) >= self.config.max_accepted_turns:
                break

            self.stats.total_turns_verified += 1
            new_lps = score_fn(context, turn.action_ids)
            ratio = self._compute_ratio(turn.action_log_probs, new_lps)
            ratios.append(ratio)

            if self.config.min_ratio <= ratio <= self.config.max_ratio:
                verdicts.append(Verdict.ACCEPTED)
                accepted.append(turn)
                self.stats.turns_accepted += 1
                self.stats.total_gen_time_saved_ms += self.config.avg_gen_time_ms
                if turn.deterministic:
                    self.stats.total_env_time_saved_ms += self.config.avg_env_time_ms
                context.extend(turn.action_ids)
                context.extend(turn.env_response_ids)
            else:
                verdicts.append(Verdict.REJECTED)
                self.stats.turns_rejected += 1
                break

        elapsed = (time.time() - start) * 1000
        self.stats.total_verify_time_ms += elapsed

        return VerificationResult(
            verdicts=verdicts,
            first_rejection=len(accepted),
            accepted_turns=accepted,
            mean_ratios=ratios,
            verification_time_ms=elapsed,
        )

    def _compute_ratio(self, old_lps: List[float], new_lps: List[float]) -> float:
        """Geometric mean IS ratio with lenience."""
        n = min(len(old_lps), len(new_lps))
        if n == 0:
            return 1.0
        total = sum(new_lps[i] - old_lps[i] for i in range(n))
        return math.exp(total / n) * self.config.lenience

    def _fresh_rollout(self, prompt_ids, generate_fn, env_fn, max_turns, epoch):
        """Standard rollout without TLSR (fallback)."""
        context = list(prompt_ids)
        turns = []
        reward = 0.0

        for _ in range(max_turns):
            gen_result = generate_fn(context, 512)
            if gen_result is None or gen_result.get("done", False):
                break
            env_result = env_fn(gen_result.get("text", ""))
            if env_result is None:
                break
            turn = Turn(
                index=len(turns),
                action_ids=gen_result["token_ids"],
                action_log_probs=gen_result["log_probs"],
                env_response_ids=env_result["token_ids"],
            )
            turns.append(turn)
            context.extend(turn.action_ids)
            context.extend(turn.env_response_ids)
            if env_result.get("done", False):
                reward = env_result.get("reward", 0.0)
                break

        return {"prompt_ids": prompt_ids, "turns": turns, "reward": reward,
                "all_token_ids": context, "tlsr": {"accepted": 0, "total": len(turns)}}

    def _hash(self, ids: List[int]) -> str:
        return hashlib.md5(str(ids[:50]).encode()).hexdigest()

    def reset_stats(self):
        self.stats = TLSRStats()

    def enable(self):
        self._disabled = False
        self._consecutive_all_rejects = 0

    def get_stats(self) -> TLSRStats:
        return self.stats


# ============================================================
# LRU Cache (internal)
# ============================================================

class _LRUCache:
    def __init__(self, max_size: int):
        self._cache = OrderedDict()
        self._max = max_size

    def get(self, key: str) -> Optional[CachedTrajectory]:
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        return None

    def put(self, key: str, value: CachedTrajectory):
        if key in self._cache:
            self._cache.move_to_end(key)
        self._cache[key] = value
        while len(self._cache) > self._max:
            self._cache.popitem(last=False)

    def clear(self):
        self._cache.clear()

    def __len__(self):
        return len(self._cache)


# ============================================================
# Convenience: Framework Adapters
# ============================================================

def adapt_sglang(sglang_url: str) -> ScoringFunction:
    """Create a scoring function from SGLang server URL."""
    import requests
    def score(context_ids, token_ids):
        resp = requests.post(f"{sglang_url}/v1/score", json={
            "prompt_token_ids": context_ids,
            "response_token_ids": token_ids,
        })
        return resp.json()["log_probs"]
    return score


def adapt_transformers(model, tokenizer) -> ScoringFunction:
    """Create a scoring function from HuggingFace model."""
    import torch
    def score(context_ids, token_ids):
        input_ids = torch.tensor([context_ids + token_ids], device=model.device)
        with torch.no_grad():
            logits = model(input_ids).logits[0]
        start = len(context_ids) - 1
        end = start + len(token_ids)
        lps = torch.log_softmax(logits[start:end].float(), dim=-1)
        return [lps[i, token_ids[i]].item() for i in range(len(token_ids))]
    return score


# ============================================================
# Example Usage
# ============================================================

"""
# Example 1: With HuggingFace transformers
from tlsr import TLSREngine, TLSRConfig, adapt_transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
score_fn = adapt_transformers(model, tokenizer)

engine = TLSREngine(TLSRConfig(lenience=1.2))

for epoch in range(20):
    for prompt in prompts:
        result = engine.rollout(
            prompt_ids=tokenizer.encode(prompt),
            score_fn=score_fn,
            generate_fn=my_generate,
            env_fn=my_env,
            epoch=epoch,
        )
        train(result)
    
    print(engine.get_stats().summary())


# Example 2: With SGLang server
from tlsr import TLSREngine, adapt_sglang

score_fn = adapt_sglang("http://localhost:30000")
engine = TLSREngine()
# ... same pattern as above
"""
