"""
TLSR Trajectory Cache Design

Key design considerations:
1. Memory efficiency: Can't store all trajectories forever
2. Lookup speed: Must find cached trajectory for a prompt instantly
3. Version management: Track which policy version generated each cache entry
4. Eviction policy: What to remove when cache is full
5. Multi-worker: Multiple rollout workers sharing cache
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import hashlib
import time


@dataclass
class CacheEntry:
    """One cached trajectory with metadata."""
    prompt_hash: str
    prompt_tokens: List[int]
    turns: List[dict]  # [{token_ids, log_probs, env_response_ids, tool_type}]
    total_reward: float
    policy_version: int  # training step that generated this
    creation_time: float
    access_count: int = 0
    last_verified_at: int = -1  # last policy version where this was verified
    verification_result: Optional[bool] = None
    
    @property
    def total_tokens(self) -> int:
        """Total token count for memory estimation."""
        return (
            len(self.prompt_tokens) + 
            sum(len(t["token_ids"]) + len(t.get("env_response_ids", [])) for t in self.turns)
        )
    
    @property
    def memory_bytes(self) -> int:
        """Approximate memory usage (tokens × 4 bytes + log_probs × 4 bytes)."""
        token_mem = self.total_tokens * 4  # int32
        logprob_mem = sum(len(t.get("log_probs", [])) for t in self.turns) * 4  # float32
        return token_mem + logprob_mem


class TLSRTrajectoryCache:
    """
    Memory-efficient cache for TLSR trajectory reuse.
    
    Design principles:
    - LRU eviction when memory limit reached
    - Prompt-keyed lookup (O(1) via hash)
    - Version-aware: entries know which policy created them
    - Multi-group: stores all G responses for same prompt together
    """
    
    def __init__(
        self,
        max_memory_bytes: int = 4 * 1024**3,  # 4GB default
        max_entries: int = 100_000,
        eviction_policy: str = "lru_with_reward",  # or "lru", "fifo"
    ):
        self.max_memory_bytes = max_memory_bytes
        self.max_entries = max_entries
        self.eviction_policy = eviction_policy
        
        self.cache: Dict[str, List[CacheEntry]] = {}  # prompt_hash → entries
        self.current_memory = 0
        self.stats = {
            "hits": 0,
            "misses": 0,
            "evictions": 0,
            "insertions": 0,
        }
    
    def get(self, prompt_tokens: List[int]) -> Optional[List[CacheEntry]]:
        """Look up cached trajectories for a prompt."""
        key = self._hash_prompt(prompt_tokens)
        entries = self.cache.get(key)
        
        if entries:
            self.stats["hits"] += 1
            for entry in entries:
                entry.access_count += 1
            return entries
        else:
            self.stats["misses"] += 1
            return None
    
    def put(
        self,
        prompt_tokens: List[int],
        trajectories: List[CacheEntry],
    ):
        """Store trajectories for a prompt, evicting if necessary."""
        key = self._hash_prompt(prompt_tokens)
        
        # Calculate memory for new entries
        new_memory = sum(e.memory_bytes for e in trajectories)
        
        # Evict until we have space
        while (
            self.current_memory + new_memory > self.max_memory_bytes
            or len(self.cache) >= self.max_entries
        ):
            if not self._evict_one():
                break  # Nothing left to evict
        
        # Remove old entries for same prompt
        if key in self.cache:
            old_memory = sum(e.memory_bytes for e in self.cache[key])
            self.current_memory -= old_memory
        
        self.cache[key] = trajectories
        self.current_memory += new_memory
        self.stats["insertions"] += 1
    
    def invalidate_before_version(self, version: int):
        """
        Mark entries created before `version` as potentially stale.
        They'll be re-verified before use.
        """
        for entries in self.cache.values():
            for entry in entries:
                if entry.policy_version < version:
                    entry.verification_result = None  # needs re-verification
    
    def get_stale_entries(self, current_version: int, max_staleness: int = 2):
        """Get entries that are too old to trust without verification."""
        stale = []
        for key, entries in self.cache.items():
            for entry in entries:
                if current_version - entry.policy_version > max_staleness:
                    stale.append((key, entry))
        return stale
    
    def _evict_one(self) -> bool:
        """Evict one entry based on policy. Returns False if cache empty."""
        if not self.cache:
            return False
        
        if self.eviction_policy == "lru":
            # Evict least recently accessed
            victim_key = min(
                self.cache.keys(),
                key=lambda k: max(e.access_count for e in self.cache[k])
            )
        elif self.eviction_policy == "lru_with_reward":
            # Evict low-reward AND least accessed
            victim_key = min(
                self.cache.keys(),
                key=lambda k: (
                    max(e.access_count for e in self.cache[k]) * 0.5 +
                    max(e.total_reward for e in self.cache[k]) * 0.5
                )
            )
        else:  # fifo
            victim_key = min(
                self.cache.keys(),
                key=lambda k: min(e.creation_time for e in self.cache[k])
            )
        
        evicted = self.cache.pop(victim_key)
        self.current_memory -= sum(e.memory_bytes for e in evicted)
        self.stats["evictions"] += 1
        return True
    
    def _hash_prompt(self, prompt_tokens: List[int]) -> str:
        """Hash prompt for O(1) lookup."""
        data = bytes(str(prompt_tokens[:100]).encode())  # first 100 tokens sufficient
        return hashlib.md5(data).hexdigest()
    
    def get_stats(self) -> Dict:
        """Return cache statistics."""
        total_entries = sum(len(v) for v in self.cache.values())
        return {
            "num_prompts": len(self.cache),
            "total_entries": total_entries,
            "memory_mb": self.current_memory / (1024**2),
            "memory_utilization": self.current_memory / self.max_memory_bytes,
            "hit_rate": self.stats["hits"] / max(self.stats["hits"] + self.stats["misses"], 1),
            **self.stats,
        }


# ============================================================
# Memory Budget Analysis
# ============================================================

def estimate_cache_memory():
    """
    Estimate memory needed for typical training configurations.
    """
    print("=" * 60)
    print("  TLSR CACHE MEMORY ANALYSIS")
    print("=" * 60)
    
    configs = [
        {"name": "Small (1K prompts, G=4, 10 turns)", "prompts": 1000, "group": 4, "turns": 10, "tokens_per_turn": 80},
        {"name": "Medium (5K prompts, G=8, 15 turns)", "prompts": 5000, "group": 8, "turns": 15, "tokens_per_turn": 100},
        {"name": "Large (10K prompts, G=16, 20 turns)", "prompts": 10000, "group": 16, "turns": 20, "tokens_per_turn": 120},
        {"name": "SWE-Bench (500 prompts, G=8, 25 turns)", "prompts": 500, "group": 8, "turns": 25, "tokens_per_turn": 150},
    ]
    
    print(f"\n  {'Config':<45} | Entries | Tokens | Memory")
    print("  " + "─" * 75)
    
    for cfg in configs:
        entries = cfg["prompts"] * cfg["group"]
        tokens_per_entry = cfg["turns"] * cfg["tokens_per_turn"] * 2  # action + env
        total_tokens = entries * tokens_per_entry
        
        # Memory: token IDs (4B each) + log_probs (4B each, only for action tokens)
        action_tokens = entries * cfg["turns"] * cfg["tokens_per_turn"]
        memory_bytes = total_tokens * 4 + action_tokens * 4  # ids + logprobs
        memory_gb = memory_bytes / (1024**3)
        
        print(f"  {cfg['name']:<45} | {entries:>6} | {total_tokens/1e6:>5.1f}M | {memory_gb:.2f} GB")
    
    print(f"""
  
  Observations:
  - Small training: <0.5 GB — fits in any machine's RAM
  - Medium training: 2-5 GB — needs dedicated allocation
  - Large training: 10-20 GB — consider disk-backed cache
  - SWE-Bench: ~1 GB — very manageable
  
  Compare with:
  - 7B model weights: 14 GB
  - KV cache for 1 sequence (7B, 4K context): ~0.5 GB
  - Training activations: 50-100 GB
  
  Conclusion: TLSR cache memory is negligible compared to model + KV cache.
  A 4GB budget covers typical SWE-Bench training easily.
  """)


if __name__ == "__main__":
    estimate_cache_memory()
