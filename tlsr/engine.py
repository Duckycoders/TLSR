"""Main TLSR engine combining cache + verifier."""
from dataclasses import dataclass, field
from typing import List, Callable, Dict, Any, Optional

from tlsr.types import Turn, CachedTrajectory
from tlsr.cache import TrajectoryCache
from tlsr.verifier import TurnVerifier, VerifierConfig


@dataclass
class TLSRConfig:
    enabled: bool = True
    lenience: float = 1.2
    min_ratio: float = 0.5
    max_ratio: float = 2.5
    max_accepted_turns: int = 20
    cache_max_entries: int = 10000
    auto_disable_after: int = 10
    deterministic_tools: List[str] = field(default_factory=lambda: [
        "bash", "cat", "ls", "grep", "find", "sed", "rg",
        "git_diff", "git_status", "file_read", "file_write",
    ])


@dataclass
class TLSRStats:
    prompts: int = 0
    hits: int = 0
    misses: int = 0
    turns_verified: int = 0
    turns_accepted: int = 0
    turns_rejected: int = 0

    @property
    def accept_rate(self) -> float:
        return self.turns_accepted / max(self.turns_verified, 1)

    def __str__(self):
        return f"TLSR[prompts={self.prompts}, accept={self.accept_rate:.0%}]"


class TLSREngine:
    def __init__(self, config: TLSRConfig = None):
        self.config = config or TLSRConfig()
        self.cache = TrajectoryCache(self.config.cache_max_entries)
        self.verifier = TurnVerifier(VerifierConfig(
            lenience=self.config.lenience,
            min_ratio=self.config.min_ratio,
            max_ratio=self.config.max_ratio,
            max_accepted=self.config.max_accepted_turns,
        ))
        self.stats = TLSRStats()
        self._consec_rejects = 0
        self._active = True

    def rollout(
        self,
        prompt_ids: List[int],
        score_fn: Callable,
        generate_fn: Callable,
        env_fn: Callable,
        max_turns: int = 30,
        epoch: int = 0,
    ) -> Dict[str, Any]:
        self.stats.prompts += 1

        if not self.config.enabled or not self._active:
            return self._fresh(prompt_ids, generate_fn, env_fn, max_turns, epoch)

        cached = self.cache.get(prompt_ids)
        if cached is None:
            self.stats.misses += 1
            result = self._fresh(prompt_ids, generate_fn, env_fn, max_turns, epoch)
            self._store(prompt_ids, result, epoch)
            return result

        self.stats.hits += 1
        vr = self.verifier.verify(cached, score_fn)
        self.stats.turns_verified += len(vr.verdicts)
        self.stats.turns_accepted += vr.first_rejection
        self.stats.turns_rejected += len(vr.verdicts) - vr.first_rejection

        if vr.first_rejection == 0:
            self._consec_rejects += 1
            if self._consec_rejects >= self.config.auto_disable_after:
                self._active = False
        else:
            self._consec_rejects = 0

        context = list(prompt_ids)
        turns = []
        for t in vr.accepted_turns:
            context.extend(t.action_ids)
            context.extend(t.env_response_ids)
            turns.append(t)

        reward = 0.0
        for _ in range(vr.first_rejection, max_turns):
            gr = generate_fn(context)
            if gr is None or gr.get("done"):
                break
            er = env_fn(gr.get("text", ""))
            if er is None:
                break
            turn = Turn(
                index=len(turns),
                action_ids=gr["token_ids"],
                action_log_probs=gr["log_probs"],
                env_response_ids=er["token_ids"],
                tool_type=er.get("tool_type", ""),
            )
            turns.append(turn)
            context.extend(turn.action_ids)
            context.extend(turn.env_response_ids)
            if er.get("done"):
                reward = er.get("reward", 0.0)
                break

        self._store(prompt_ids, {"turns": turns, "reward": reward}, epoch)
        return {
            "prompt_ids": prompt_ids,
            "turns": turns,
            "reward": reward,
            "context": context,
            "tlsr_accepted": vr.first_rejection,
        }

    def _fresh(self, prompt_ids, generate_fn, env_fn, max_turns, epoch):
        context = list(prompt_ids)
        turns = []
        reward = 0.0
        for _ in range(max_turns):
            gr = generate_fn(context)
            if gr is None or gr.get("done"):
                break
            er = env_fn(gr.get("text", ""))
            if er is None:
                break
            turn = Turn(len(turns), gr["token_ids"], gr["log_probs"], er["token_ids"])
            turns.append(turn)
            context.extend(turn.action_ids)
            context.extend(turn.env_response_ids)
            if er.get("done"):
                reward = er.get("reward", 0.0)
                break
        return {"prompt_ids": prompt_ids, "turns": turns, "reward": reward,
                "context": context, "tlsr_accepted": 0}

    def _store(self, prompt_ids, result, epoch):
        self.cache.put(prompt_ids, CachedTrajectory(
            prompt_ids=prompt_ids,
            turns=result["turns"],
            reward=result["reward"],
            epoch=epoch,
        ))

    def enable(self):
        self._active = True
        self._consec_rejects = 0
