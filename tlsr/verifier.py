"""Turn-level verification logic."""
import math
import time
from typing import List, Callable, Tuple
from dataclasses import dataclass

from tlsr.types import Turn, CachedTrajectory, Verdict, VerificationResult


@dataclass
class VerifierConfig:
    lenience: float = 1.2
    min_ratio: float = 0.5
    max_ratio: float = 2.5
    max_accepted: int = 20


class TurnVerifier:
    def __init__(self, config: VerifierConfig = None):
        self.config = config or VerifierConfig()

    def verify(
        self,
        cached: CachedTrajectory,
        score_fn: Callable[[List[int], List[int]], List[float]],
    ) -> VerificationResult:
        start = time.time()
        context = list(cached.prompt_ids)
        accepted = []
        verdicts = []
        ratios = []

        for turn in cached.turns:
            if len(accepted) >= self.config.max_accepted:
                break

            new_lps = score_fn(context, turn.action_ids)
            ratio = self._ratio(turn.action_log_probs, new_lps)
            ratios.append(ratio)

            if self.config.min_ratio <= ratio <= self.config.max_ratio:
                verdicts.append(Verdict.ACCEPTED)
                accepted.append(turn)
                context.extend(turn.action_ids)
                context.extend(turn.env_response_ids)
            else:
                verdicts.append(Verdict.REJECTED)
                break

        elapsed = (time.time() - start) * 1000
        return VerificationResult(
            verdicts=verdicts,
            first_rejection=len(accepted),
            accepted_turns=accepted,
            mean_ratios=ratios,
            time_ms=elapsed,
        )

    def _ratio(self, old: List[float], new: List[float]) -> float:
        n = min(len(old), len(new))
        if n == 0:
            return 1.0
        s = sum(new[i] - old[i] for i in range(n))
        mean_log_ratio = max(-20.0, min(20.0, s / n))
        return math.exp(mean_log_ratio) * self.config.lenience
