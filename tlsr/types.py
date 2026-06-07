"""Core data types for TLSR."""
from dataclasses import dataclass, field
from typing import List
from enum import Enum
import time


class Verdict(Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"


@dataclass
class Turn:
    index: int
    action_ids: List[int]
    action_log_probs: List[float]
    env_response_ids: List[int]
    tool_type: str = ""
    deterministic: bool = True

    @property
    def num_action_tokens(self) -> int:
        return len(self.action_ids)


@dataclass
class CachedTrajectory:
    prompt_ids: List[int]
    turns: List[Turn]
    reward: float
    epoch: int
    timestamp: float = field(default_factory=time.time)


@dataclass
class VerificationResult:
    verdicts: List[Verdict]
    first_rejection: int
    accepted_turns: List[Turn]
    mean_ratios: List[float]
    time_ms: float
