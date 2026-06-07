"""tlsr - Turn-Level Speculative Rollout for Agentic RL"""
from tlsr.engine import TLSREngine, TLSRConfig, TLSRStats
from tlsr.cache import TrajectoryCache
from tlsr.verifier import TurnVerifier, Verdict, VerificationResult
from tlsr.types import Turn, CachedTrajectory

__version__ = "0.1.0"
__all__ = [
    "TLSREngine", "TLSRConfig", "TLSRStats",
    "TrajectoryCache", "TurnVerifier", "Verdict", "VerificationResult",
    "Turn", "CachedTrajectory",
]
