"""
Turn-Level Speculative Rollout (TLSR) - Prototype Implementation

Core idea: In agentic RL, consecutive epochs produce similar multi-turn trajectories.
Instead of re-generating everything, verify at turn granularity and reuse accepted turns.
"""

import torch
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict
from enum import Enum


class TurnVerdict(Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    SKIPPED = "skipped"  # pre-filtered by sparse weight analysis


@dataclass
class AgentTurn:
    """A single turn in an agent trajectory: model generates action, env responds."""
    turn_index: int
    action_token_ids: List[int]        # model-generated tokens
    action_log_probs: List[float]      # log P(token | context, π_old)
    env_response_token_ids: List[int]  # environment response (deterministic given action)
    env_execution_time_ms: float       # how long env took to respond
    tool_type: Optional[str] = None    # e.g., "bash", "python", "browser"


@dataclass
class Trajectory:
    """A complete multi-turn trajectory from one epoch."""
    prompt_token_ids: List[int]
    turns: List[AgentTurn]
    total_reward: float
    epoch: int


@dataclass
class TLSRConfig:
    lenience_factor: float = 1.5          # acceptance lenience (like SPEC-RL's ℓ)
    min_accept_ratio: float = 0.3         # minimum π_new/π_old ratio to accept
    max_accept_ratio: float = 3.0         # maximum ratio (too high = something wrong)
    sparse_exposure_threshold: float = 0.1  # below this, skip verification entirely
    batch_verify: bool = True             # batch verify multiple trajectories
    env_deterministic: bool = True        # assume same action → same env response


class SparseWeightAnalyzer:
    """
    Analyzes which parameters changed between epochs.
    Determines if a trajectory needs verification based on its "exposure"
    to changed parameters.
    """

    def __init__(self, model_config: dict):
        self.num_layers = model_config.get("num_layers", 32)
        self.num_heads = model_config.get("num_heads", 32)
        self.changed_layers: set = set()
        self.changed_heads: set = set()
        self.change_fraction: float = 0.0

    def analyze_weight_diff(
        self,
        old_state_dict: Dict[str, torch.Tensor],
        new_state_dict: Dict[str, torch.Tensor],
    ) -> Dict[str, float]:
        """
        Compare two checkpoints. Identify which layers/heads changed.
        Returns per-layer change magnitude.
        """
        layer_changes = {}
        total_changed = 0
        total_params = 0

        for key in old_state_dict:
            if key not in new_state_dict:
                continue
            old_w = old_state_dict[key]
            new_w = new_state_dict[key]

            diff_mask = (old_w != new_w)
            n_changed = diff_mask.sum().item()
            n_total = old_w.numel()

            total_changed += n_changed
            total_params += n_total

            # Map parameter name to layer index
            layer_idx = self._extract_layer_index(key)
            if layer_idx is not None:
                if layer_idx not in layer_changes:
                    layer_changes[layer_idx] = 0.0
                layer_changes[layer_idx] += n_changed / max(n_total, 1)

                if n_changed > 0:
                    self.changed_layers.add(layer_idx)
                    if "self_attn" in key or "attention" in key:
                        head_idx = self._extract_head_index(key)
                        if head_idx is not None:
                            self.changed_heads.add((layer_idx, head_idx))

        self.change_fraction = total_changed / max(total_params, 1)
        return layer_changes

    def compute_trajectory_exposure(
        self, trajectory: Trajectory, attention_cache: Optional[dict] = None
    ) -> float:
        """
        Estimate how much a trajectory is "exposed" to changed parameters.
        
        Heuristic: If changes are mostly in MLP layers (not attention),
        then attention patterns don't change → trajectory is likely still valid.
        
        For a more precise estimate, use cached attention weights from the
        previous forward pass.
        """
        if not self.changed_layers:
            return 0.0

        # Simple heuristic: fraction of layers that changed × trajectory length factor
        layer_coverage = len(self.changed_layers) / self.num_layers

        # Longer trajectories are more likely affected (more layers activated)
        length_factor = min(len(trajectory.turns) / 10.0, 2.0)

        # Attention head changes are more impactful than MLP changes
        attn_factor = 1.0
        if self.changed_heads:
            attn_factor = 1.5 + len(self.changed_heads) / (self.num_layers * self.num_heads)

        exposure = layer_coverage * length_factor * attn_factor * self.change_fraction * 100
        return min(exposure, 1.0)

    def _extract_layer_index(self, param_name: str) -> Optional[int]:
        """Extract layer index from parameter name like 'model.layers.15.self_attn.q_proj.weight'"""
        parts = param_name.split(".")
        for i, part in enumerate(parts):
            if part == "layers" and i + 1 < len(parts):
                try:
                    return int(parts[i + 1])
                except ValueError:
                    pass
        return None

    def _extract_head_index(self, param_name: str) -> Optional[int]:
        """Rough extraction — in practice, need model-specific logic."""
        return None  # Simplified; real impl would analyze weight dimensions


class TurnLevelSpeculativeRollout:
    """
    Main TLSR engine. Given trajectories from epoch N and updated policy π_{N+1},
    determines which turns can be reused vs need re-generation.
    """

    def __init__(self, config: TLSRConfig):
        self.config = config
        self.sparse_analyzer = None
        self.stats = {
            "total_turns_evaluated": 0,
            "turns_accepted": 0,
            "turns_rejected": 0,
            "turns_skipped": 0,
            "env_calls_saved": 0,
            "tokens_saved": 0,
            "verification_time_ms": 0,
        }

    def set_sparse_analyzer(self, analyzer: SparseWeightAnalyzer):
        self.sparse_analyzer = analyzer

    def verify_trajectory(
        self,
        old_trajectory: Trajectory,
        compute_new_log_probs_fn,  # callable: (context_ids, action_ids) → log_probs
    ) -> Tuple[List[TurnVerdict], int]:
        """
        Verify a trajectory turn-by-turn.
        Returns (verdicts_per_turn, first_rejected_turn_index).
        
        After the first rejection, all subsequent turns are also rejected
        (because context changes → env response may change).
        """
        # Step 0: Sparse pre-filter
        if self.sparse_analyzer:
            exposure = self.sparse_analyzer.compute_trajectory_exposure(old_trajectory)
            if exposure < self.config.sparse_exposure_threshold:
                # Entire trajectory passes without verification
                n_turns = len(old_trajectory.turns)
                self.stats["turns_skipped"] += n_turns
                self.stats["total_turns_evaluated"] += n_turns
                self.stats["env_calls_saved"] += n_turns
                self.stats["tokens_saved"] += sum(
                    len(t.action_token_ids) for t in old_trajectory.turns
                )
                return [TurnVerdict.SKIPPED] * n_turns, n_turns

        # Step 1: Turn-by-turn verification
        verdicts = []
        context_ids = list(old_trajectory.prompt_token_ids)
        first_rejection = len(old_trajectory.turns)

        for turn in old_trajectory.turns:
            self.stats["total_turns_evaluated"] += 1

            # Compute new policy's log probs for this turn's action
            new_log_probs = compute_new_log_probs_fn(
                context_ids, turn.action_token_ids
            )

            # Acceptance criterion: token-level ratio check
            accepted = self._check_turn_acceptance(
                old_log_probs=turn.action_log_probs,
                new_log_probs=new_log_probs,
            )

            if accepted:
                verdicts.append(TurnVerdict.ACCEPTED)
                self.stats["turns_accepted"] += 1
                self.stats["env_calls_saved"] += 1
                self.stats["tokens_saved"] += len(turn.action_token_ids)

                # Extend context with accepted turn (action + env response)
                context_ids.extend(turn.action_token_ids)
                context_ids.extend(turn.env_response_token_ids)
            else:
                verdicts.append(TurnVerdict.REJECTED)
                self.stats["turns_rejected"] += 1
                first_rejection = turn.turn_index

                # All subsequent turns are invalid (context diverged)
                remaining = len(old_trajectory.turns) - turn.turn_index - 1
                verdicts.extend([TurnVerdict.REJECTED] * remaining)
                self.stats["turns_rejected"] += remaining
                self.stats["total_turns_evaluated"] += remaining
                break

        return verdicts, first_rejection

    def _check_turn_acceptance(
        self, old_log_probs: List[float], new_log_probs: List[float]
    ) -> bool:
        """
        Check if a turn should be accepted based on importance ratio.
        
        Acceptance criterion (adapted from SPEC-RL):
        For each token, accept if: π_new(token) / π_old(token) * lenience ≥ uniform_sample
        
        For turn-level, we use the geometric mean of token ratios
        (inspired by StepPO's geometric mean IS ratio).
        """
        if len(old_log_probs) == 0:
            return True

        # Compute per-token log importance ratio
        log_ratios = []
        for old_lp, new_lp in zip(old_log_probs, new_log_probs):
            ratio = new_lp - old_lp  # log(π_new/π_old)
            log_ratios.append(ratio)

        # Geometric mean of ratios (= arithmetic mean of log ratios)
        mean_log_ratio = np.mean(log_ratios)
        geometric_mean_ratio = np.exp(mean_log_ratio)

        # Apply lenience
        effective_ratio = geometric_mean_ratio * self.config.lenience_factor

        # Accept if ratio is reasonable (not too low, not suspiciously high)
        return (
            self.config.min_accept_ratio <= effective_ratio <= self.config.max_accept_ratio
        )

    def batch_verify_turn_zero(
        self,
        trajectories: List[Trajectory],
        compute_batch_log_probs_fn,
    ) -> List[TurnVerdict]:
        """
        Optimization: For group sampling (same prompt, multiple responses),
        turn 0 shares the same context. Batch verify all turn 0's together.
        
        This exploits the fact that context for turn 0 = just the prompt,
        which is identical across the group.
        """
        if not trajectories:
            return []

        # All share the same prompt
        prompt_ids = trajectories[0].prompt_token_ids
        all_turn0_actions = [t.turns[0].action_token_ids for t in trajectories]

        # Batch compute new log probs for all turn 0 actions
        all_new_log_probs = compute_batch_log_probs_fn(prompt_ids, all_turn0_actions)

        verdicts = []
        for i, traj in enumerate(trajectories):
            accepted = self._check_turn_acceptance(
                old_log_probs=traj.turns[0].action_log_probs,
                new_log_probs=all_new_log_probs[i],
            )
            verdicts.append(
                TurnVerdict.ACCEPTED if accepted else TurnVerdict.REJECTED
            )
        return verdicts

    def get_stats_summary(self) -> dict:
        """Return human-readable acceleration statistics."""
        total = self.stats["total_turns_evaluated"]
        if total == 0:
            return {"message": "No turns evaluated yet"}

        accept_rate = (
            self.stats["turns_accepted"] + self.stats["turns_skipped"]
        ) / total
        return {
            "total_turns": total,
            "accept_rate": f"{accept_rate:.1%}",
            "env_calls_saved": self.stats["env_calls_saved"],
            "tokens_saved": self.stats["tokens_saved"],
            "estimated_speedup": f"{1 / (1 - accept_rate + 0.05):.2f}x",
        }


class EnvironmentPredictiveSync:
    """
    EPPWS: Piggyback weight synchronization on environment wait time.
    """

    # Estimated execution times by tool type (ms)
    TOOL_LATENCY_ESTIMATES = {
        "bash_simple": 50,      # ls, cat, echo
        "bash_compile": 10000,  # gcc, cargo build
        "python_exec": 5000,    # python script.py
        "pytest": 30000,        # pytest suite
        "browser": 3000,        # web navigation
        "docker": 60000,        # docker build/run
        "file_edit": 100,       # write to file
        "search": 200,          # grep, find
    }

    def __init__(self, total_sync_size_mb: float, bandwidth_mbps: float = 10000):
        self.total_sync_size_mb = total_sync_size_mb
        self.bandwidth_mbps = bandwidth_mbps
        self.sync_time_ms = (total_sync_size_mb / bandwidth_mbps) * 1000
        self.buckets_synced = 0
        self.total_buckets = 16  # divide weights into N buckets

    def predict_env_latency(self, tool_type: str, tool_args: str = "") -> float:
        """Predict environment execution time in ms."""
        base = self.TOOL_LATENCY_ESTIMATES.get(tool_type, 1000)

        # Simple heuristics for adjustment
        if "test" in tool_args.lower() or "pytest" in tool_args.lower():
            base = max(base, 20000)
        if "build" in tool_args.lower() or "install" in tool_args.lower():
            base = max(base, 15000)

        return base

    def plan_sync_during_env_wait(
        self, predicted_wait_ms: float
    ) -> Tuple[int, float]:
        """
        Given predicted environment wait time, plan how many weight buckets to sync.
        Returns (num_buckets_to_sync, estimated_sync_time_ms).
        """
        time_per_bucket_ms = self.sync_time_ms / self.total_buckets

        # Leave 20% margin for env returning early
        usable_time = predicted_wait_ms * 0.8

        max_buckets = int(usable_time / time_per_bucket_ms)
        buckets_remaining = self.total_buckets - self.buckets_synced
        buckets_to_sync = min(max_buckets, buckets_remaining)

        actual_sync_time = buckets_to_sync * time_per_bucket_ms
        return buckets_to_sync, actual_sync_time

    def execute_piggybacked_sync(self, tool_type: str, tool_args: str = "") -> dict:
        """
        Main entry point: during an environment call, sync as many weight buckets as possible.
        """
        predicted_wait = self.predict_env_latency(tool_type, tool_args)
        buckets, sync_time = self.plan_sync_during_env_wait(predicted_wait)

        self.buckets_synced += buckets

        return {
            "tool_type": tool_type,
            "predicted_wait_ms": predicted_wait,
            "buckets_synced_this_turn": buckets,
            "total_buckets_synced": self.buckets_synced,
            "sync_complete": self.buckets_synced >= self.total_buckets,
            "sync_progress": f"{self.buckets_synced}/{self.total_buckets}",
        }


class AdvantageGuidedReallocator:
    """
    AGCR: Monitor running trajectories, abort failing ones, 
    redistribute compute to promising ones.
    """

    def __init__(
        self,
        abort_threshold: float = -0.5,   # cumulative regret threshold
        smoothing_alpha: float = 0.1,    # EMA smoothing for regret
        min_turns_before_abort: int = 3, # don't abort too early
    ):
        self.abort_threshold = abort_threshold
        self.smoothing_alpha = smoothing_alpha
        self.min_turns_before_abort = min_turns_before_abort
        self.running_trajectories: Dict[int, dict] = {}
        self.freed_slots: List[int] = []

    def register_trajectory(self, traj_id: int, prompt_difficulty: float = 0.5):
        """Register a new trajectory for monitoring."""
        self.running_trajectories[traj_id] = {
            "cumulative_regret": 0.0,
            "smoothed_regret": 0.0,
            "turns_completed": 0,
            "prompt_difficulty": prompt_difficulty,
            "status": "running",
        }

    def update_turn_signal(
        self, traj_id: int, step_reward: float, expected_reward: float
    ) -> str:
        """
        After each turn, update regret tracking.
        Returns "continue", "abort", or "boost" (add more samples).
        """
        if traj_id not in self.running_trajectories:
            return "continue"

        state = self.running_trajectories[traj_id]
        state["turns_completed"] += 1

        # Compute step regret (how much worse than expected)
        regret = expected_reward - step_reward
        state["cumulative_regret"] += regret
        state["smoothed_regret"] = (
            self.smoothing_alpha * regret
            + (1 - self.smoothing_alpha) * state["smoothed_regret"]
        )

        # Check abort condition
        if (
            state["turns_completed"] >= self.min_turns_before_abort
            and state["smoothed_regret"] > -self.abort_threshold
            and state["cumulative_regret"] > -self.abort_threshold * state["turns_completed"]
        ):
            state["status"] = "aborted"
            self.freed_slots.append(traj_id)
            return "abort"

        # Check if this trajectory is doing exceptionally well → candidate for boost
        if state["smoothed_regret"] < self.abort_threshold * 0.5:
            return "boost"

        return "continue"

    def get_reallocation_plan(self) -> dict:
        """
        Return plan for how to use freed compute slots.
        """
        n_freed = len(self.freed_slots)
        if n_freed == 0:
            return {"action": "none"}

        # Find trajectories that deserve bonus samples
        boost_candidates = [
            tid for tid, state in self.running_trajectories.items()
            if state["status"] == "running"
            and state["smoothed_regret"] < self.abort_threshold * 0.3
        ]

        return {
            "action": "reallocate",
            "freed_slots": n_freed,
            "boost_targets": boost_candidates[:n_freed],
            "strategy": "duplicate_promising_prompts",
        }


# =============================================================================
# Demo / Simulation
# =============================================================================

def simulate_tlsr():
    """Simulate TLSR on a mock 20-turn agentic trajectory."""
    print("=" * 60)
    print("TLSR Simulation: Turn-Level Speculative Rollout")
    print("=" * 60)

    config = TLSRConfig(lenience_factor=1.5)
    tlsr = TurnLevelSpeculativeRollout(config)

    # Mock: create a trajectory from epoch N
    turns = []
    for i in range(20):
        turn = AgentTurn(
            turn_index=i,
            action_token_ids=list(range(50 + i * 10, 150 + i * 10)),
            action_log_probs=[-0.5 - 0.01 * j for j in range(100)],
            env_response_token_ids=list(range(200, 250)),
            env_execution_time_ms=np.random.choice([50, 500, 5000, 30000]),
            tool_type=np.random.choice(["bash_simple", "python_exec", "pytest", "file_edit"]),
        )
        turns.append(turn)

    old_traj = Trajectory(
        prompt_token_ids=list(range(100)),
        turns=turns,
        total_reward=0.7,
        epoch=5,
    )

    # Mock: compute_new_log_probs simulates small perturbation (RL update is sparse)
    def mock_compute_new_log_probs(context_ids, action_ids):
        # Simulate: new policy is very similar, small random perturbation
        n_tokens = len(action_ids)
        base_log_probs = [-0.5 - 0.01 * j for j in range(n_tokens)]
        # Add small noise (simulating <1% weight change)
        noise = np.random.normal(0, 0.02, n_tokens)
        return [lp + n for lp, n in zip(base_log_probs, noise)]

    # Run verification
    verdicts, first_reject = tlsr.verify_trajectory(old_traj, mock_compute_new_log_probs)

    print(f"\nTrajectory: {len(turns)} turns")
    print(f"First rejection at turn: {first_reject}")
    print(f"Verdicts: {[v.value for v in verdicts]}")
    print(f"\nStats: {tlsr.get_stats_summary()}")

    # Simulate EPPWS
    print("\n" + "=" * 60)
    print("EPPWS Simulation: Piggybacked Weight Sync")
    print("=" * 60)

    # 7B model, sparse update: only 1% of 14GB = 140MB to sync
    eppws = EnvironmentPredictiveSync(
        total_sync_size_mb=140,  # After SparseRL-Sync: only 1% of params
        bandwidth_mbps=5000,     # Typical inter-node bandwidth
    )

    for turn in turns[:10]:
        result = eppws.execute_piggybacked_sync(turn.tool_type, "")
        status = "✓ COMPLETE" if result["sync_complete"] else f"  {result['sync_progress']}"
        print(
            f"  Turn {turn.turn_index}: tool={turn.tool_type:15s} "
            f"wait={result['predicted_wait_ms']:>6.0f}ms "
            f"synced={result['buckets_synced_this_turn']} buckets "
            f"[{status}]"
        )
        if result["sync_complete"]:
            print("  → Weight sync fully completed during environment waits!")
            break

    # Simulate AGCR
    print("\n" + "=" * 60)
    print("AGCR Simulation: Advantage-Guided Compute Reallocation")
    print("=" * 60)

    agcr = AdvantageGuidedReallocator(abort_threshold=-0.3)

    # Simulate 8 concurrent trajectories
    for tid in range(8):
        agcr.register_trajectory(tid, prompt_difficulty=np.random.uniform(0.3, 0.8))

    # Simulate turns
    for turn_idx in range(10):
        for tid in range(8):
            if agcr.running_trajectories[tid]["status"] != "running":
                continue
            # Some trajectories do well, others fail
            if tid in [2, 5, 7]:  # these will fail
                step_reward = -0.1 * (turn_idx + 1)
            else:
                step_reward = 0.1 * (turn_idx + 1)

            decision = agcr.update_turn_signal(tid, step_reward, expected_reward=0.0)
            if decision == "abort":
                print(f"  Turn {turn_idx}: Trajectory {tid} ABORTED (cumulative failure)")
            elif decision == "boost":
                print(f"  Turn {turn_idx}: Trajectory {tid} doing well → candidate for boost")

    plan = agcr.get_reallocation_plan()
    print(f"\n  Reallocation plan: {plan}")


if __name__ == "__main__":
    simulate_tlsr()
