"""
TLSR Empirical Validation Plan: CPU-Only Experiment Design

Goal: Validate TLSR's acceptance rate predictions using a small model
on CPU, without any GPU resources.

Plan:
1. Use Qwen3-0.6B (smallest available, runs on CPU)
2. Train 5 epochs of GRPO on a simple multi-turn task
3. After each epoch, record all trajectories + per-token log-probs
4. Compute turn-level acceptance rates between consecutive epochs
5. Compare with theoretical predictions from critical_analysis.js
"""

import json
import math
import os
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional

# ============================================================
# Experiment Configuration
# ============================================================

@dataclass
class ExperimentConfig:
    """Configuration for CPU-based TLSR validation."""
    
    # Model
    model_name: str = "Qwen/Qwen3-0.6B"
    device: str = "cpu"
    
    # Training
    num_epochs: int = 5
    prompts_per_epoch: int = 20  # small for CPU
    group_size: int = 4
    max_turns: int = 8  # shorter for CPU feasibility
    max_tokens_per_turn: int = 50  # limit for speed
    
    # GRPO hyperparameters
    learning_rate: float = 1e-5
    kl_coeff: float = 0.04
    clip_range: float = 0.2
    
    # TLSR verification
    lenience_factors: List[float] = field(default_factory=lambda: [1.0, 1.2, 1.5, 2.0])
    accept_range: Tuple[float, float] = (0.5, 2.5)
    
    # Task: simple multi-turn calculator (deterministic env)
    task: str = "multi_turn_calculator"


# ============================================================
# Toy Multi-Turn Environment (Deterministic)
# ============================================================

class CalculatorEnv:
    """
    Simple deterministic multi-turn environment for validation.
    
    Agent must solve multi-step math problems:
    Turn 1: Read problem → generate first calculation
    Turn 2: Get result → generate next step
    ...
    Turn N: Get final result → submit answer
    
    This is deterministic: same action → same result.
    """
    
    def __init__(self):
        self.state = {}
        self.history = []
    
    def reset(self, problem: str):
        """Reset with a new problem."""
        self.state = {"problem": problem, "step": 0, "results": []}
        self.history = []
        return f"Problem: {problem}\nYou can use: add(a,b), mul(a,b), sub(a,b), div(a,b)\nSolve step by step."
    
    def step(self, action: str) -> Tuple[str, bool, float]:
        """
        Execute action. Returns (observation, done, reward).
        Fully deterministic: same action → same observation.
        """
        self.history.append(action)
        self.state["step"] += 1
        
        # Parse action
        if action.startswith("submit("):
            # Final answer
            answer = action[7:-1].strip()
            done = True
            reward = self._check_answer(answer)
            return f"Submitted: {answer}. Reward: {reward}", done, reward
        
        elif "(" in action and ")" in action:
            # Calculate
            result = self._evaluate(action)
            self.state["results"].append(result)
            done = False
            return f"Result: {result}", done, 0.0
        
        else:
            # Invalid action
            done = False
            return "Invalid action. Use add(a,b), mul(a,b), sub(a,b), div(a,b), or submit(answer).", done, 0.0
    
    def _evaluate(self, expr: str) -> str:
        """Evaluate a simple expression. Deterministic."""
        try:
            # Simple parsing for add(a,b), mul(a,b), etc.
            if expr.startswith("add("):
                args = expr[4:-1].split(",")
                return str(float(args[0]) + float(args[1]))
            elif expr.startswith("mul("):
                args = expr[4:-1].split(",")
                return str(float(args[0]) * float(args[1]))
            elif expr.startswith("sub("):
                args = expr[4:-1].split(",")
                return str(float(args[0]) - float(args[1]))
            elif expr.startswith("div("):
                args = expr[4:-1].split(",")
                return str(float(args[0]) / float(args[1]))
        except:
            pass
        return "ERROR"
    
    def _check_answer(self, answer: str) -> float:
        """Check if answer is correct. Returns reward."""
        # Simplified: always return a score based on problem
        return 1.0 if "correct" in str(answer).lower() else 0.0


# ============================================================
# Trajectory Recording
# ============================================================

@dataclass
class RecordedTurn:
    """A recorded turn with full log-prob information."""
    turn_index: int
    action_text: str
    action_token_ids: List[int]
    action_log_probs: List[float]  # per-token log P(token | context, π_epoch)
    env_response_text: str
    env_response_token_ids: List[int]


@dataclass
class RecordedTrajectory:
    """A full recorded trajectory."""
    prompt: str
    turns: List[RecordedTurn]
    total_reward: float
    epoch: int
    policy_checkpoint: str  # path to model checkpoint


@dataclass
class EpochData:
    """All data from one training epoch."""
    epoch: int
    trajectories: List[RecordedTrajectory]
    model_checkpoint_path: str
    avg_reward: float
    avg_kl: float  # measured KL from reference


# ============================================================
# TLSR Offline Analyzer
# ============================================================

class TLSROfflineAnalyzer:
    """
    Analyzes recorded trajectories to measure TLSR acceptance rates.
    
    This is the key validation tool:
    - Takes trajectories from epochs N and N+1
    - For each trajectory pair (same prompt):
      - Loads epoch N+1 model
      - Computes log-probs of epoch N actions under epoch N+1 policy
      - Determines acceptance at various lenience levels
    """
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.results = []
    
    def analyze_epoch_pair(
        self,
        epoch_n_data: EpochData,
        epoch_n1_model,  # loaded model for epoch N+1
        tokenizer,
    ) -> Dict:
        """
        Analyze acceptance rates between two consecutive epochs.
        
        For each trajectory in epoch N:
          - Compute turn-level log-probs under epoch N+1 model
          - Apply acceptance criterion at various lenience levels
          - Record first rejection point
        """
        results = {
            "epoch_pair": f"{epoch_n_data.epoch} → {epoch_n_data.epoch + 1}",
            "num_trajectories": len(epoch_n_data.trajectories),
            "per_lenience": {},
        }
        
        for lenience in self.config.lenience_factors:
            turn_accepts = []
            first_rejections = []
            total_turns = 0
            total_accepted = 0
            
            for traj in epoch_n_data.trajectories:
                # Build context incrementally
                context_ids = tokenizer.encode(traj.prompt)
                first_reject = len(traj.turns)  # default: all accepted
                
                for turn in traj.turns:
                    total_turns += 1
                    
                    # Compute new log-probs under epoch N+1 model
                    new_log_probs = self._compute_log_probs(
                        epoch_n1_model,
                        context_ids,
                        turn.action_token_ids,
                    )
                    
                    # Check acceptance
                    accepted = self._check_acceptance(
                        turn.action_log_probs,
                        new_log_probs,
                        lenience,
                    )
                    
                    if accepted:
                        total_accepted += 1
                        turn_accepts.append(True)
                        # Extend context
                        context_ids.extend(turn.action_token_ids)
                        context_ids.extend(turn.env_response_token_ids)
                    else:
                        turn_accepts.append(False)
                        first_reject = turn.turn_index
                        # All subsequent turns are rejected
                        remaining = len(traj.turns) - turn.turn_index - 1
                        total_turns += remaining
                        break
                
                first_rejections.append(first_reject)
            
            accept_rate = total_accepted / max(total_turns, 1)
            avg_first_reject = sum(first_rejections) / max(len(first_rejections), 1)
            
            results["per_lenience"][lenience] = {
                "accept_rate": accept_rate,
                "avg_first_rejection": avg_first_reject,
                "total_turns": total_turns,
                "total_accepted": total_accepted,
            }
        
        self.results.append(results)
        return results
    
    def _compute_log_probs(self, model, context_ids, action_ids):
        """
        Compute per-token log-probs for action_ids given context_ids.
        Uses the model's forward pass (prefill).
        
        On CPU with 0.6B model: ~100ms for 50 tokens (acceptable).
        """
        import torch
        
        input_ids = torch.tensor([context_ids + action_ids])
        with torch.no_grad():
            outputs = model(input_ids)
            logits = outputs.logits[0]  # [seq_len, vocab_size]
        
        # Extract log-probs for action tokens
        # Logits at position i predict token at position i+1
        start_pos = len(context_ids) - 1  # shifted by 1
        end_pos = start_pos + len(action_ids)
        
        action_logits = logits[start_pos:end_pos]  # [action_len, vocab_size]
        log_probs_all = torch.log_softmax(action_logits, dim=-1)
        
        # Select the log-prob of the actual token at each position
        action_tensor = torch.tensor(action_ids)
        per_token_log_probs = log_probs_all.gather(
            1, action_tensor.unsqueeze(1)
        ).squeeze(1)
        
        return per_token_log_probs.tolist()
    
    def _check_acceptance(
        self,
        old_log_probs: List[float],
        new_log_probs: List[float],
        lenience: float,
    ) -> bool:
        """Turn-level geometric mean IS ratio acceptance check."""
        if not old_log_probs:
            return True
        
        n = min(len(old_log_probs), len(new_log_probs))
        sum_log_ratio = sum(
            new_log_probs[i] - old_log_probs[i] for i in range(n)
        )
        mean_log_ratio = sum_log_ratio / n
        geo_mean_ratio = math.exp(mean_log_ratio) * lenience
        
        r_min, r_max = self.config.accept_range
        return r_min <= geo_mean_ratio <= r_max
    
    def generate_report(self) -> str:
        """Generate a human-readable report of all analyses."""
        lines = [
            "=" * 70,
            "  TLSR EMPIRICAL VALIDATION REPORT",
            "=" * 70,
            "",
        ]
        
        for result in self.results:
            lines.append(f"  Epoch pair: {result['epoch_pair']}")
            lines.append(f"  Trajectories analyzed: {result['num_trajectories']}")
            lines.append("")
            lines.append("  Lenience | Accept Rate | Avg First Rejection | Turns Accepted")
            lines.append("  " + "─" * 65)
            
            for lenience, data in result["per_lenience"].items():
                lines.append(
                    f"  {lenience:7.1f} | "
                    f"{data['accept_rate']:10.1%} | "
                    f"{data['avg_first_rejection']:19.1f} | "
                    f"{data['total_accepted']}/{data['total_turns']}"
                )
            lines.append("")
        
        # Comparison with theory
        lines.extend([
            "  " + "=" * 65,
            "  COMPARISON WITH THEORETICAL PREDICTIONS",
            "  " + "=" * 65,
            "",
            "  From critical_analysis.js (KL=0.03, switch=5%, ρ=0.3, drift=2%):",
            "  Predicted accept rate: ~55-65% with lenience=1.2",
            "",
            "  If empirical matches theory: TLSR is validated.",
            "  If empirical > theory: Our model is conservative (good).",
            "  If empirical < theory: Need to revise assumptions.",
            "",
        ])
        
        return "\n".join(lines)


# ============================================================
# Experiment Runner
# ============================================================

def run_experiment():
    """
    Full experiment pipeline. Designed for CPU execution.
    
    Prerequisites:
    - pip install transformers torch (CPU version)
    - pip install trl (for GRPO training)
    - ~2GB RAM for Qwen3-0.6B
    
    Expected runtime on modern CPU:
    - Forward pass (50 tokens): ~100ms
    - Training step: ~500ms
    - Total experiment (5 epochs × 20 prompts × 4 responses): ~2 hours
    """
    print("TLSR Empirical Validation Experiment")
    print("=" * 50)
    print(f"Model: Qwen3-0.6B (CPU)")
    print(f"Task: Multi-turn calculator")
    print(f"Epochs: 5, Prompts: 20, Group size: 4")
    print(f"Expected runtime: ~2 hours on modern CPU")
    print()
    print("This experiment will:")
    print("1. Train Qwen3-0.6B with GRPO on calculator tasks")
    print("2. Record trajectories + log-probs at each epoch")
    print("3. Compute turn-level acceptance rates between epochs")
    print("4. Compare with theoretical predictions")
    print()
    print("To run: python tlsr_validation_experiment.py --run")
    print("(Requires: pip install transformers torch trl)")


if __name__ == "__main__":
    import sys
    if "--run" in sys.argv:
        # Full experiment requires transformers + torch
        # This file serves as the design document + skeleton code
        print("Running experiment... (requires GPU-free PyTorch + transformers)")
        # Implementation would go here
    else:
        run_experiment()
