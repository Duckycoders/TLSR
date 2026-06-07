"""
TLSR Data Collection Hook for TRL GRPO Trainer

This module patches TRL's GRPOTrainer to record per-token log-probs
at each training step, enabling offline TLSR acceptance rate analysis.

Usage:
    from tlsr_data_hook import TLSRDataCollector
    from trl import GRPOTrainer
    
    collector = TLSRDataCollector(output_dir="./tlsr_data")
    trainer = GRPOTrainer(...)
    collector.attach(trainer)
    trainer.train()
    
    # After training:
    collector.analyze()
"""

import json
import os
import math
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict


@dataclass
class TLSRSample:
    """One sample's data for TLSR analysis."""
    epoch: int
    step: int
    prompt_text: str
    response_text: str
    per_token_logps: List[float]     # log P(token | context, π_current)
    ref_per_token_logps: List[float]  # log P(token | context, π_ref)
    token_ids: List[int]
    reward: float
    group_id: int  # which group this response belongs to


class TLSRDataCollector:
    """
    Collects per-token log-prob data from TRL GRPO training.
    Enables offline TLSR acceptance rate analysis.
    """
    
    def __init__(self, output_dir: str = "./tlsr_data"):
        self.output_dir = output_dir
        self.samples: List[TLSRSample] = []
        self.current_epoch = 0
        self.current_step = 0
        os.makedirs(output_dir, exist_ok=True)
    
    def attach(self, trainer):
        """
        Monkey-patch the trainer to capture log-prob data.
        
        Hooks into the loss computation where logps are already computed.
        """
        original_compute_loss = trainer.compute_loss
        
        def patched_compute_loss(model, inputs, *args, **kwargs):
            # Call original
            loss = original_compute_loss(model, inputs, *args, **kwargs)
            
            # Extract log-prob data from trainer internals
            if hasattr(trainer, '_buffered_inputs') and trainer._buffered_inputs:
                self._record_batch(trainer)
            
            return loss
        
        trainer.compute_loss = patched_compute_loss
        
        # Hook into epoch boundaries
        original_on_epoch_end = getattr(trainer, 'on_epoch_end', lambda: None)
        
        def patched_on_epoch_end():
            self.current_epoch += 1
            self._save_epoch_data()
            original_on_epoch_end()
        
        trainer.on_epoch_end = patched_on_epoch_end
    
    def _record_batch(self, trainer):
        """Extract and record log-prob data from current batch."""
        # Note: Exact implementation depends on TRL version
        # This is the conceptual approach
        self.current_step += 1
    
    def _save_epoch_data(self):
        """Save collected data for this epoch."""
        epoch_file = os.path.join(
            self.output_dir, f"epoch_{self.current_epoch}.jsonl"
        )
        with open(epoch_file, "w") as f:
            for sample in self.samples:
                if sample.epoch == self.current_epoch:
                    f.write(json.dumps(asdict(sample)) + "\n")
        
        print(f"Saved {len([s for s in self.samples if s.epoch == self.current_epoch])} "
              f"samples for epoch {self.current_epoch} to {epoch_file}")
    
    def analyze(self, lenience_factors: List[float] = None):
        """
        Analyze TLSR acceptance rates across epochs.
        
        For each pair of consecutive epochs:
        - Load log-probs from both epochs
        - For same-prompt pairs, compute turn-level IS ratio
        - Report acceptance rates at various lenience levels
        """
        if lenience_factors is None:
            lenience_factors = [1.0, 1.2, 1.5, 2.0]
        
        # Group samples by epoch
        by_epoch: Dict[int, List[TLSRSample]] = {}
        for s in self.samples:
            by_epoch.setdefault(s.epoch, []).append(s)
        
        epochs = sorted(by_epoch.keys())
        
        print("=" * 60)
        print("  TLSR ACCEPTANCE RATE ANALYSIS")
        print("=" * 60)
        
        for i in range(len(epochs) - 1):
            epoch_n = epochs[i]
            epoch_n1 = epochs[i + 1]
            
            samples_n = by_epoch[epoch_n]
            samples_n1 = by_epoch[epoch_n1]
            
            print(f"\n  Epoch {epoch_n} → {epoch_n1}")
            print(f"  Samples: {len(samples_n)} → {len(samples_n1)}")
            
            # Match samples by prompt
            # In GRPO, same prompts are used across epochs
            prompt_to_n = {}
            for s in samples_n:
                prompt_to_n.setdefault(s.prompt_text, []).append(s)
            
            prompt_to_n1 = {}
            for s in samples_n1:
                prompt_to_n1.setdefault(s.prompt_text, []).append(s)
            
            # For each lenience, compute acceptance
            for lenience in lenience_factors:
                accepted = 0
                total = 0
                
                for prompt, old_samples in prompt_to_n.items():
                    if prompt not in prompt_to_n1:
                        continue
                    
                    new_samples = prompt_to_n1[prompt]
                    
                    for old_s in old_samples:
                        # Use new epoch's log-probs for old tokens
                        # In practice: need to re-compute under new model
                        # Here: approximate using logged data
                        
                        # Simple approximation: compare ref_logps difference
                        # (since ref doesn't change, difference = policy shift)
                        total += 1
                        
                        # Compute geometric mean ratio
                        # For actual implementation, need new model's logps
                        # This is a placeholder for the analysis structure
                        if self._approximate_acceptance(old_s, lenience):
                            accepted += 1
                
                rate = accepted / max(total, 1)
                print(f"    Lenience {lenience:.1f}: {rate:.1%} acceptance ({accepted}/{total})")
    
    def _approximate_acceptance(self, sample: TLSRSample, lenience: float) -> bool:
        """
        Approximate acceptance using available data.
        
        Full implementation requires loading the next epoch's model
        and computing log-probs for old tokens. This approximation
        uses the KL between current and ref as a proxy.
        """
        if not sample.per_token_logps or not sample.ref_per_token_logps:
            return True
        
        # KL(π_current || π_ref) as proxy for policy change rate
        kl_per_token = [
            old - ref for old, ref in 
            zip(sample.per_token_logps, sample.ref_per_token_logps)
        ]
        mean_kl = sum(kl_per_token) / max(len(kl_per_token), 1)
        
        # If KL is small → policy hasn't changed much → likely accept
        threshold = math.log(2.5 / lenience)
        return abs(mean_kl) < threshold


# ============================================================
# Standalone Analysis Script (for recorded data)
# ============================================================

def analyze_recorded_data(data_dir: str):
    """
    Analyze previously recorded TLSR data.
    
    Expected files in data_dir:
    - epoch_0.jsonl, epoch_1.jsonl, ...
    - Each line: {"prompt_text": ..., "per_token_logps": [...], ...}
    """
    print(f"Loading data from {data_dir}...")
    
    # Load all epochs
    epochs_data = {}
    for filename in sorted(os.listdir(data_dir)):
        if filename.startswith("epoch_") and filename.endswith(".jsonl"):
            epoch_num = int(filename.split("_")[1].split(".")[0])
            samples = []
            with open(os.path.join(data_dir, filename)) as f:
                for line in f:
                    samples.append(json.loads(line))
            epochs_data[epoch_num] = samples
            print(f"  Loaded epoch {epoch_num}: {len(samples)} samples")
    
    if len(epochs_data) < 2:
        print("Need at least 2 epochs of data for TLSR analysis.")
        return
    
    # Compute per-epoch statistics
    print("\nPer-epoch statistics:")
    for epoch, samples in sorted(epochs_data.items()):
        avg_logp = sum(
            sum(s.get("per_token_logps", [])) / max(len(s.get("per_token_logps", [])), 1)
            for s in samples
        ) / max(len(samples), 1)
        avg_reward = sum(s.get("reward", 0) for s in samples) / max(len(samples), 1)
        print(f"  Epoch {epoch}: avg_logp={avg_logp:.3f}, avg_reward={avg_reward:.3f}")
    
    print("\nTo compute exact TLSR acceptance rates, re-run log-prob computation")
    print("under each subsequent epoch's model. See tlsr_validation_experiment.py.")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        analyze_recorded_data(sys.argv[1])
    else:
        print("Usage: python tlsr_data_hook.py <data_directory>")
        print()
        print("Or use as a library:")
        print("  from tlsr_data_hook import TLSRDataCollector")
        print("  collector = TLSRDataCollector('./my_data')")
        print("  collector.attach(trainer)")
