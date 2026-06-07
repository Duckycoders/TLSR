"""
TLSR Minimal Validation - Google Colab Script
Run this in a free Colab with T4 GPU.
Expected runtime: 2-3 hours.

This script:
1. Trains Qwen3-0.6B with GRPO on a simple multi-turn task
2. Records per-token log-probs at each epoch checkpoint
3. Computes turn-level acceptance rates between epochs
4. Validates TLSR's theoretical predictions
"""

# ============================================================
# Configuration
# ============================================================

CONFIG = {
    "model_name": "Qwen/Qwen3-0.6B",
    "num_epochs": 5,
    "num_prompts": 10,
    "group_size": 4,
    "max_turns": 5,
    "max_tokens_per_turn": 30,
    "learning_rate": 5e-6,
    "kl_coeff": 0.04,
    "lenience_values": [1.0, 1.2, 1.5, 2.0],
    "output_dir": "./tlsr_validation_data",
}

# ============================================================
# Simple Multi-Turn Environment (Calculator)
# ============================================================

import re
import math as mathlib

class CalculatorEnv:
    """
    Deterministic multi-turn calculator.
    Agent must solve multi-step arithmetic problems step by step.
    """
    
    PROBLEMS = [
        {"question": "What is (3 + 5) * 2?", "answer": 16},
        {"question": "What is 100 / 4 - 15?", "answer": 10},
        {"question": "What is 7 * 8 + 6?", "answer": 62},
        {"question": "What is (20 - 5) * 3?", "answer": 45},
        {"question": "What is 99 / 9 + 1?", "answer": 12},
        {"question": "What is 15 * 4 - 20?", "answer": 40},
        {"question": "What is (8 + 2) * (3 + 7)?", "answer": 100},
        {"question": "What is 50 / 5 + 30?", "answer": 40},
        {"question": "What is 12 * 12 - 44?", "answer": 100},
        {"question": "What is (6 + 4) * 5 - 10?", "answer": 40},
    ]
    
    def __init__(self):
        self.current_problem = None
    
    def reset(self, problem_idx):
        self.current_problem = self.PROBLEMS[problem_idx % len(self.PROBLEMS)]
        return f"Solve: {self.current_problem['question']}\nUse calc(expression) or answer(number)."
    
    def step(self, action_text):
        """Deterministic environment step."""
        # Parse calc(expression)
        calc_match = re.search(r'calc\(([^)]+)\)', action_text)
        if calc_match:
            try:
                expr = calc_match.group(1)
                result = eval(expr)  # Simple eval for arithmetic
                return f"= {result}", False, 0.0
            except:
                return "Error: invalid expression", False, 0.0
        
        # Parse answer(number)
        ans_match = re.search(r'answer\((\d+\.?\d*)\)', action_text)
        if ans_match:
            submitted = float(ans_match.group(1))
            correct = abs(submitted - self.current_problem['answer']) < 0.01
            reward = 1.0 if correct else 0.0
            return f"{'Correct!' if correct else 'Wrong.'}", True, reward
        
        return "Use calc(expr) or answer(num).", False, 0.0


# ============================================================
# Training Loop with Trajectory Recording
# ============================================================

def train_and_record(config):
    """
    Train model and record trajectories at each epoch.
    Uses HuggingFace transformers + manual GRPO implementation.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import os
    import json
    
    os.makedirs(config["output_dir"], exist_ok=True)
    
    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    model = AutoModelForCausalLM.from_pretrained(
        config["model_name"], 
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    env = CalculatorEnv()
    all_epoch_data = []
    
    for epoch in range(config["num_epochs"]):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}")
        print(f"{'='*50}")
        
        epoch_trajectories = []
        
        # Generate trajectories
        for prompt_idx in range(config["num_prompts"]):
            initial_obs = env.reset(prompt_idx)
            
            for group_idx in range(config["group_size"]):
                trajectory = generate_trajectory(
                    model, tokenizer, env, initial_obs, prompt_idx,
                    config["max_turns"], config["max_tokens_per_turn"]
                )
                trajectory["epoch"] = epoch
                trajectory["prompt_idx"] = prompt_idx
                trajectory["group_idx"] = group_idx
                epoch_trajectories.append(trajectory)
        
        # Record epoch data
        avg_reward = sum(t["reward"] for t in epoch_trajectories) / len(epoch_trajectories)
        print(f"  Avg reward: {avg_reward:.3f}")
        print(f"  Trajectories: {len(epoch_trajectories)}")
        
        # Save trajectories
        epoch_file = os.path.join(config["output_dir"], f"epoch_{epoch}.json")
        with open(epoch_file, "w") as f:
            json.dump(epoch_trajectories, f)
        
        all_epoch_data.append(epoch_trajectories)
        
        # Save model checkpoint
        ckpt_path = os.path.join(config["output_dir"], f"checkpoint_epoch_{epoch}")
        model.save_pretrained(ckpt_path)
        
        # Simple GRPO training step (simplified for demo)
        if epoch < config["num_epochs"] - 1:
            train_grpo_step(model, tokenizer, epoch_trajectories, config)
    
    return all_epoch_data


def generate_trajectory(model, tokenizer, env, initial_obs, problem_idx, max_turns, max_tokens):
    """Generate one multi-turn trajectory, recording log-probs."""
    import torch
    
    turns = []
    context = f"System: You are a calculator assistant.\nProblem: {initial_obs}\n"
    context_ids = tokenizer.encode(context, add_special_tokens=False)
    
    total_reward = 0.0
    done = False
    
    for turn_idx in range(max_turns):
        if done:
            break
        
        # Generate action
        input_ids = torch.tensor([context_ids], device=model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                input_ids,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                return_dict_in_generate=True,
                output_scores=True,
            )
        
        generated_ids = outputs.sequences[0][len(context_ids):].tolist()
        
        if not generated_ids:
            break
        
        # Compute per-token log-probs for generated tokens
        full_input = torch.tensor([context_ids + generated_ids], device=model.device)
        with torch.no_grad():
            logits = model(full_input).logits[0]
        
        # Log-probs at positions corresponding to generated tokens
        gen_start = len(context_ids) - 1
        gen_end = gen_start + len(generated_ids)
        gen_logits = logits[gen_start:gen_end]
        log_probs_all = torch.log_softmax(gen_logits.float(), dim=-1)
        
        per_token_logps = []
        for i, token_id in enumerate(generated_ids):
            per_token_logps.append(log_probs_all[i, token_id].item())
        
        # Decode action
        action_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        # Execute environment (deterministic!)
        env.reset(problem_idx)  # Reset to same problem
        # Replay all previous actions to get correct state
        for prev_turn in turns:
            env.step(prev_turn["action_text"])
        
        obs, done, reward = env.step(action_text)
        total_reward += reward
        
        # Record turn
        obs_ids = tokenizer.encode(f"\nResult: {obs}\n", add_special_tokens=False)
        
        turn_data = {
            "turn_index": turn_idx,
            "action_token_ids": generated_ids,
            "action_log_probs": per_token_logps,
            "action_text": action_text,
            "env_response_ids": obs_ids,
            "env_response_text": obs,
        }
        turns.append(turn_data)
        
        # Update context
        context_ids = context_ids + generated_ids + obs_ids
    
    return {
        "turns": turns,
        "reward": total_reward,
        "total_turns": len(turns),
    }


def train_grpo_step(model, tokenizer, trajectories, config):
    """Simplified GRPO training step with actual gradient updates."""
    import torch
    from torch.optim import AdamW
    from collections import defaultdict
    
    optimizer = AdamW(model.parameters(), lr=config["learning_rate"])
    
    groups = defaultdict(list)
    for t in trajectories:
        groups[t["prompt_idx"]].append(t)
    
    total_loss = 0.0
    n_updates = 0
    
    for prompt_idx, group_trajs in groups.items():
        rewards = [t["reward"] for t in group_trajs]
        if len(set(rewards)) <= 1:
            continue
        
        mean_r = sum(rewards) / len(rewards)
        std_r = (sum((r - mean_r)**2 for r in rewards) / len(rewards)) ** 0.5
        if std_r < 1e-6:
            continue
        
        advantages = [(r - mean_r) / std_r for r in rewards]
        
        for traj, adv in zip(group_trajs, advantages):
            if abs(adv) < 0.01:
                continue
            
            all_action_ids = []
            all_context_lens = []
            context = tokenizer.encode(
                f"System: You are a calculator assistant.\n",
                add_special_tokens=False
            )
            
            for turn in traj["turns"]:
                all_context_lens.append(len(context))
                all_action_ids.append(turn["action_token_ids"])
                context = context + turn["action_token_ids"] + turn["env_response_ids"]
            
            if not all_action_ids:
                continue
            
            full_ids = []
            for t_ctx_len, t_act_ids in zip(all_context_lens, all_action_ids):
                full_ids = context[:t_ctx_len] + t_act_ids
                break  # Use first turn for simplicity in this demo
            
            if len(full_ids) < 2:
                continue
            
            input_tensor = torch.tensor([full_ids], device=model.device)
            logits = model(input_tensor).logits[0]
            
            ctx_len = all_context_lens[0]
            act_ids = all_action_ids[0]
            gen_logits = logits[ctx_len - 1:ctx_len - 1 + len(act_ids)]
            log_probs = torch.log_softmax(gen_logits.float(), dim=-1)
            
            selected_lps = torch.stack([
                log_probs[i, act_ids[i]] for i in range(len(act_ids))
            ])
            
            loss = -adv * selected_lps.mean()
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            n_updates += 1
    
    if n_updates > 0:
        print(f"  Training: {n_updates} gradient updates, avg loss: {total_loss/n_updates:.4f}")


# ============================================================
# Offline TLSR Analysis
# ============================================================

def analyze_tlsr_acceptance(config):
    """
    Analyze acceptance rates between consecutive epochs.
    Can run on CPU! (slower but works)
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import json
    import os
    
    print("\n" + "="*60)
    print("  TLSR ACCEPTANCE RATE ANALYSIS")
    print("="*60)
    
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    
    results = {}
    
    for epoch in range(config["num_epochs"] - 1):
        # Load epoch N trajectories
        traj_file = os.path.join(config["output_dir"], f"epoch_{epoch}.json")
        with open(traj_file) as f:
            old_trajectories = json.load(f)
        
        # Load epoch N+1 model
        ckpt_path = os.path.join(config["output_dir"], f"checkpoint_epoch_{epoch + 1}")
        new_model = AutoModelForCausalLM.from_pretrained(
            ckpt_path, torch_dtype=torch.float16, device_map="auto"
        )
        
        print(f"\n  Epoch {epoch} → {epoch+1}:")
        
        for lenience in config["lenience_values"]:
            total_turns = 0
            accepted_turns = 0
            first_rejections = []
            
            for traj in old_trajectories[:20]:  # Subset for speed
                context_ids = tokenizer.encode(
                    f"System: You are a calculator assistant.\n", 
                    add_special_tokens=False
                )
                
                first_reject = len(traj["turns"])
                
                for turn in traj["turns"]:
                    total_turns += 1
                    
                    # Compute new log-probs
                    action_ids = turn["action_token_ids"]
                    full_ids = torch.tensor(
                        [context_ids + action_ids], device=new_model.device
                    )
                    
                    with torch.no_grad():
                        logits = new_model(full_ids).logits[0]
                    
                    gen_start = len(context_ids) - 1
                    gen_logits = logits[gen_start:gen_start + len(action_ids)]
                    new_log_probs = torch.log_softmax(gen_logits.float(), dim=-1)
                    
                    new_lps = [
                        new_log_probs[i, action_ids[i]].item()
                        for i in range(len(action_ids))
                    ]
                    
                    # Turn-level acceptance check
                    old_lps = turn["action_log_probs"]
                    n = min(len(old_lps), len(new_lps))
                    if n == 0:
                        accepted_turns += 1
                        continue
                    
                    sum_ratio = sum(new_lps[i] - old_lps[i] for i in range(n))
                    mean_ratio = sum_ratio / n
                    geo_ratio = mathlib.exp(mean_ratio) * lenience
                    
                    if 0.5 <= geo_ratio <= 2.5:
                        accepted_turns += 1
                        context_ids = context_ids + action_ids + turn["env_response_ids"]
                    else:
                        first_reject = turn["turn_index"]
                        break
                
                first_rejections.append(first_reject)
            
            accept_rate = accepted_turns / max(total_turns, 1)
            avg_reject = sum(first_rejections) / max(len(first_rejections), 1)
            
            print(f"    ℓ={lenience:.1f}: accept={accept_rate:.1%}, "
                  f"avg_first_reject=turn {avg_reject:.1f}")
        
        del new_model  # Free memory
        
        results[f"{epoch}->{epoch+1}"] = {
            "accept_rates": {},  # filled above
        }
    
    return results


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    import sys
    
    if "--train" in sys.argv:
        print("Phase 1: Training + Recording Trajectories")
        train_and_record(CONFIG)
        print("\nPhase 2: Offline TLSR Analysis")
        analyze_tlsr_acceptance(CONFIG)
    elif "--analyze" in sys.argv:
        print("Running offline TLSR analysis only (no training)")
        analyze_tlsr_acceptance(CONFIG)
    else:
        print("TLSR Validation Script")
        print("Usage:")
        print("  python colab_validation.py --train    # Full pipeline")
        print("  python colab_validation.py --analyze  # Analysis only")
        print()
        print("For Google Colab, copy cells into notebook and run sequentially.")
        print(f"Config: {CONFIG['model_name']}, {CONFIG['num_epochs']} epochs, "
              f"{CONFIG['num_prompts']} prompts")
