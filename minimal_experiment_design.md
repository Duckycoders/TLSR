# TLSR 最小验证实验设计 (24h GPU budget)

## 目标

在有限 GPU 资源（1 node × 8 GPU，24 小时）内验证 TLSR 的核心假设:
1. Turn-level acceptance rate 与理论预测一致
2. TLSR 不降低训练质量 (same final reward)
3. TLSR 提供真实的 wall-clock 加速

## 实验设计

### 配置

```yaml
Model: Qwen3-4B (fits on 8×A100 with TP=2)
Task: Simple multi-turn coding (not full SWE-Bench - too expensive)
  Alternative 1: MINT-Bench (lightweight multi-turn math+code)
  Alternative 2: Custom 50-problem coding subset
  Alternative 3: ALFWorld (text-based household tasks, fast env)

Algorithm: GRPO
Group size: G=4 (keep cost low)
Max turns: 8 (shorter than SWE-Bench but still multi-turn)
Training: 20 epochs
Prompts: 100 (small but sufficient for statistics)

Hardware: 1 node × 8 A100-80GB
  - 4 GPUs: SGLang inference server (TP=4)  
  - 4 GPUs: Training (FSDP or TP=4)
  Or: time-share all 8 GPUs between inference and training
```

### Time Budget Estimation

Per epoch (vanilla, no TLSR):
- 100 prompts × 4 responses × 8 turns × 2s/turn = 6400s ≈ 107 min
- Training step: ~5 min (small model, small dataset)
- Total per epoch: ~112 min

20 epochs × 112 min = 2240 min = 37 hours → TOO SLOW for 24h!

修正方案 A: Reduce to 50 prompts:
- 50 × 4 × 8 × 2s = 3200s ≈ 53 min rollout + 3 min train = 56 min/epoch
- 20 epochs = 1120 min = 18.7 hours ✓

修正方案 B: Use faster env (ALFWorld instead of coding):
- 100 × 4 × 8 × 0.5s = 1600s ≈ 27 min + 3 min = 30 min/epoch
- 20 epochs = 600 min = 10 hours ✓✓ (有余量!)

修正方案 C: Reduce epochs to 10 + reduce model to 1.5B:
- Fast everything: ~5 hours total ✓✓✓

### 推荐: 方案 B (ALFWorld + Qwen3-4B)

ALFWorld 优势:
- 纯文本环境 → 快速
- Multi-turn (5-15 steps to solve)
- 确定性 env (given same action → same observation)
- 已有 GRPO 训练 recipe (多篇论文用过)
- 不需要 Docker/sandbox

### 实验流程

```
Phase 1: Baseline Training (5 hours)
  - 10 epochs vanilla GRPO on ALFWorld
  - Record: per-epoch trajectories, per-token log-probs, rewards
  - Save checkpoints at each epoch

Phase 2: Offline TLSR Analysis (30 min, no GPU needed!)
  - For each consecutive epoch pair (N, N+1):
    - Load epoch N trajectories
    - Load epoch N+1 checkpoint
    - Compute new log-probs for epoch N actions under epoch N+1 model
    - Measure turn-level acceptance rate at various lenience levels
  - Compare with theoretical predictions
  - Plot acceptance rate vs epoch

Phase 3: TLSR-Enabled Training (5 hours)
  - Same setup but with TLSR active
  - Measure: wall-clock time per epoch, acceptance rate, final reward
  - Compare: same final performance at lower cost? or same cost but better performance?

Phase 4: Ablation (4 hours)
  - TLSR without env skip (verify + still execute env)
  - TLSR with different lenience values
  - TLSR with/without quick-check
```

### 实验 Output

1. **Figure 1**: Acceptance rate vs epoch (empirical vs theory)
   - X-axis: epoch number
   - Y-axis: % turns accepted
   - Lines: different lenience values
   - Expected: increasing acceptance over training (entropy drops)

2. **Figure 2**: Wall-clock speedup
   - Bar chart: vanilla vs TLSR (time per epoch)
   - Expected: ~2x speedup for later epochs

3. **Figure 3**: Training curve comparison
   - X-axis: wall-clock time
   - Y-axis: average reward
   - Lines: vanilla GRPO, TLSR-GRPO
   - Expected: TLSR reaches same reward faster

4. **Figure 4**: Entropy evolution
   - X-axis: epoch
   - Y-axis: policy entropy
   - Lines: vanilla vs TLSR
   - Expected: TLSR entropy decays slower (diversity preservation)

5. **Table 1**: Final performance
   - Metrics: success rate, avg turns, avg reward
   - Rows: vanilla, TLSR, TLSR + various lenience
   - Expected: same or slightly better for TLSR

### 如果只有 4 小时 GPU (e.g., free tier / spot instance)

Ultra-minimal experiment:
- Model: Qwen3-1.7B (even smaller)
- Task: 20 prompts, ALFWorld
- Epochs: 5
- Focus: only Phase 1 (baseline) + Phase 2 (offline analysis)
- 不需要真正 run TLSR — 离线分析 acceptance rate 就够了!

Phase 2 不需要 GPU:
- Epoch N trajectories 已保存 (含 log-probs)
- 加载 epoch N+1 model on CPU → forward pass (慢但可行)
- 对 Qwen3-1.7B: CPU forward pass 对 80 tokens ≈ 5-10s
- 20 prompts × 4 responses × 8 turns = 640 verification passes
- 640 × 10s = 6400s ≈ 107 min on CPU → 可行!

### 更快的替代: 用 TRL 的训练日志

如果有人已经用 TRL 训练过 multi-turn agent 并保存了 log:
1. 下载训练日志 (wandb artifacts / checkpoint)
2. 对连续 checkpoint 做 log-prob 计算
3. 得到 acceptance rate → 论文的核心数据!

这完全不需要 GPU (只需 CPU 跑 forward pass on 小模型)。

## 最低成本实验 (完全免费)

1. 使用 Google Colab free tier (T4 GPU, 12h limit)
2. Qwen3-0.6B (最小, 单 T4 可跑)
3. Custom simple task (multi-turn calculator from tlsr_validation_experiment.py)
4. 5 epochs training → record trajectories → offline analysis

Colab notebook 结构:
```python
# Cell 1: Install
!pip install transformers trl torch

# Cell 2: Define simple multi-turn env

# Cell 3: Train 5 epochs GRPO, save trajectories per epoch

# Cell 4: Offline TLSR analysis (no GPU needed)

# Cell 5: Plot results
```

预计: 2-3 小时 Colab 运行时间。
产出: acceptance rate 曲线 → 论文的核心 empirical validation。
