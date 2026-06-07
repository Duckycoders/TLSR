# 可用的公开 Trajectory 数据源

## 目的

为了在没有 GPU 的情况下验证 TLSR 的 acceptance rate，我们需要：
1. 同一个 prompt 在不同 epoch 下的 agent trajectory
2. 每个 trajectory 中 token-level log-probabilities
3. 多轮结构（turn boundaries）

## 已发现的数据源

### 1. AlienKevin/SWE-ZERO-12M-trajectories (HuggingFace)
- 来源: SWE-ZERO 项目（coding agent RL training）
- 规模: 12M tokens
- 可能包含: multi-turn agent trajectories on SWE-Bench
- 状态: 需要下载查看具体格式

### 2. VeRL / Uni-Agent 示例数据
- verl-project/uni-agent 的 examples/ 目录有训练脚本
- 可能生成的 log 包含 trajectory 数据
- 需要有 GPU 跑一次才能获取

### 3. AgentRL / slime 的训练日志
- THUDM 项目通常会发布一些数据
- 需要查看他们的 HuggingFace org

### 4. OpenHands 的 SWE-Bench 训练数据
- OpenHands (All-Hands-AI) 发布了大量 agent trajectories
- 但可能没有 per-epoch 数据（只有最终 trajectories）

## 如何用这些数据验证 TLSR

### 离线分析方案（不需要 GPU）：

如果我们有两个连续 epoch 的 trajectories (同一 prompt):
1. 对比每个 turn 的 action token 序列
2. 计算 token-level 重合度 (exact match)
3. 这给出 TLSR acceptance rate 的 upper bound
   （因为即使 tokens 不完全相同，log-prob ratio 可能仍在阈值内）

如果我们有 log-probs:
1. 直接计算 turn-level geometric mean IS ratio
2. 用不同 lenience factor 得到 acceptance rate curve
3. 与理论预测对比

### 近似方案（有 CPU-only model）：

用一个小模型（如 Qwen3-1.7B）在 CPU 上跑：
1. 加载 epoch N 和 epoch N+1 的 checkpoint
2. 对 cached trajectories 计算 log-probs under both policies
3. 得到精确的 acceptance rate

这在 CPU 上跑 1.7B 模型是可行的（慢但可行）。
一个 15-turn trajectory ≈ 1200 tokens → prefill time ≈ 几秒/trajectory (CPU)

## 接下来的具体操作

1. 下载 SWE-ZERO-12M-trajectories 看格式
2. 搜索是否有包含 per-epoch training data 的公开数据集
3. 如果没有现成的，可以用小模型 (1.7B) 在 CPU 上自己训练 + 生成数据
   - Qwen3-1.7B: 可以在 CPU 上跑（~30s/forward pass for 1K tokens）
   - 训练 3-5 epoch 的 GRPO on 一个简单任务
   - 记录每 epoch 的 trajectory + log-probs
   - 这就是 TLSR 论文需要的 empirical validation data!
