# Agentic RL Rollout Acceleration - Research Notes

## 核心问题

RL 训练中 87% 的时间花在 rollout（生成）阶段。Agentic RL 比 reasoning RL 更严重，因为：
1. **多轮交互**: 每个 trajectory 需要多次 LLM → Environment → LLM 循环
2. **长尾分布**: 有些 agent 任务需要 50+ 轮，大部分 3-5 轮 → 快的等慢的
3. **同步屏障**: 传统必须等所有 trajectory 完成才开始训练
4. **权重同步开销**: 训练完新权重要广播到所有推理节点
5. **环境延迟**: tool execution / sandbox response 不可控

---

## 技术全景 Taxonomy

### 一、Rollout-Training Overlap（消除同步屏障）

| 方案 | 论文 | 核心思路 | 加速 |
|------|------|----------|------|
| Streaming Micro-batch | Relax (华为) | 生成完一个子批就送训练 | 1.76-2.0x |
| Fully-Async Partial Rollout | VeRL/Uni Agent | 1个batch就绪就开始训 | 变长任务关键 |
| Gradient Accumulation Overlap | ROLL Co-Design (腾讯) | 微批梯度累积=完整batch更新 | 7.3x (multi-agent) |
| Fine-grained Async Pipeline | ROLL Flash (阿里) | 异步调度 + freshness cap | 2.24-2.72x |
| DORA | (未获取详情) | 可扩展异步RL系统 | - |

**关键洞察**: 所有方案都面临 staleness-throughput tradeoff。AReaL 用 max_staleness=2，ROLL Flash 用 freshness threshold，Relax 用可配参数。

### 二、长尾问题缓解

| 方案 | 论文 | 核心思路 | 加速 |
|------|------|----------|------|
| APRIL Partial Completion | slime (清华) | 多发1.5x prompts，够了就abort | 40-44% |
| Interruptible Generation | AReaL (蚂蚁) | 权重更新后中断过时推理 | 12-17% |
| Dynamic Repack | Laminar (HKU) | 检测闲GPU，迁移长尾任务 | 5.48x |
| SortedRL | (微软) | 按预测长度排序batch | 39.48% throughput提升 |
| RollPacker | (Kimi/Moonshot) | tail batching隔离长输出 | 2.03-2.56x |
| DARTS | (北大) | 分布感知裁剪+动态budget | 1.77x |
| Seer | (清华) | 在线上下文学习+分组投机解码 | 2.04x, 72-94%长尾延迟降低 |
| Divided Rollout | Seer | 大batch拆成小chunk独立调度 | 含在上面 |

**关键洞察**: 长尾是 agentic RL 最独特的问题。Reasoning RL 的长尾来自序列长度，Agent RL 的长尾来自交互轮数。这是完全不同的解法空间。

### 三、权重同步优化

| 方案 | 论文 | 核心思路 | 加速 |
|------|------|----------|------|
| NCCL Streaming Plugin | AgentRL (清华) | 分桶流式broadcast | 训推并行 |
| SparseRL-Sync | Scitix | 只传<1%变化的参数 | 32-100x带宽减少 |
| TensorHub | (阿里/HKUST) | Reference-oriented + 级联转发 | 6.7x GPU stall减少 |
| Delta Weight Sync | slime | 稀疏编码增量 | 97%带宽减少 |
| Relay Workers | Laminar | CPU中继层RDMA广播 | 近零GPU开销 |
| ROSE Cross-Cluster | ROSE (阿里/HKUST) | 异步relay+稀疏coordinate格式 | 跨DC 20s (32B) |

**关键洞察**: SparseRL-Sync 和 slime 独立发现了同一个现象——RL fine-tuning 每步只改动 <1% 的 BF16 参数。这是 RL 训练的固有稀疏性，可以被系统性利用。

### 四、推理加速 for RL

| 方案 | 论文 | 核心思路 | 加速 |
|------|------|----------|------|
| SPEC-RL (Speculative Rollout) | (厦大/蚂蚁) | 用历史trajectory做draft | 2-3x (最高2.88x) |
| SpecActor | SGLang PR#22520 | M:N解耦投机解码 | 3.16x |
| Seer Grouped Spec Decoding | Seer | 同prompt多response做分组验证 | 含在整体2.04x |
| Tree Training (Prefix Reuse) | (字节) | 共享prompt前缀KV cache | - |
| Schedule-Level Prefix Reuse | (港科大/HKUST) | 前缀forward一次，后缀microbatch循环 | 4.395x |
| Continuum (KV Cache TTL) | (Berkeley) | KV cache加过期时间保留 | 8x JCT |
| CUDA Graph Recapture | SGLang PR#27140 | 权重更新后重建CUDA graph | - |

**关键洞察**: SPEC-RL 的思路极其巧妙——RL 训练中连续epoch的输出高度相似，直接复用上一轮的token序列作为draft。这比传统投机解码（需要额外draft model）零成本。

### 五、Prefix/KV Cache 管理 for Agent RL

| 方案 | 论文 | 核心思路 | 加速 |
|------|------|----------|------|
| RolloutKV | SGLang #24781 | radix cache locking for RL | 1.97x prefill |
| Continuum TTL | (Berkeley) | 为multi-turn agent保留KV cache | 8x JCT |
| Schedule-Level Prefix Reuse | (HKUST) | 训练时一次forward prefix | 4.395x |
| Tree Training | (字节) | 共享prefix tree | - |

### 六、资源弹性与调度

| 方案 | 论文 | 核心思路 | 加速 |
|------|------|----------|------|
| ROSE (Serving GPU复用) | (阿里/HKUST) | 推理闲置GPU做RL rollout | 1.3-3.3x |
| Sleep/Wake | VeRL/SGLang | GPU时分复用推理和训练 | - |
| Suspend-to-Destroy | ROLL Co-Design | 立即回收闲置计算 | - |
| Cooperative Elasticity | ROSE | 动态admission + preemption | SLA保证 |

### 七、Trajectory 质量优化（减少无效rollout）

| 方案 | 论文 | 核心思路 | 效果 |
|------|------|----------|------|
| TSR (Tree Search Rollout) | (Siemens) | 树搜索构建高质量trajectory | +15% success |
| DARTS (Distribution-Aware) | (北大) | 偏向简洁confident的rollout | 1.77x |
| StepPO | (中科大) | step-level MDP建模 | 更快收敛 |
| Cross-Policy Sampling | AgentRL | 多版本策略同时采样 | 更高多样性 |

### 八、Rollout-as-a-Service 架构

| 方案 | 论文 | 核心思路 | 特点 |
|------|------|----------|------|
| ProRL Agent (NVIDIA) | (2026) | 黑盒agent harness + HTTP gateway | Token-faithful trajectory |
| RollArt | (未获取) | 解耦基础设施 | - |
| AgentRL Controller | (清华) | Go-based 10K并发 | 多轮session管理 |
| ROLL Co-Design | (腾讯) | 统一编排平台 | Multi-agent |

---

## 关键未解决问题

1. **Multi-turn KV Cache Lifecycle**: agent每轮生成后等环境反馈，KV cache该保留多久？
   - Continuum 提出 TTL 方案，但是静态的
   - 需要: 动态的、基于预测的保留策略

2. **Step-Level Credit Assignment + System Co-design**: 
   - StepPO/Turn-PPO 等算法在算法层面做step-level优化
   - 但没有人把它和系统层面的partial rollout/early termination结合
   - 如果我们能预测某个step会导致低reward，是否可以提前abort？

3. **Speculative Rollout for Multi-Turn**:
   - SPEC-RL 只做了single-turn
   - Multi-turn agent的每一轮都可能复用上一epoch的trajectory
   - 需要: turn-level speculative verification

4. **Environment-Aware Scheduling**:
   - 所有方案都把环境当黑盒
   - 但环境响应时间可预测（编译=慢，ls=快）
   - 需要: 基于环境类型的优先级调度

5. **联合优化 Algorithm × System**:
   - 算法人做credit assignment，系统人做调度
   - 没有人把两者统一考虑
   - 如果advantage estimation能指导调度决策？

---

## 数据点汇总

- RL训练87%时间在rollout（Kimi团队观察）
- RL每步只改<1% BF16参数（SparseRL-Sync / slime 独立发现）
- 同prompt多response有大量重复前缀（Schedule-Level Prefix Reuse: 4.395x）
- 长尾latency占总时间72-94%（Seer观察）
- GPU idle率从74%降到3.37%（SortedRL）
- Multi-turn agent的环境等待时间创造了天然的weight sync窗口
