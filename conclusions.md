# TLSR 可行性结论 & 行动建议

## 核心结论

### TLSR 的加速效果强度取决于环境确定性

| 环境类型 | 确定性 | 占比 (SWE-Bench) | TLSR 节省 |
|----------|--------|-----------------|-----------|
| file read/write | 100% | 30% | 全部 |
| grep/find | 100% | 15% | 全部 |
| pure python (无随机) | ~100% | 10% | 全部 |
| git commands | 99% | 10% | 几乎全部 |
| pytest (固定seed) | 95%+ | 15% | 大部分 |
| pip install | 80%+ | 5% | 可能 |
| network requests | <50% | 5% | 不适用 |
| time-dependent | 0% | 5% | 不适用 |
| docker build | 90% | 5% | 大部分 |

**结论**: SWE-Bench/coding 类任务中 ~85% 的工具调用是确定性的 → TLSR 在这个场景下有效。

### 真实 speedup 估算

在 Moderate 条件下 (KL=0.03, switchProb=5%, correlation=0.3):
- E[accepted turns] = 6.5/15
- 考虑 85% 工具确定性: E[env savings] = 6.5 × 0.85 = 5.5 turns
- Speedup(generation): 6.5 × 30ms vs 6.5 × 800ms → 不到 2x（因为 rejeted turns 还要重新生成）
- Speedup(with env savings): (6.5 × 30ms + 5.5 × 0ms + 8.5 × 2800ms) vs (15 × 2800ms) 
  = (195 + 0 + 23800) / 42000 = 24000/42000 → **1.75x**

**在 Optimistic 条件下**: **2.69x** (比 SPEC-RL 的 2.88x 低，但 SPEC-RL 不省 env 调用)

### 与现有方法的真实对比

| 方法 | 加速 | 适用场景 | 正交? |
|------|------|----------|-------|
| SPEC-RL | 2-3x | Single-turn reasoning | 是(不同场景) |
| ROLL Flash | 2.2-2.7x | 所有RL | 是(系统层) |
| Seer | 2x | 同步RL | 是(调度层) |
| TLSR (realistic) | 1.75-2.7x | Multi-turn agentic | 与上述正交 |

**TLSR 的真正价值不在于单独的加速倍数，而在于它与所有其他方法正交**。
ROLL Flash做async, Seer做调度, TLSR做turn reuse — 三者可以叠加。

---

## 最终行动建议（按优先级排序）

### 1. [最推荐] 贡献到 SGLang: batch_verify_logprobs API

**为什么**: 
- 这是 TLSR、SPEC-RL、PPO/GRPO log_prob 计算 都需要的基础设施
- SGLang #24119 明确在找人做 RL inner loop 优化
- 不需要 GPU 开发（API 设计 + 单元测试 + 调度逻辑）
- 一旦实现，自然支持 TLSR 作为上层应用

**具体做法**:
1. Fork SGLang
2. 在 `sglang/srt/` 下新增 scoring endpoint
3. 输入: batch of (prompt_tokens, response_tokens)
4. 输出: per-token log_probs
5. 利用 SGLang 已有的 RadixAttention 做 prefix cache
6. PR 到 SGLang + RFC 讨论

### 2. [高价值] 写 TLSR 论文 / Technical Report

- 形式化 Turn-Level Speculative Verification
- CLT 理论分析 (我们已经做了)
- Policy Switch 的影响建模 (我们已经做了)
- 在 recorded trajectory 上做离线分析 (不需要 GPU)
  - 拿 uni-agent/AgentRL 的 training logs
  - 测量真实的 per-turn acceptance rate
  - 验证理论预测

### 3. [可执行] EPPWS 贡献到 AgentRL/Relax

- 纯 Python 调度逻辑，不需要卡
- 在 AgentRL 的 `nccl_tensor_comm.py` 基础上添加 env-aware scheduling
- 或在 Relax 的 controller 层添加

### 4. [入门] SGLang 简单 issue

- #10492 (reduce import time) — 先建立社区信誉
- 然后推进 #24119 的一部分

---

## 工作区文件索引

- `research_notes.md` — 完整技术全景 + 所有论文梳理
- `innovation_proposals.md` — 5 个创新方向详细设计
- `tlsr_prototype.py` — Python 原型代码 (类设计)
- `simulation.js` — 初始仿真 (过于乐观)
- `simulation_v2.js` — 修正仿真 + 时间分析
- `theoretical_analysis.js` — CLT 理论框架 (发现过于乐观)
- `critical_analysis.js` — 关键修正: correlation, switch, drift
- `conclusions.md` — 本文件: 最终结论和行动计划
