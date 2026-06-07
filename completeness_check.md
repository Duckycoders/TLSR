# 研究完整性自检

## 已覆盖的角度 ✓

1. ✓ 技术全景 (8 大方向, 30+ 方案, 40+ 论文)
2. ✓ TLSR 理论 (CLT, bias bounds, scaling)
3. ✓ 修正因素 (correlation, switch, drift, MoE)
4. ✓ 实现路径 (SGLang /v1/score, VeRL compute_log_prob)
5. ✓ 代码原型 (Python + JS, 可运行仿真)
6. ✓ 集成设计 (VeRL agent loop, ~130 行改动)
7. ✓ Failure modes (5 种 + mitigations)
8. ✓ Scaling 分析 (7B → 70B → 405B)
9. ✓ 经济性 ($67K savings for 70B training)
10. ✓ Reviewer Q&A (10 个质疑 + 回应)
11. ✓ 与所有现有方案的 positioning
12. ✓ 算法联合设计 (GRPO/PPO/DAPO)
13. ✓ Trajectory Diffing (extension)
14. ✓ EPPWS (idle time utilization)
15. ✓ 三层 Compute Reduction 架构
16. ✓ Verification throughput 优化
17. ✓ RFC 草稿 (VeRL GitHub ready)
18. ✓ 数据源 (SWE-ZERO-12M, TRL hook)
19. ✓ 真实 tool usage 数据 (CodeScout)
20. ✓ SO-PPO 理论联系
21. ✓ Cross-Epoch Adaptive (今天的论文) 互补性
22. ✓ Deterministic inference (SGLang)

## 可能的盲点 / 未来可深入的方向

1. **Actual end-to-end experiment**: 需要 GPU 跑一次 VeRL + TLSR
   - 这是论文接受的关键
   - 没有 GPU 只能做理论 + 离线分析

2. **Multi-node weight sync timing**: 
   - TLSR 的 verify 需要 new weights
   - 如果 weights 还没 sync 完就开始 verify → 用旧 weights verify → 可能 incorrect
   - 需要确保 verify 在 weight sync 之后
   - 这与 EPPWS 有交互

3. **Curriculum learning interaction**:
   - 如果训练 curriculum 改变了 prompt 分布
   - 某些 prompt 可能从 cache 中消失（被新 prompt 替换）
   - 新 prompt 没有 cache → cold start
   - 解决: 预热机制 (第一次见到新 prompt 正常 rollout, 之后才 verify)

4. **Reward hacking detection**:
   - 如果 TLSR 让某些 "always-correct" trajectories 被反复复用
   - 模型可能过拟合这些特定路径
   - 解决: POPO 的 zero-variance 过滤 + 强制 diversity

5. **Comparison with APRIL (partial completion)**:
   - APRIL: 多发 1.5x prompts, 够了就 abort 剩余
   - TLSR: 验证旧数据, 不够才生成
   - 两者能否结合? TLSR 先 verify → 不够的用 APRIL 补?

6. **Formal convergence proof**:
   - 当前有 bias bound (O(ε²))
   - 但没有完整的 convergence rate 证明
   - 可能需要: TLSR-SGD 的 convergence rate vs vanilla SGD
   - 这是一个理论贡献方向

7. **Adaptive lenience tuning**:
   - 当前 lenience 是固定的
   - 最优: 根据当前 KL 动态调整
   - 训练初期 KL 大 → 收紧 lenience (避免 false accept)
   - 训练后期 KL 小 → 放松 lenience (maximize reuse)

8. **Integration with LoRA/QLoRA**:
   - 如果训练用 LoRA adapter → 只有 adapter 参数变
   - 这意味着 weight change 更 sparse → TLSR acceptance 更高
   - 但 verify 可能需要 merge adapter → 额外开销

## 什么是 "enough" 做一个贡献?

### 选项 A: 技术报告 (ArXiv preprint)
需要: 理论 + 仿真 + 离线分析 ← 我们已有！
不需要: End-to-end GPU 实验
适合: 快速占坑, 建立 priority

### 选项 B: Workshop paper (NeurIPS/ICML workshop)
需要: 理论 + 小规模实验 (1B model, simple task)
可以用 CPU: Qwen3-0.6B + calculator env
4-6 pages

### 选项 C: Full conference paper
需要: End-to-end 实验 on SWE-Bench (7B+ model, 多 epoch)
需要 GPU: 至少 1-4 × H100 for 几天
8-10 pages

### 选项 D: Open-source contribution
需要: 实现代码 + PR to VeRL/SGLang
不需要论文
Impact: 直接让社区用上

## 推荐路径

1. 先做 D (PR to VeRL) — 最快见成效，建立社区声誉
2. 同时写 A (ArXiv preprint) — 占坑 + 吸引合作者
3. 找到有 GPU 的合作者 → 做 C (full paper)
