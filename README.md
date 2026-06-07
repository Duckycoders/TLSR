# Agentic RL Rollout Acceleration Research

## TL;DR

**TLSR (Turn-Level Speculative Rollout)** — 一种新的系统优化方法，通过在 turn 粒度验证缓存的 trajectory 来跳过 multi-turn agentic RL 中大量重复的 generation + environment execution。

**预期加速**: 2.5x 单独使用；5-7x 结合 prompt filtering 和 system overlap。

**独特性**: 无 prior work 在 turn 粒度做 speculative verification for agentic RL。

**可行性**: SGLang 已有 `/v1/score` endpoint，VeRL 已有 agent loop 基础设施。

**附加发现**: TLSR 隐式保护 output diversity，mitigate Advantage Collapse。

## Quick Start

- **跑实验**: `colab_validation.py` — Colab free tier 即可运行的最小验证
- **看代码**: `tlsr_minimal.py` — 130 行 production-ready 实现
- **论文草稿**: `paper_introduction_draft.md` — camera-ready style intro
- **提 PR**: `verl_rfc_draft.md` — 可直接发到 VeRL GitHub 的 RFC
- **理论**: `convergence_theory.js` — 收敛证明 + diversity 分析

## Installation

```bash
pip install -e .          # Install tlsr package locally
pip install -e .[dev]     # With test dependencies
```

## Usage

```python
from tlsr import TLSREngine, TLSRConfig

engine = TLSREngine(TLSRConfig(lenience=1.2))

for epoch in range(20):
    for prompt in prompts:
        result = engine.rollout(
            prompt_ids=prompt,
            score_fn=sglang.compute_log_prob,
            generate_fn=sglang.generate,
            env_fn=env.step,
            epoch=epoch,
        )
    print(engine.stats)  # Shows accept rate + speedup
```

Run simulations (no GPU needed):
```bash
node simulation.js           # Monte Carlo acceptance simulation
node convergence_theory.js   # Convergence + diversity analysis
node paper_figures_data.js   # Generate paper figure data
```

---

## 关键数字

| 指标 | 值 | 来源 |
|------|-----|------|
| RL 训练中 rollout 占比 | 87% | Kimi team |
| RL 每步权重变化 | <1% | SparseRL-Sync |
| Token reuse rate (SPEC-RL) | 66% | SPEC-RL paper |
| TLSR verification cost | ~5ms/turn | Prefill 80 tokens |
| Generation cost | ~800ms/turn | 80 tokens decode |
| Env execution (coding) | ~150ms/turn | CodeScout data |
| PPO clip tolerance | ε=0.2 | Standard |
| TLSR max bias (99%ile) | 0.079 | Our simulation |
| SWE-Bench cache memory | 0.18 GB | Our analysis |

---

## 文件索引

### 研究笔记
| 文件 | 内容 |
|------|------|
| `research_notes.md` | 技术全景 taxonomy (8 方向 30+ 方案) |
| `new_findings_june2026.md` | 2026年6月最新论文 (Libra, POPO, EvoTrainer) |
| `today_papers_20260605.md` | 今天的论文 (Cross-Epoch Adaptive, RL Excursions) |
| `supplementary_findings.md` | MoE 适配, Quick-check, Entropy 收敛 |
| `data_sources.md` | 可用的公开 trajectory 数据集 |
| `empirical_parameters.md` | 从文献校准的 TLSR 参数 |

### 创新提案
| 文件 | 内容 |
|------|------|
| `innovation_proposals.md` | 5 个创新方向 (TLSR, EPPWS, AGCR, Sparse, SpecAgent) |
| `deep_thoughts.md` | 元问题 + Trajectory Diffing + World Model |
| `trajectory_diffing_details.md` | Diffing 的详细可行性分析 |
| `unified_hierarchy.md` | 三层 Compute Reduction 架构 |
| `idle_time_framework.md` | 环境等待时间利用的统一框架 |
| `algorithm_codesign.md` | GRPO/PPO/DAPO × TLSR 联合设计 |

### 理论分析
| 文件 | 内容 |
|------|------|
| `theoretical_analysis.js` | CLT 理论框架 |
| `critical_analysis.js` | 修正因素 (correlation, switch, drift) |
| `quality_and_diffing_analysis.js` | 训练质量保证 + Diffing 仿真 |
| `tlsr_soppo_theory.md` | TLSR × SO-PPO 联合理论 |
| `failure_modes.md` | 5 种 failure mode + mitigations |
| `scaling_analysis.md` | 不同模型规模下的表现 |
| `revised_speedup_estimate.md` | 基于真实数据的修正加速估算 |

### 实现代码
| 文件 | 内容 |
|------|------|
| `tlsr_prototype.py` | Python 原型 (类设计 + 算法) |
| `tlsr_verl_integration.py` | VeRL agent loop 集成设计 |
| `tlsr_validation_experiment.py` | CPU-only 实验设计 (Qwen3-0.6B) |
| `tlsr_data_hook.py` | TRL GRPO trainer 数据收集 hook |
| `trajectory_cache.py` | 内存高效的 trajectory cache |
| `simulation.js` | Monte Carlo 仿真 v1 |
| `simulation_v2.js` | 时间分析 + EPPWS + AGCR |

### 实施方案
| 文件 | 内容 |
|------|------|
| `sglang_scoring_api_rfc.md` | SGLang batch scoring API RFC |
| `sglang_score_discovery.md` | SGLang /v1/score 已存在的分析 |
| `conclusions.md` | 行动建议排序 |
| `final_summary.md` | 论文 pitch + 引用清单 |

---

## 下一步行动 (优先级排序)

### 如果你有 2 天时间（无 GPU）:
1. Fork SGLang → 读 `/v1/score` 的实现代码
2. 理解它是否支持 batch + prefix cache
3. 写一个 issue/RFC 讨论 TLSR use case

### 如果你有 1 周时间（无 GPU）:
1. 上述 + 实现 `tlsr_data_hook.py` 与 TRL 的集成
2. 用 Qwen3-0.6B 在 CPU 上训练小规模 GRPO
3. 收集 per-epoch trajectory data
4. 计算真实 acceptance rate → 验证理论

### 如果你有 2 周时间（有 GPU access）:
1. End-to-end: VeRL + SGLang + TLSR 在 SWE-Bench 上
2. 对比 baseline GRPO vs TLSR-GRPO
3. 写 technical report / 短论文

### 如果想贡献开源:
1. SGLang: 改进 `/v1/score` for RL use case (batch, priority)
2. VeRL: 在 agent loop 中添加 trajectory caching + verification
3. TRL: 添加 TLSR-aware GRPO trainer variant
