# TLSR 投稿策略 & Timeline

## 可用 Deadlines (2026 下半年)

| 会议/Workshop | Deadline | 适合度 | 论文长度 |
|--------------|----------|--------|----------|
| NeurIPS 2026 Workshop | Aug 29, 2026 | ★★★★★ | 4-6 pages |
| COLM 2026 | TBD (通常 July-Aug) | ★★★ | 8 pages |
| EMNLP 2026 | TBD (通常 June) | ★★★ | 8 pages |
| MLSys 2027 | TBD (通常 Oct 2026) | ★★★★★ | 10+ pages |
| ICLR 2027 | TBD (通常 Sep-Oct 2026) | ★★★★★ | 8 pages |
| ArXiv preprint | 随时 | ★★★★★ | Any |

## 推荐策略

### Step 1: ArXiv Preprint (NOW - 2 weeks)

目标: 占坑 + 吸引合作者
需要:
- 理论框架 ✓ (已完成)
- 仿真结果 ✓ (已完成, js simulations)
- Minimal offline analysis (需要 GPU 跑 1 次小实验)
- 4-6 页 technical report

优先行动:
1. 用 Colab free tier 跑 `colab_validation.py` → 获得真实 acceptance rate 数据
2. 写 4 页 report: intro + theory + simulation + offline analysis
3. 提交 ArXiv

### Step 2: NeurIPS 2026 Workshop (Target: Aug 29)

目标: 正式 peer review + 社区 exposure
需要:
- ArXiv preprint 的扩展版
- 至少一个 end-to-end 实验 (需要 GPU access)
  - 最小: Qwen3-4B + ALFWorld + VeRL + TLSR
  - 需要: 8×A100 for ~24 hours
- 4 页 workshop paper

可能的 NeurIPS 2026 workshops:
- "Efficient Systems for Foundation Models"
- "Reinforcement Learning for Language Models"  
- "Scaling Agents" or similar

### Step 3: ICLR 2027 / MLSys 2027 (Target: Sep-Oct 2026)

目标: Full conference paper
需要:
- 完整实验: SWE-Bench + multiple model sizes + ablations
- 需要: 32+ GPU hours
- 8-10 页 full paper

## 论文类型选择

### Option A: Systems paper (MLSys)

Focus: Engineering contribution + speedup numbers
Structure:
1. System design (TLSR + cache + verification pipeline)
2. Implementation in VeRL/SGLang
3. End-to-end benchmarks (SWE-Bench, ALFWorld, WebArena)
4. Ablation: components contribution
5. Scalability analysis

Pros: MLSys loves concrete speedup numbers
Cons: Needs comprehensive benchmarks (expensive)

### Option B: Algorithm + Theory paper (NeurIPS/ICLR)

Focus: Theoretical insight + diversity preservation
Structure:
1. Turn-level verification (algorithm + CLT analysis)
2. Unbiasedness via IS correction (theorem)
3. Diversity preservation (anti-collapse, formal + empirical)
4. Efficient implementation (as enabler)
5. Experiments showing quality improvement (not just speed)

Pros: Stronger novelty claim, broader impact
Cons: Needs to show diversity/quality improvement (harder to claim without SWE-Bench)

### Option C: Workshop paper (NeurIPS Workshop)

Focus: Concise presentation of key insight
Structure:
1. Observation: turn-level similarity in agentic RL (1 page)
2. Method: TLSR algorithm + theory sketch (1.5 pages)
3. Results: simulation + offline analysis (1 page)
4. Discussion: implications + future work (0.5 page)

Pros: Low bar for acceptance, fast turnaround
Cons: Lower prestige, can't later submit to main track (some workshops allow)

## 推荐: ArXiv NOW + Workshop Aug 29

Timeline:
- June 5-12: 写 ArXiv preprint (theory + simulation) 
- June 12-15: 跑 Colab 实验获取 offline acceptance rate 数据
- June 15-20: 提交 ArXiv preprint
- June 20 - Aug 1: 找 GPU access, 跑 end-to-end 实验
- Aug 1-29: 写 workshop paper (with real experiments)
- Aug 29: 提交 NeurIPS workshop

## 实验资源需求

### Tier 1: 完全免费 (Colab)
- Qwen3-0.6B + Calculator task + 5 epochs
- 产出: Acceptance rate curve
- 足够: ArXiv preprint

### Tier 2: 低成本 ($50-100, cloud spot instances)
- Qwen3-4B + ALFWorld + 10 epochs
- 8×A100 for 8 hours ≈ $50-100 (spot pricing)
- 产出: Full training curve + TLSR comparison
- 足够: Workshop paper

### Tier 3: 中等成本 ($300-500)
- Qwen3-8B + SWE-Bench Lite + 20 epochs
- 8×H100 for 48 hours ≈ $300-500
- 产出: Production-level benchmarks
- 足够: Full conference paper

### 获取 GPU 的途径
1. 阿里内部 GPU cluster (如果有 quota)
2. Lambda Labs / Vast.ai spot instances ($1.5-3/hour per H100)
3. 找合作者 (清华/字节 labs 有大量 GPU)
4. Google TPU Research Cloud (申请制, 免费)
5. 学术合作 (找 VeRL/SGLang 的作者合作)
