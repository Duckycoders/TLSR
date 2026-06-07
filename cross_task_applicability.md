# TLSR 跨任务类型适用性分析

## 任务类型分类

| 任务类型 | 代表 benchmark | 环境确定性 | Avg turns | Env latency | TLSR 适用性 |
|----------|---------------|-----------|-----------|-------------|------------|
| Coding (SWE-Bench) | SWE-Bench, CodeArena | 高 (85%+) | 15-25 | 150ms avg | ★★★★★ |
| Math reasoning | GSM8K, MATH | N/A (single-turn) | 1 | 0ms | ★ (用 SPEC-RL) |
| Multi-hop QA/Search | HotpotQA, NQ | 中 (搜索 API) | 5-10 | 500ms | ★★★ |
| Web navigation | WebArena, OSWorld | 低 (动态页面) | 10-30 | 2-5s | ★★★ |
| GUI interaction | OSWorld, AndroidWorld | 低 (screenshot-based) | 5-15 | 1-3s | ★★ |
| Scientific research | ScienceAgent | 中 | 10-20 | 5-30s | ★★★★ |
| Data analysis | TableBench | 高 (SQL/pandas) | 5-10 | 200ms | ★★★★ |

## 详细分析

### ★★★★★ Coding (SWE-Bench)
- **环境确定性**: 极高 — 文件操作、grep、sed 全部确定性
- **Tool 分布**: 90%+ 是 rg/cat/sed/find（快速+确定性）
- **Turn 结构**: 高度模板化（explore → edit → test → fix）
- **TLSR 优势**: 全部三重价值（加速 + env skip + diversity）
- **预期加速**: 2.5-3x

### ★★★★ Scientific Research / Data Analysis
- **环境确定性**: 高 — SQL 查询、pandas 操作、matplotlib 绑图
- **Tool 分布**: 结构化查询 + deterministic computation
- **Turn 结构**: 探索 → 假设 → 验证 → 报告
- **TLSR 优势**: env calls (SQL) 很确定，generation 是主要开销
- **预期加速**: 2-2.5x

### ★★★ Web Navigation / Multi-hop Search
- **环境确定性**: 中等 — 搜索结果可能变化，但 within session 稳定
- **Tool 分布**: search API + page parse（部分确定性）
- **Turn 结构**: 搜索 → 阅读 → 决策 → 下一步
- **TLSR 优势**: generation savings 仍然有效，env skip 有限
- **限制**: 搜索结果可能随时间变化 → 不能 skip env 对 search calls
- **解决**: 只对 "parse" 和 "decision" turns skip env，"search" turns 重新执行
- **预期加速**: 1.5-2x

### ★★ GUI Interaction
- **环境确定性**: 低 — screenshot 每次不同，状态复杂
- **Tool 分布**: click/type/scroll + screenshot observe
- **Turn 结构**: observe → decide → act → observe
- **TLSR 限制**:
  - 即使 agent 做相同 action，GUI 状态可能不同（动画、定时器）
  - Screenshot observation 必须重新获取
  - 主要只能 skip generation（不能 skip env）
- **TLSR 的 partial 价值**: 
  - "决策" turns (click/type) 的 generation 可以 verify+reuse
  - 但 "观察" turns (screenshot → describe) 需要 fresh
- **预期加速**: 1.3-1.5x (only generation savings for action turns)

### ★ Single-Turn Math/Reasoning
- **不适用 TLSR** — 因为只有 1 turn
- 用 SPEC-RL 代替（token-level）
- 或者: 对 multi-step reasoning (with tool use), TLSR 适用
  - e.g., 用 Python 计算器的数学推理: 确定性 env + multi-turn → ★★★★

## Web Agent 的特殊考虑

WebArena/OSWorld 场景下:
1. 页面加载需要 2-5s（env latency 大）
2. 页面内容可能变化（non-deterministic）
3. 但 agent 的 ACTION (click(x,y), type("hello")) 通常稳定

TLSR 在 web agent 中的变体:
- 不 skip env execution（页面必须真正加载）
- 但 skip generation（agent 决策 5ms vs 生成 3000ms for VLM）
- 由于 VLM generation 很慢（处理 screenshot），savings 反而更大!

```
Web agent turn cost:
  Generation (VLM process screenshot + generate action): 3000ms
  Environment (page load): 3000ms
  Total: 6000ms

TLSR verify (prefill check on action tokens only): 20ms
TLSR env (must re-execute): 3000ms
TLSR total for accepted turn: 3020ms

Savings per accepted turn: 6000 - 3020 = 2980ms (50%)
Even without env skip, TLSR saves 50% per turn for web agents!
```

## 对 GUI Agent (VLM) 的特殊机会

GUI/VLM agent 有一个独特特性：
- Generation 包括处理 screenshot (大量 visual tokens)
- 如果 screenshot 没变 → 不需要重新处理!
- TLSR 可以利用: 如果 env state 确定性（同样的操作序列 → 同样的页面）
  → 连 screenshot observation 都可以 skip!

但这要求:
1. 所有之前的 actions 都被 accept (确定性 env → same page)
2. 没有外部变化 (no time-dependent elements, no network changes)
3. 这在 isolated sandbox 中可能成立 (WebArena's docker containers)

## 最终推荐

### 立即可做 (highest impact):
1. **Coding agent** (SWE-Bench) — 完美场景，85%+ 确定性
2. **Data analysis** — 类似 coding，SQL/pandas 确定性

### 有价值但需要 careful design:
3. **Search/QA agent** — 分离 search (re-execute) vs parse (reuse)
4. **Scientific agent** — 实验可能非确定性，分析确定性

### 长期/需要 VLM 支持:
5. **Web agent** — skip generation only, 50% savings from VLM speedup
6. **GUI agent** — 在 sandbox 中可能 work with full env skip

## 论文实验建议

Primary: SWE-Bench Lite (coding) — 最高 impact，最容易展示
Secondary: WebArena (web) — 展示 VLM 场景下 generation-only savings
Ablation: 不同确定性级别的 env 对 TLSR 的影响
