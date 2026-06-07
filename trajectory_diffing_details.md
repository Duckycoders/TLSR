# Trajectory Diffing: 实际可行性分析

## 核心问题

Trajectory Diffing 的关键是判断 "一个 turn 是否依赖于之前被 reject 的 turn"。

标准 TLSR: reject at turn k → 放弃 k+1..N
Trajectory Diffing: reject at turn k → 检查 k+1..N 中哪些不依赖于 k

## 两种依赖类型

### 类型 1: Action 依赖 (影响 generation)
"我生成什么 action 取决于之前发生了什么"

例子:
- T3: edit main.py → T7: 基于 T3 的错误信息决定怎么修
- 这里 T7 的 ACTION 依赖于 T3 的结果

### 类型 2: Environment 依赖 (影响 env response)
"即使我的 action 相同，但因为之前改了文件，env 返回不同内容"

例子:
- T3: edit main.py → T5: pytest (同样的命令，但结果不同因为 main.py 变了)
- 这里 T5 的 ACTION 不依赖于 T3（总是 "pytest"），但 ENV RESPONSE 依赖

## 实际的 dependency graph

典型 SWE-Bench coding agent trajectory:

```
T0: ls (explore) ─── 无依赖
T1: cat file (read) ─── 无依赖
T2: <reason> ─── 依赖 T0, T1 的 env response
T3: edit file ★ ─── 依赖 T2 的推理 [REJECT: policy改了]
T4: cat file (verify) ─── Action无依赖，Env依赖 T3
T5: pytest ─── Action无依赖，Env依赖 T3 (因为 file 变了)
T6: cat error.log ─── Action无依赖，Env依赖 T5 (间接依赖 T3)
T7: <reason> ─── 依赖 T6 的 env response
T8: edit file ★ ─── 依赖 T7 [REJECT: policy改了]
T9: pytest ─── Action无依赖，Env依赖 T8
T10: verify ─── Action无依赖，Env依赖 T8
T11: git commit ─── Action无依赖，Env可能依赖 T3+T8 (changed files)
T12: pytest -v ─── Action无依赖，Env依赖 T3+T8
T13: <report> ─── 依赖所有之前的 env responses
T14: done ─── 无依赖
```

## 可利用的模式

### Pattern A: "Fixed-command turns" (Action 可复用)
这些 turns 的 model generation 是固定命令：
- `ls`, `cat`, `pytest`, `git status`, `git commit`
- 不管之前发生了什么，model 都会生成相同的 action
- **可以跳过 generation**（省 ~800ms）
- 但不一定能跳过 env execution

### Pattern B: "State-independent tests" 
某些 test 命令虽然结果依赖于代码状态，但：
- 如果我们要的是 "看看新代码能不能通过测试"
- 那么即使 env response 不同，我们仍然需要执行
- 但 generation 时间（生成 "pytest" 这几个 token）可以省掉

### Pattern C: "Fully independent turns"
真正不依赖于任何 rejected turn 的操作：
- 在 rejected turn 之前的所有 turns（已在 standard TLSR 中处理）
- 与 rejected turn 操作不同文件/不同功能的 turns
- "收尾" 操作（`done`, 某些 `git` 操作）

## 量化分析

对典型 SWE-Bench trajectory (15 turns, 2 edits rejected):

| 方法 | Actions skipped | Env calls skipped | Gen saved | Env saved |
|------|----------------|-------------------|-----------|-----------|
| Standard TLSR | 3/15 | 3/15 | 2400ms | 6000ms |
| Diffing (action only) | 10/15 | 3/15 | 8000ms | 6000ms |
| Diffing (action + safe env) | 10/15 | 5/15 | 8000ms | 10000ms |

## 实现复杂度

### Simple version (推荐先做)：
- 维护一个 "affected files/state" set
- Turn 被 reject 时，标记它修改的文件
- 后续 turn 如果 action 是固定命令 AND 不读取 affected files → 可以复用 action
- 如果 action 复用但 env 可能不同 → 仍然执行 env

### Advanced version (future work)：
- 构建完整的 dependency graph (file-level tracking)
- 用 attention pattern 估计 context sensitivity
- 对 "structurally similar" trajectories 做 batch diffing

## 关键限制

1. **思考 turns 几乎总是 context-sensitive**: LLM 的推理步骤会引用之前所有信息
2. **Env response 依赖传播**: 一个 rejected edit 影响所有后续 read/test 的结果
3. **只有 "fixed command" turns 真正受益**: 这些在 coding agent 中约占 40-60%

## 结论

Trajectory Diffing 的主要价值是 **在 rejection 之后仍然省掉 "固定命令" 的 generation 时间**。
这虽然不能省 env calls，但 800ms/turn × 7 extra turns = 5600ms additional savings。
相对于 standard TLSR 的 8400ms savings (3 turns × 2800ms)，这是 67% 的额外提升。

总计: Standard TLSR ~2x → Trajectory Diffing ~3x (on this example)

## 这会是一篇单独的论文吗？

可能不够。更适合作为 TLSR 论文的一个 extension section。
核心贡献仍然是 TLSR 本身（turn-level verification + env determinism）。
Trajectory Diffing 是 "cherry on top" — 增加 reuse 但增加实现复杂度。
