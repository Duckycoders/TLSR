# TLSR × On-Policy Distillation: Verified Distillation

## 背景: On-Policy Distillation (OPD) in VeRL

OPD 工作流:
1. Student model (小模型) 生成 trajectory
2. Teacher model (大模型) 对同一 trajectory 计算 log-probs
3. Student 用 KL(teacher || student) 或 policy gradient + teacher reward 训练

关键开销:
- Student generation: 快 (小模型)
- **Teacher scoring: 慢** (大模型 forward pass on full trajectory)
- Teacher scoring ≈ 40-60% of OPD wall-clock time

## TLSR 如何加速 OPD

### 观察

如果 student 的 trajectory 在连续 epoch 间没怎么变 (TLSR 的核心假设):
- Teacher 对同一 trajectory 的 scoring 结果也不变!
- 因为 teacher 是 frozen 的 (不训练)
- 同一 input → 同一 teacher log-probs

### 方案: "Verified Teacher Cache"

```
Standard OPD:
  Epoch N: student generates → teacher scores (expensive!) → student trains
  Epoch N+1: student generates → teacher scores (expensive!) → student trains

TLSR-OPD:
  Epoch N: student generates → teacher scores → cache (trajectory + teacher_logprobs)
  Epoch N+1: 
    1. TLSR verify student trajectory (5ms/turn) — using STUDENT's new logprobs
    2. If accepted: reuse cached TEACHER logprobs (zero cost!)
    3. If rejected: regenerate + teacher re-scores (only for rejected turns)
```

### 节省分析

Teacher scoring 成本 (70B teacher, 15-turn trajectory):
- 70B model forward pass on ~1500 tokens: ~500ms
- Per trajectory: 500ms teacher scoring
- With 1000 prompts × 4 responses = 4000 trajectories × 500ms = 2000s = 33 min

TLSR 在 OPD 中的节省:
- 60% turns accepted → 60% teacher scoring skipped
- 节省: 60% × 33 min = 20 min per epoch
- 对于 50 epoch 训练: 20 × 50 = 1000 min = 16.7 hours saved

### 额外好处: Student Verification 更便宜

TLSR verification 用的是 student model (小模型):
- Student = 4B model
- Verification = 4B forward pass ≈ 2ms/turn (更快!)
- Teacher scoring = 70B forward pass ≈ 500ms/trajectory

所以 TLSR 在 OPD 中的 verify/score ratio 更优:
- 2ms (student verify) vs 500ms (teacher score) = 0.4% ratio
- 比 standard TLSR (5ms vs 800ms = 0.6%) 还好!

### 理论正确性

Teacher 是 frozen 的 → teacher logprobs 是 trajectory 的确定性函数:
- 同一 trajectory → 同一 teacher logprobs (数学上精确!)
- TLSR 验证 student trajectory 没变 → teacher logprobs 也没变
- **Teacher cache 是 EXACT (零 approximation error)**

这比 standard TLSR 的理论更强:
- Standard TLSR: student-to-student verification (slight off-policy possible)
- OPD TLSR: teacher logprobs reuse (EXACT, no approximation at all)

### 实现

```python
class TLSROPDEngine:
    """TLSR for On-Policy Distillation: cache teacher logprobs."""
    
    def __init__(self, student_engine, teacher_model):
        self.tlsr = TLSREngine()  # Standard TLSR for student verification
        self.teacher_cache = {}    # prompt_hash → teacher_logprobs
        self.teacher = teacher_model
    
    def rollout_and_score(self, prompt_ids, epoch):
        # Phase 1: Standard TLSR for student trajectory
        result = self.tlsr.rollout(
            prompt_ids, 
            score_fn=self.student_score,
            generate_fn=self.student_generate,
            env_fn=self.env,
            epoch=epoch,
        )
        
        # Phase 2: Teacher scoring (with cache!)
        key = hash(tuple(result["context"]))  # hash the EXACT trajectory
        
        if key in self.teacher_cache:
            # Teacher logprobs cached AND trajectory is same → exact reuse!
            teacher_logprobs = self.teacher_cache[key]
        else:
            # Need fresh teacher scoring
            teacher_logprobs = self.teacher.compute_log_prob(
                result["context"], 
                result["turns"]
            )
            self.teacher_cache[key] = teacher_logprobs
        
        result["teacher_logprobs"] = teacher_logprobs
        return result
```

### 加速总结 (OPD scenario)

| Component | Without TLSR | With TLSR | Savings |
|-----------|-------------|-----------|---------|
| Student generation | 100% | 40% (60% skipped) | 60% |
| Teacher scoring | 100% | 40% (60% cached) | 60% |
| Environment calls | 100% | 15% (85% deterministic skipped) | 85% |
| Student verification | 0% | 0.4% overhead | -0.4% |
| **Total** | **100%** | **~35%** | **~3x speedup** |

OPD 中 TLSR 的加速比 standard RL 更大 (3x vs 2.5x):
- 额外节省: teacher scoring (50% of OPD time) 也被 cache
- 且 teacher cache 是 exact (零 error)

## 这是另一个论文方向吗?

可以是 TLSR 论文的一个 application section:
"Section 5.X: Application to On-Policy Distillation"
- 展示 TLSR 自然扩展到 OPD
- Teacher cache 的 exactness 比 standard TLSR 更强
- 3x speedup for OPD (比 pure RL 的 2.5x 更好)

或者作为 VeRL 的一个 PR: 在 OPD pipeline 中添加 TLSR teacher cache。
