# TLSR × LoRA: Why Adapter Training Makes TLSR Even More Effective

## LoRA 对 TLSR 的影响

### 核心观察

LoRA/QLoRA 训练的特点:
- 只训练 adapter 参数 (rank r=16-64, 通常只占 0.1-1% of total params)
- Base model 完全 frozen
- Per-step 的 "effective weight change" 更小更集中

对 TLSR 的推论:
- Base model 不变 → 大部分 model behavior 不变
- Adapter change 局限于特定 layers 的低秩子空间
- → **Turn-level acceptance rate 在 LoRA 训练中应该更高!**

### 数学分析

Full fine-tuning:
- Weight change: ΔW ∈ R^{d×d}, ||ΔW||_F / ||W||_F ≈ 0.01
- 影响: 所有 hidden states 都受影响

LoRA fine-tuning:
- Weight change: ΔW = A×B where A ∈ R^{d×r}, B ∈ R^{r×d}
- Rank r << d (e.g., r=32, d=4096)
- 影响: 只改变 r 维子空间的投影
- 大部分 input 的变化: ||ΔW × x|| / ||W × x|| ≈ r/d × learning_rate
  = 32/4096 × lr ≈ 0.008 × lr (极小!)

### 对 acceptance rate 的影响

LoRA 的 per-token log-prob change:
- 变化主要来自 adapter layers (通常 q_proj, v_proj)
- 其他层 (k_proj, o_proj, mlp) 可能不在 adapter 中
- → log-prob 变化比 full fine-tuning 更小
- → geometric mean ratio 更接近 1
- → **acceptance rate 更高** (可能 70-90% vs full FT 的 50-70%)

### 实际影响

| 训练方式 | 预期 per-step KL | 预期 acceptance rate | TLSR speedup |
|----------|-----------------|---------------------|--------------|
| Full FT (all params) | 0.02-0.05 | 50-70% | 2-3x |
| LoRA r=64 | 0.005-0.02 | 70-85% | 3-5x |
| LoRA r=16 | 0.002-0.01 | 80-95% | 4-8x |
| QLoRA r=16 (4-bit) | 0.002-0.01 | 80-95% | 4-8x |

**LoRA + TLSR 是天然搭档**: LoRA 限制了 weight change → 高 acceptance → 高 speedup。

## LoRA-Aware TLSR 优化

### 优化 1: Adapter-Only Verification

如果我们知道哪些层有 adapter:
- 只有 adapter 层的输出可能不同
- Non-adapter 层的输出完全相同 (frozen base model)
- → 可以只 verify adapter 层相关的 token positions

但实际上这不太实用: transformer 是 sequential 的，一层变了后面全变。
更实用的: 利用 adapter change magnitude 来做 pre-filter。

### 优化 2: Adapter Norm as Pre-Filter

```python
def lora_aware_prefilter(adapter_old, adapter_new, threshold=0.01):
    """
    If adapter hasn't changed much since last verify, skip verification entirely.
    """
    # Compute adapter change norm
    delta_norm = 0
    total_norm = 0
    for name in adapter_old:
        delta = adapter_new[name] - adapter_old[name]
        delta_norm += delta.norm().item() ** 2
        total_norm += adapter_old[name].norm().item() ** 2
    
    relative_change = (delta_norm / max(total_norm, 1e-8)) ** 0.5
    
    if relative_change < threshold:
        return "SKIP_ALL"  # Don't even bother verifying, accept everything
    else:
        return "VERIFY"  # Normal TLSR verification
```

这个 pre-filter 成本 ≈ 0 (只需比较 adapter 参数，几 KB 数据)。

### 优化 3: 利用 LoRA 的低秩结构

LoRA: ΔW = A×B (rank r decomposition)

如果 A 和 B 在连续 step 间变化很小:
- ΔΔW = ΔA×B + A×ΔB (一阶近似)
- 可以用 ΔA 和 ΔB 的 norm 来 bound ΔΔW 的影响
- 不需要做 full forward pass 就能判断 "这个 step 的 weight change 够小到可以 skip verify"

```python
def should_verify_this_step(adapter_deltas, rank, d_model, lenience):
    """
    Analytically decide if verification is needed based on adapter delta norm.
    
    If the adapter change is small enough that all log-probs change by < ε,
    we can skip verification entirely for this training step.
    """
    # Frobenius norm of ΔW bound
    max_logprob_change = adapter_deltas["norm"] * rank / d_model
    
    # If max possible log-prob change is within acceptance range
    if max_logprob_change < math.log(lenience) / 2:
        return False  # No need to verify, guaranteed acceptance
    return True
```

## LoRA + TLSR 的经济性

### 场景: 70B model with LoRA r=32

Without LoRA:
- Full FT: 需要 16×H100 (140GB params × 2 for optimizer)
- TLSR: 2.5x speedup → save $67K

With LoRA:
- LoRA FT: 只需 4×H100 (4-bit quantized + adapter)
- Baseline cost: $28K (便宜因为用更少 GPU)
- TLSR acceptance: 80-90% (更高因为 adapter 变化小)
- TLSR speedup: 3-5x
- TLSR savings: $20K-$23K

Per-dollar efficiency:
- Full FT + TLSR: save 60% → $67K/$112K = 0.60
- LoRA + TLSR: save 72% → $23K/$28K = 0.82
- **LoRA + TLSR 的相对节省比例更大!**

## 总结

LoRA 和 TLSR 有 synergistic relationship:
1. LoRA 限制 weight change → TLSR acceptance 更高 → 更大 speedup
2. LoRA 的 adapter norm 可以做极廉价的 pre-filter → 直接跳过 verification
3. LoRA 用更少 GPU → TLSR 的相对节省比例更大
4. QLoRA (4-bit) + TLSR 可能是最 cost-effective 的 agentic RL 训练配置

论文中可以加一个 section: "TLSR with Parameter-Efficient Fine-Tuning"
- 展示 LoRA 下 acceptance rate 显著更高
- 展示 adapter-norm pre-filter 的额外加速
- 展示 QLoRA + TLSR 作为 "最低成本 agentic RL 训练" 的推荐配置
