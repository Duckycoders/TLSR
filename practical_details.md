# TLSR 实践细节: Tool Call 格式 & Tokenizer 问题

## Tool Call 格式的多样性

不同 model family 使用不同的 tool call 格式:

### Qwen3 格式:
```
<tool_call>
{"name": "bash", "arguments": {"command": "ls -la"}}
</tool_call>
```

### Llama3 格式:
```
<|python_tag|>bash(command="ls -la")<|eom_id|>
```

### Claude/Generic 格式:
```
Action: bash
Action Input: ls -la
```

## 对 TLSR 的影响

### 无影响的情况 (most common):
- 训练过程中 model family 不变 → tool call 格式不变
- Cached trajectory 的 token IDs 与当前 model 匹配
- Verification 直接在 token ID 上工作 → 不需要 parse tool call

### 有影响的情况 (rare):
- Model 版本升级 (e.g., Qwen3 → Qwen3.5) 可能改变 special tokens
- Tokenizer vocabulary 变化 → 同一文本 → 不同 token IDs
- 这时 cached trajectory 的 token IDs 完全无效 → cache 需要 invalidate

### 解决方案:
```python
class TLSRCache:
    def __init__(self):
        self.tokenizer_hash = None  # Track tokenizer version
    
    def validate_cache(self, current_tokenizer):
        """Invalidate cache if tokenizer changed."""
        new_hash = hash(current_tokenizer.vocab_size)
        if self.tokenizer_hash != new_hash:
            self.clear()  # Tokenizer changed → clear all cache
            self.tokenizer_hash = new_hash
```

在实践中这极少发生: RL 训练过程中不会换 tokenizer。

## Token ID 精确匹配 vs Text 匹配

TLSR 工作在 token ID 层面 (不是 text 层面):
- 优势: 精确，无 re-tokenization 误差
- 优势: 与 ProRL Agent 的 "token-faithful trajectory" 一致
- 优势: log-prob 计算自然对齐 (position-by-position)

这意味着:
- Cache 存储的是 token_ids + log_probs (不是 text)
- Verification 直接比较 token-level log-probs
- 不需要任何文本解析或工具调用解析

## Environment Response Tokenization

一个 subtle 问题: 环境返回的是 text (e.g., "file.py: class MyClass:")
这个 text 需要 tokenize 后加入 context。

如果相同 env response text → 相同 tokenization → 相同 token IDs
→ Context 完全匹配 → 后续 verification 正确

如果 env response 包含动态内容 (timestamps, PIDs):
→ Tokenization 不同 → Context 不匹配
→ 但 TLSR 的 verification 会自然 catch 这个
   (因为 context 不同 → logits 不同 → ratio 不在范围 → REJECT)

所以不需要特殊处理: TLSR 的 verification 机制自动处理了 env response 的变化。

## Special Tokens 和 Chat Template

很多 model 使用 chat template with special tokens:
```
<|im_start|>assistant
I'll search for the file.
<tool_call>{"name": "bash", "arguments": {"command": "find . -name '*.py'"}}
</tool_call><|im_end|>
<|im_start|>tool
./src/main.py
./tests/test_main.py
<|im_end|>
```

TLSR 的 turn boundary 应该与 chat template 的 message boundary 对齐:
- 一个 "turn" = assistant message + tool response (一对)
- Special tokens (im_start, im_end, tool_call markers) 是 turn 的一部分
- Verification 包括 special tokens (它们也有 log-prob)

这自然 work because:
- Special tokens 在正常 context 下有确定的 log-prob (通常很高)
- 它们不会 cause rejection (ratio ≈ 1 for special tokens)
- Content tokens 是变化的部分 → 决定 accept/reject

## 多轮 Context Window 限制

长 trajectory (50+ turns) 可能超过 model 的 context window:
- 8K context: ~25 turns (80 action + 50 env per turn)
- 32K context: ~100 turns (comfortable)
- 128K context: 不是问题

如果超过 context window:
- Model 截断 → 后期 turns 的 context 不完整
- Verification 和 generation 应该用相同的截断策略
- VeRL 的 agent loop 通常已经处理了这个 (sliding window or truncation)

对 TLSR: 确保 verification 和 generation 使用相同的 context management:
```python
def prepare_context(full_context, max_length):
    """Same truncation for both verify and generate."""
    if len(full_context) > max_length:
        # Keep system prompt + last N tokens
        return full_context[:system_len] + full_context[-(max_length-system_len):]
    return full_context
```

## Batch Padding 对 Verification 的影响

SGLang 使用 continuous batching (no padding)。
但如果用 HuggingFace transformers 做 batch verification:
- 不同长度的 context 需要 padding
- Padded positions 的 attention mask 必须正确
- Log-probs 只在非 padding positions 计算

SGLang 的优势: 无 padding → batch verification 自然高效。

## 总结: TLSR 的实践 Robustness

| 实践问题 | 严重度 | 解决方案 | 额外代码 |
|----------|--------|----------|----------|
| Tool call 格式差异 | 无 (token-level 工作) | 不需要 | 0 |
| Tokenizer 变化 | 极低 (训练中不变) | Cache invalidation | 3 行 |
| Dynamic env response | 自动处理 | Verification 会 reject | 0 |
| Special tokens | 无 (它们 ratio≈1) | 不需要 | 0 |
| Context window | 低 | Same truncation | 5 行 |
| Batch padding | 无 (SGLang handles) | 不需要 | 0 |

**总额外代码: ~8 行 for edge case handling。**
TLSR 的实践 robustness 很高——大部分 "潜在问题" 在 token-level verification 下自动解决。
