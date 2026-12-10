DEFAULT_QWEN_VL_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
DEFAULT_QWEN_VL_THINKING_MODEL_ID = "Qwen/Qwen3-VL-4B-Thinking"


def qwen_eos_token_id(processor):
    return processor.tokenizer.eos_token_id
