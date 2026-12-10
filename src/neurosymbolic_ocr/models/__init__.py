from neurosymbolic_ocr.models.qwen import (
    DEFAULT_QWEN_VL_MODEL_ID,
    DEFAULT_QWEN_VL_THINKING_MODEL_ID,
    qwen_eos_token_id,
)

_TROCR_EXPORTS = {
    "BOS_ID",
    "EOS_ID",
    "image_to_pixel_values",
    "load_neural_ocr_model",
    "multiple_images_to_pixel_values",
    "neural_OCR",
    "neural_OCR_multiple_images",
    "neural_OCR_multiple_images_token_output",
}

__all__ = [
    "DEFAULT_QWEN_VL_MODEL_ID",
    "DEFAULT_QWEN_VL_THINKING_MODEL_ID",
    "qwen_eos_token_id",
    *_TROCR_EXPORTS,
]


def __getattr__(name):
    if name in _TROCR_EXPORTS:
        from neurosymbolic_ocr.models import trocr

        return getattr(trocr, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
