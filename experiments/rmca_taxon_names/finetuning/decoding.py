"""Single-crop decoding shared by pseudo-label training and evaluation."""

import torch

from neurosymbolic_ocr.decoding.astar import A_star_decoding
from neurosymbolic_ocr.decoding.heuristics import build_length_heuristic
from neurosymbolic_ocr.node import Node


@torch.no_grad()
def predict_taxon_name(
    crop, model, processor, device, max_length=64, neurosymbolic=False,
    consistency_checker=None, k=20, max_iterations=None, max_time=1.0,
    heuristic="GeometricMean", expand_type="left-to-right",
):
    """Return (text, defaulted_to_neural); caller sets model.eval()."""
    pixel_values = processor(images=[crop], return_tensors="pt").pixel_values.to(device)
    ids = model.generate(pixel_values=pixel_values, max_length=max_length, num_beams=1)[0].tolist()
    neural_text = processor.tokenizer.decode(ids, skip_special_tokens=True)
    if not neurosymbolic:
        return neural_text, False
    if consistency_checker is None:
        raise ValueError("Neurosymbolic decoding requires a consistency checker")

    tokens = processor.tokenizer.convert_ids_to_tokens(ids)
    neural_node = Node([ids], [tokens])
    # A valid prefix cut off by max_length is not a complete pseudo-label.
    if ids[-1] == processor.tokenizer.eos_token_id and consistency_checker(neural_node, None):
        return neural_text, False

    def within_token_limit(node, constraints):
        return len(node.partial_sequences_token_ids[0]) <= max_length and consistency_checker(node, constraints)

    node = A_star_decoding(
        model, [pixel_values], processor.tokenizer, constraints=None,
        is_satisfiable=within_token_limit, k=k,
        heuristic=build_length_heuristic(heuristic, len(ids)),
        max_iterations=max_iterations, max_time=max_time,
        device=device, expand_type=expand_type,
    )
    if node is None:
        return neural_text, True
    result_ids = node.partial_sequences_token_ids[0]
    if result_ids[-1] != processor.tokenizer.eos_token_id or not consistency_checker(node, None):
        return neural_text, True
    return processor.tokenizer.decode(result_ids, skip_special_tokens=True), False
