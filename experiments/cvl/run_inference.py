import sys
from pathlib import Path

PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists())
for path in (PROJECT_ROOT / "src", PROJECT_ROOT):
    path = str(path)
    if path not in sys.path:
        sys.path.insert(0, path)

from neurosymbolic_ocr.evaluation.runners import append_to_json, token_list_to_string, neural_OCR_multiple_images_token_output
from neurosymbolic_ocr.decoding.heuristics import GeometricMeanHeuristic
from neurosymbolic_ocr.node import Node
from neurosymbolic_ocr.decoding.astar import A_star_decoding
from neurosymbolic_ocr.models.trocr import load_neural_ocr_model, neural_OCR, multiple_images_to_pixel_values
from experiments.cvl.dataset import get_word_images_advanced
from experiments.cvl.dataset import DATA_DIR
from experiments.cvl.constraints import is_satisfiable, is_satisfiable_simple
import json
import torch
import time
import Levenshtein
import torch.nn.functional as F


##### Functions evaluation #####


def post_process_string(string):
    return string.lower().replace('—', '').replace('.', '').replace(' ', '').replace(',', '')


def post_process_token_sequence(tokens):
    # Remove start/end tokens
    cleaned = [t for t in tokens if t not in ("<s>", "</s>")]

    # Join tokens
    text = "".join(cleaned)

    # Replace special space token with actual space
    text = text.replace('Ġ', " ")

    return post_process_string(text)


def compute_candidate_logprobs(
    model,
    processor,
    tokenizer,
    cropped_images,
    candidate_strings,
    max_length: int=32,
    ignore_index: int = -100,
    length_normalize: bool = False,
    device = 'cpu'
) -> torch.Tensor:
    """
    Differentiable: returns (B,) log P(candidate_strings[b] | cropped_images[b]) under teacher forcing.

    Don't use labels as input to the model, as there is a quirk in the processor.tokenizer that adds BOS to the front
    of the labels automatically, and this messes things up?

    Instead, use decoder_input_ids constructed manually below.
    """
    pixel_values = processor(images=cropped_images, return_tensors="pt", padding=True).pixel_values.to(device)
    labels = processor.tokenizer(candidate_strings, padding="max_length", max_length=max_length, return_tensors="pt").input_ids.to(device)
    labels[labels == processor.tokenizer.pad_token_id] = -100
    decoder_input_ids = labels.clone()
    decoder_input_ids[decoder_input_ids == -100] = processor.tokenizer.pad_token_id

    # forward
    outputs = model(pixel_values=pixel_values, decoder_input_ids=decoder_input_ids)
    logits = outputs.logits  # (B, T, V)

    # targets are the NEXT tokens
    target_ids = decoder_input_ids[:, 1:]     # (B, T-1)
    logits = logits[:, :-1, :]                # align (B, T-1, V)

    log_probs = F.log_softmax(logits, dim=-1) # (B, T-1, V)
    token_logp = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)  # (B, T-1)

    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is not None:
        mask = target_ids.ne(pad_token_id)
        token_logp = token_logp * mask.to(token_logp.dtype)

    return token_logp.sum(dim=1)  # (B,)


def evaluation(data_path, writer_pair_indices, nb_words_per_writer, model, processor, tokenizer, k=30, max_iterations=None, max_time=None, heuristic="GeometricMean", device="cpu", expand_type="left-to-right", compute_satisfiability=True):
    total = 0
    total_pairs = 0
    neural_correct = 0
    neural_best_logprob_correct = 0
    nesy_correct = 0
    neural_pair_correct = 0
    neural_best_logprob_pair_correct = 0
    nesy_pair_correct = 0
    total_character_length = 0
    neural_total_levenshtein_distance = 0
    neural_best_logprob_total_levenshtein_distance = 0
    nesy_total_levenshtein_distance = 0

    total_time_neural = 0
    total_time_neural_best_logprob = 0
    total_time_neurosymbolic = 0
    default_to_neural_results = []

    if compute_satisfiability:
        satisfiability_checker = is_satisfiable
    else:
        satisfiability_checker = is_satisfiable_simple
    
    # print(f"Evaluating writers: {writer_pair_indices}")
    examples = get_word_images_advanced(data_path, writer_pair_indices, nb_words_per_writer)

    for i, example in enumerate(examples):
        # print(i)
        images, ground_truth = example
        ground_truth = post_process_string(ground_truth)
        
        # Neural OCR timing
        start_n = time.time()
        neural_tokens, neural_token_ids = neural_OCR_multiple_images_token_output(model, processor, images, device, return_ids=True)
        raw_neural_result0, raw_neural_result1 = (token_list_to_string(neural_tokens[0]), token_list_to_string(neural_tokens[1]))
        neural_result0 = post_process_string(raw_neural_result0)
        neural_result1 = post_process_string(raw_neural_result1)
        with torch.no_grad():
                logprobs = compute_candidate_logprobs(model, processor, tokenizer, images, [raw_neural_result0, raw_neural_result1], device=device)
        neural_time = time.time() - start_n 
        total_time_neural += neural_time

        # Neural best logprob baseline
        start = time.time()
        if logprobs[0] > logprobs[1]:
             neural_best_logprob_result = neural_result0
        else:
             neural_best_logprob_result = neural_result1
        total_time_neural_best_logprob += (time.time() - start) + neural_time

        # Neurosymbolic OCR timing
        pixel_values_images = multiple_images_to_pixel_values(images, processor, device)
        start_ns = time.time()

        if heuristic == "GeometricMean":
            len_neural_tokens = sum([len(tokens) for tokens in neural_token_ids])
            heuristic = GeometricMeanHeuristic(len_neural_tokens)

        nesy_result = A_star_decoding(model, pixel_values_images, tokenizer, [], satisfiability_checker, k=k, heuristic=heuristic, max_time=max_time, device=device, expand_type=expand_type)
        if nesy_result is None:
            nesy_result0 = neural_result0
            nesy_result1 = neural_result1
            default_to_neural_results.append((writer_pair_indices, (i, ground_truth)))
        else:
            nesy_result0 = post_process_token_sequence(nesy_result.partial_sequences_tokens[0])
            nesy_result1 = post_process_token_sequence(nesy_result.partial_sequences_tokens[1])
        total_time_neurosymbolic += time.time() - start_ns

        total += 2
        total_pairs += 1
        total_character_length += (len(ground_truth) * 2)
        neural_correct += ground_truth==neural_result0
        neural_correct += ground_truth==neural_result1
        if ground_truth==neural_result0 and ground_truth==neural_result1:
            neural_pair_correct += 1
        neural_total_levenshtein_distance += (Levenshtein.distance(ground_truth, neural_result0) + Levenshtein.distance(ground_truth, neural_result1))
        if ground_truth==neural_best_logprob_result:
            neural_best_logprob_correct += 2
            neural_best_logprob_pair_correct += 1
        neural_best_logprob_total_levenshtein_distance += (2 * Levenshtein.distance(ground_truth, neural_best_logprob_result))
        nesy_correct += ground_truth==nesy_result0
        nesy_correct += ground_truth==nesy_result1
        if ground_truth==nesy_result0 and ground_truth==nesy_result1:
            nesy_pair_correct += 1
        nesy_total_levenshtein_distance += (Levenshtein.distance(ground_truth, nesy_result0) + Levenshtein.distance(ground_truth, nesy_result1))

    # Compute average times per image
    avg_time_per_image_neurosymbolic = total_time_neurosymbolic / total if total else 0
    avg_time_per_image_neural = total_time_neural / total if total else 0
    avg_time_per_image_neural_best_logprob = total_time_neural_best_logprob / total if total else 0

    return (
        total,
        total_character_length,
        nesy_correct,
        neural_correct,
        neural_best_logprob_correct,
        nesy_total_levenshtein_distance,
        neural_total_levenshtein_distance,
        neural_best_logprob_total_levenshtein_distance,
        avg_time_per_image_neurosymbolic,
        avg_time_per_image_neural,
        avg_time_per_image_neural_best_logprob,
        default_to_neural_results,
        total_pairs,
        neural_pair_correct,
        neural_best_logprob_pair_correct,
        nesy_pair_correct
    )   


def print_evaluation_result(evaluation_result):
    (total,
        total_character_length,
        nesy_correct,
        neural_correct,
        neural_best_logprob_correct,
        nesy_total_levenshtein_distance,
        neural_total_levenshtein_distance,
        neural_best_logprob_total_levenshtein_distance,
        avg_time_per_image_neurosymbolic,
        avg_time_per_image_neural,
        avg_time_per_image_neural_best_logprob,
        default_to_neural_results,
        total_pairs,
        neural_pair_correct,
        neural_best_logprob_pair_correct,
        nesy_pair_correct) = evaluation_result
    
    nesy_accuracy = nesy_correct / total
    neural_accuracy = neural_correct / total
    neural_best_logprob_accuracy = neural_best_logprob_correct / total
    nesy_cer = nesy_total_levenshtein_distance / total_character_length if total_character_length else 0
    neural_cer = neural_total_levenshtein_distance / total_character_length if total_character_length else 0
    neural_best_logprob_cer = neural_best_logprob_total_levenshtein_distance / total_character_length if total_character_length else 0

    print("=== Evaluation Results ===")
    print(f"Total amount of word pairs: {total//2}\n")

    print("Neurosymbolic Model:")
    print(f"  Correct words: {nesy_correct} ({nesy_accuracy:.2%})")
    print(f"  Character Error Rate: {nesy_cer:.3f}")
    print(f"  Avg time per image: {avg_time_per_image_neurosymbolic:.4f} seconds\n")
    print(f"  Defaults to neural OCR results: {len(default_to_neural_results)} ({len(default_to_neural_results) / total:.2%})\n")
    print(f"  Pair accuracy: {nesy_pair_correct} / {total_pairs} ({nesy_pair_correct / total_pairs:.2%})\n")

    print("Neural Model:")
    print(f"  Correct words: {neural_correct} ({neural_accuracy:.2%})")
    print(f"  Character Error Rate: {neural_cer:.3f}")
    print(f"  Avg time per image: {avg_time_per_image_neural:.4f} seconds\n")
    print(f"  Pair accuracy: {neural_pair_correct} / {total_pairs} ({neural_pair_correct / total_pairs:.2%})\n")

    print("Neural best logprob baseline:")
    print(f"  Correct words: {neural_best_logprob_correct} ({neural_best_logprob_accuracy:.2%})")
    print(f"  Character Error Rate: {neural_best_logprob_cer:.3f}")
    print(f"  Avg time per image: {avg_time_per_image_neural_best_logprob:.4f} seconds\n")
    print(f"  Pair accuracy: {neural_best_logprob_pair_correct} / {total_pairs} ({neural_best_logprob_pair_correct / total_pairs:.2%})\n")


def evaluate_multiple_writer_pairs(config_dict, data_path, model, processor, tokenizer):
    # Make json file name
    json_file_name = config_dict["file_name"]
    append_to_json(json_file_name, {"config": config_dict})

    for writer_pair_indices in config_dict["writer_indices"]:
        print(f"Evaluating writer pair: {writer_pair_indices}")
        evaluation_result = evaluation(data_path, writer_pair_indices, config_dict["nb_words_per_writer"], model, processor, tokenizer, config_dict["k"], config_dict["max_iterations"], config_dict["max_time"], 
                             config_dict["heuristic"], device, config_dict["expand"], compute_satisfiability=config_dict["compute_satisfiability"])
        print_evaluation_result(evaluation_result)
        (total_images,
        total_character_length,
        nesy_correct,
        neural_correct,
        neural_best_logprob_correct,
        nesy_total_levenshtein_distance,
        neural_total_levenshtein_distance,
        neural_best_logprob_total_levenshtein_distance,
        avg_time_per_image_neurosymbolic,
        avg_time_per_image_neural,
        avg_time_per_image_neural_best_logprob,
        default_to_neural_results,
        total_pairs,
        neural_pair_correct,
        neural_best_logprob_pair_correct,
        nesy_pair_correct) = evaluation_result
        evaluation_result_dict = {
            "total_images": total_images,
            "total_image_pairs": total_images // 2,
            "total_character_length": total_character_length,
            "neurosymbolic_model": {
                "correct_images": nesy_correct,
                "correct_pairs": nesy_pair_correct,
                "accuracy": nesy_correct / total_images,
                "pair_accuracy": nesy_pair_correct / total_pairs,
                "levenshtein_distance": nesy_total_levenshtein_distance,
                "avg_time_per_image": avg_time_per_image_neurosymbolic,
                "defaults_to_neural_results_count": len(default_to_neural_results),
                "defaults_to_neural_results_indices": default_to_neural_results
            },
            "neural_model": {
                "correct_images": neural_correct,
                "correct_pairs": neural_pair_correct,
                "accuracy": neural_correct / total_images,
                "pair_accuracy": neural_pair_correct / total_pairs,
                "levenshtein_distance": neural_total_levenshtein_distance,
                "avg_time_per_image": avg_time_per_image_neural
            },
            "neural_model_best_logprob":{
                "correct_images": neural_best_logprob_correct,
                "correct_pairs": neural_best_logprob_pair_correct,
                "accuracy": neural_best_logprob_correct / total_images,
                "pair_accuracy": neural_best_logprob_pair_correct / total_pairs,
                "levenshtein_distance": neural_best_logprob_total_levenshtein_distance,
                "avg_time_per_image": avg_time_per_image_neural_best_logprob
            },
        }
        append_to_json(json_file_name, {"writer_pair": writer_pair_indices, "results": evaluation_result_dict})

    # Compute total results across all writer pairs
    total_images = 0
    total_character_length = 0
    total_nesy_correct = 0
    total_neural_correct = 0
    total_neural_best_logprob_correct = 0
    total_nesy_levenshtein_distance = 0
    total_neural_levenshtein_distance = 0
    total_neural_best_logprob_levenshtein_distance = 0
    total_nesy_cer = 0
    total_neural_cer = 0
    total_neural_best_logprob_cer = 0
    total_time_per_image_neurosymbolic = 0
    total_time_per_image_neural = 0
    total_time_per_image_neural_best_logprob = 0
    total_defaults_to_neural_results = []
    total_pairs = 0
    total_nesy_pair_correct = 0
    total_neural_pair_correct = 0
    total_neural_best_logprob_pair_correct = 0
    for record in json.load(open(json_file_name)):
        if "results" in record:
            results = record["results"]
            total_images += results["total_images"]
            total_pairs += results["total_image_pairs"]
            total_character_length += results["total_character_length"]
            total_nesy_correct += results["neurosymbolic_model"]["correct_images"]
            total_nesy_pair_correct += results["neurosymbolic_model"]["correct_pairs"]
            total_neural_correct += results["neural_model"]["correct_images"]
            total_neural_pair_correct += results["neural_model"]["correct_pairs"]
            total_neural_best_logprob_correct += results["neural_model_best_logprob"]["correct_images"]
            total_neural_best_logprob_pair_correct += results["neural_model_best_logprob"]["correct_pairs"]
            total_nesy_levenshtein_distance += results["neurosymbolic_model"]["levenshtein_distance"]
            total_neural_levenshtein_distance += results["neural_model"]["levenshtein_distance"]
            total_neural_best_logprob_levenshtein_distance += results["neural_model_best_logprob"]["levenshtein_distance"]
            total_time_per_image_neurosymbolic += results["neurosymbolic_model"]["avg_time_per_image"] * results["total_images"]
            total_time_per_image_neural += results["neural_model"]["avg_time_per_image"] * results["total_images"]
            total_time_per_image_neural_best_logprob += results["neural_model_best_logprob"]["avg_time_per_image"] * results["total_images"]
            total_defaults_to_neural_results += results["neurosymbolic_model"]["defaults_to_neural_results_indices"]
    results_over_all_writer_pairs = {
        "total_images": total_images,
        "total_image_pairs": total_images // 2,
        "total_character_length": total_character_length,
        "neurosymbolic_model": {
            "correct_images": total_nesy_correct,
            "correct_pairs": total_nesy_pair_correct,
            "accuracy": total_nesy_correct / total_images if total_images else 0,
            "pair_accuracy": total_nesy_pair_correct / total_pairs if total_pairs else 0,
            "levenshtein_distance": total_nesy_levenshtein_distance,
            "character_error_rate": total_nesy_levenshtein_distance / total_character_length if total_character_length else 0,
            "avg_time_per_image": total_time_per_image_neurosymbolic / total_images if total_images else 0,
            "defaults_to_neural_results_count": len(total_defaults_to_neural_results),
            # "defaults_to_neural_results_indices": total_defaults_to_neural_results
        },
        "neural_model": {
            "correct_images": total_neural_correct,
            "correct_pairs": total_neural_pair_correct,
            "accuracy": total_neural_correct / total_images if total_images else 0,
            "pair_accuracy": total_neural_pair_correct / total_pairs if total_pairs else 0,
            "levenshtein_distance": total_neural_levenshtein_distance,
            "character_error_rate": total_neural_levenshtein_distance / total_character_length if total_character_length else 0,
            "avg_time_per_image": total_time_per_image_neural / total_images if total_images else 0
        },
        "neural_model_best_logprob": {
            "correct_images": total_neural_best_logprob_correct,
            "correct_pairs": total_neural_best_logprob_pair_correct,
            "accuracy": total_neural_best_logprob_correct / total_images if total_images else 0,
            "pair_accuracy": total_neural_best_logprob_pair_correct / total_pairs if total_pairs else 0,
            "levenshtein_distance": total_neural_best_logprob_levenshtein_distance,
            "character_error_rate": total_neural_best_logprob_levenshtein_distance / total_character_length if total_character_length else 0,
            "avg_time_per_image": total_time_per_image_neural_best_logprob / total_images if total_images else 0
        },
    }
    append_to_json(json_file_name, {"results_over_all_writer_pairs": results_over_all_writer_pairs})
    print("\n\n=== Overall Results Across All Writer Pairs ===\n")
    print_evaluation_result((
        total_images,
        total_character_length,
        total_nesy_correct,
        total_neural_correct,
        total_neural_best_logprob_correct,
        total_nesy_levenshtein_distance,
        total_neural_levenshtein_distance,
        total_neural_best_logprob_levenshtein_distance,
        total_time_per_image_neurosymbolic / total_images if total_images else 0,
        total_time_per_image_neural / total_images if total_images else 0,
        total_time_per_image_neural_best_logprob / total_images if total_images else 0,
        total_defaults_to_neural_results,
        total_pairs,
        total_neural_pair_correct,
        total_neural_best_logprob_pair_correct,
        total_nesy_pair_correct
    ))




if __name__ == "__main__":
    # Create settings
    config_dict = {
        "data_partition": (data_partition := "val"),
        "file_name": (results_dir := str(PROJECT_ROOT / "outputs" / "cvl" / f"{data_partition}_results" / "run7.json")),
        "k": 100,
        "max_iterations": None,
        "max_time": 5,
        "heuristic": "GeometricMean",
        "model_name": "microsoft/trocr-large-handwritten",
        "expand": "smallest-first",
        "total_writer_pairs": (total_writer_pairs := 10),  # Total number of writer pairs in the dataset partition
        "writer_indices": [(i, i+1) for i in range(0, 2*total_writer_pairs, 2)],       # Evaluate these writer pairs
        "nb_words_per_writer": 20,
        "compute_satisfiability": True     
    }

    # Define data path
    if config_dict["data_partition"] == "val":
        data_path = DATA_DIR / "cvl-database-1-1" / "trainset" / "words"
    elif config_dict["data_partition"] == "test":
        data_path = DATA_DIR / "cvl-database-1-1" / "testset" / "words"

    # Set device
    device_number = 0
    # device = torch.device(f"cuda:{device_number}" if torch.cuda.is_available() else "cpu")
    device = torch.device("mps" if torch.has_mps else "cpu")
    print(f"Using device: {device}")

    # Load model and processor
    model, processor, tokenizer = load_neural_ocr_model(device, config_dict["model_name"])

    # Evaluate
    evaluate_multiple_writer_pairs(config_dict, data_path, model, processor, tokenizer)
