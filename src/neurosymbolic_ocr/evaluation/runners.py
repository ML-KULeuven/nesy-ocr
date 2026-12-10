from neurosymbolic_ocr.decoding.heuristics import (
    CharacterLevelGeometricMeanHeuristic,
    GeometricMeanHeuristic,
    GeometricMeanOvershootHeuristic,
    StaticNeuralProbabilityHeuristic,
    TokenLengthHeuristic,
)
from neurosymbolic_ocr.node import Node
from neurosymbolic_ocr.decoding.astar import A_star_decoding, A_star_decoding_with_independence_assumption, A_star_decoding_VLM
from neurosymbolic_ocr.decoding.heuristics import build_length_heuristic
from neurosymbolic_ocr.models.trocr import neural_OCR, neural_OCR_multiple_images_token_output, multiple_images_to_pixel_values
from neurosymbolic_ocr.decoding.independence_assumption import construct_probabilities_with_independence_assumption, construct_probabilities_with_independence_assumption_single_image, construct_probabilities_with_independence_assumption_single_image_parallel
from neurosymbolic_ocr.decoding.vlm_astar import A_star_decoding_VLM_multiple_variables, A_star_decoding_VLM_single_variable
import json
import os
from pathlib import Path
import torch
import torch.nn.functional as F


##### Helper functions for evaluation #####


def save_as_json(path, indices):
    # Ensure the directory exists
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Save the list to a JSON file
    with open(path, 'w') as f:
        json.dump(indices, f, indent=2)


def append_to_json(path, record):
    """
    Ensure `path` exists as a JSON file containing a list,
    and append `record` to that list.

    If the file does not exist, it is created with [record].
    """
    # ensure parent directory exists
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    if not os.path.exists(path):
        # create file with a one‐element list
        with open(path, "w", encoding="utf-8") as f:
            json.dump([record], f, ensure_ascii=False, indent=2)
    else:
        # load existing data (or start fresh if invalid), append, and overwrite
        with open(path, "r+", encoding="utf-8") as f:
            try:
                data = json.load(f)
                if not isinstance(data, list):
                    data = []
            except json.JSONDecodeError:
                data = []
            data.append(record)
            f.seek(0)
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.truncate()


def set_json_field(json_path, field_name, value) -> None:
    """
    Adds/overwrites a top-level `field_name` field in the JSON file.
    """
    json_path = Path(json_path)

    data = json.loads(json_path.read_text(encoding="utf-8"))
    data[field_name] = value

    json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_from_json(path):
    with open(path, 'r') as f:
        return json.load(f)


def token_list_to_string(token_list):
    """
    Converts a list of tokens to a string, removing special characters.
    This assumes that the first token is a BOS token and the last is an EOS token.
    """
    core_tokens = token_list[1:]  # Skip the BOS token
    core_tokens = core_tokens[:-1]  # Skip the EOS token
    return ''.join(core_tokens).replace("Ġ", " ")


def neurosymbolic_OCR_inference(cropped_images, constraints, model, processor, tokenizer, is_satisfiable, post_process_string, k, max_iterations=None, max_time=None, heuristic="GeometricMean", device="cpu", expand_type="left-to-right"):
    pixel_values_images = multiple_images_to_pixel_values(cropped_images, processor, device)
    defaults_to_neural_results = False

    # First try neural OCR (also necessary for geometric mean heuristic)
    neural_tokens, neural_token_ids = neural_OCR_multiple_images_token_output(model, processor, cropped_images, device, return_ids=True)
    neural_node = Node(neural_token_ids, neural_tokens)
    if is_satisfiable(neural_node, constraints):
        neurosymbolic_OCR_result = neural_node
    else:
        # Make heuristic
        len_neural_tokens = sum([len(tokens) for tokens in neural_tokens])
        heuristic = build_length_heuristic(heuristic, len_neural_tokens)

        # Search
        neurosymbolic_OCR_result = A_star_decoding(model, pixel_values_images, tokenizer, constraints, is_satisfiable, k, heuristic, max_iterations, max_time, device, expand_type=expand_type)

    # Fall back on neural results if necessary
    if neurosymbolic_OCR_result != None:
        OCR_result_list = [post_process_string(token_list_to_string(token_list)) for token_list in neurosymbolic_OCR_result.partial_sequences_tokens]
    else:
        defaults_to_neural_results = True
        OCR_result_list = [post_process_string(token_list_to_string(token_list)) for token_list in neural_tokens]
    
    return (OCR_result_list, defaults_to_neural_results)


def neural_OCR_evaluation(cropped_images, ground_truth_strings, model, processor, post_process_string, device):
    ocr_result_list = ['empty'] * len(cropped_images)
    
    # Neural OCR
    for idx, image in enumerate(cropped_images):
        neural_result = neural_OCR(model, processor, image, device)
        ocr_result_list[idx] = post_process_string(neural_result)

    # Compute OCR accuracy
    correct_cells = 0
    total_cells = len(cropped_images)
    all_correct = True
    for idx in range(0, len(cropped_images)):
        if ocr_result_list[idx] == ground_truth_strings[idx]:
            correct_cells += 1
        else:
            all_correct = False
       
    return (total_cells, correct_cells, all_correct, ocr_result_list)


def neurosymbolic_OCR_evaluation(cropped_images, ground_truth_strings, constraints, model, processor, tokenizer, is_satisfiable, post_process_string, k, max_iterations=None, max_time=None, heuristic="GeometricMean", device="cpu", expand_type="left-to-right"):
    ocr_result_list = ['empty'] * len(cropped_images)
    pixel_values_images = multiple_images_to_pixel_values(cropped_images, processor, device)
    defaults_to_neural_results = False

    # First try neural OCR (also necessary for geometric mean heuristic)
    neural_tokens, neural_token_ids = neural_OCR_multiple_images_token_output(model, processor, cropped_images, device, return_ids=True)
    neural_node = Node(neural_token_ids, neural_tokens)

    if is_satisfiable(neural_node, constraints):
        neurosymbolic_OCR_result = neural_node

    # Search if this violates the constraints
    else:
        # Make heuristic
        len_neural_tokens = sum([len(tokens) for tokens in neural_tokens])
        if heuristic == "GeometricMean":
            heuristic = GeometricMeanHeuristic(len_neural_tokens)
        elif heuristic == "TokenLength":
            heuristic = TokenLengthHeuristic(len_neural_tokens)
        elif heuristic == "StaticNeuralProbability":
            neural_output_token_neg_log_probs = []
            for image_idx, pixel_values in enumerate(pixel_values_images):
                with torch.no_grad():
                    outputs = model.generate(
                        pixel_values,
                        max_length=20,
                        return_dict_in_generate=True,
                        output_logits=True,
                        decoder_start_token_id=tokenizer.bos_token_id,
                    )
                log_probs = F.log_softmax(torch.stack([l[0] for l in outputs.logits]), dim=-1)  # (T, vocab)
                output_tokens = outputs.sequences[0]
                output_tokens = output_tokens[1:]  # exclude BOS
                log_probs_output_tokens = [log_probs[t, token_id] for t, token_id in enumerate(output_tokens)]  # all tokens
                neg_log_probs = [0.0] + [-lp.item() for lp in log_probs_output_tokens]
                neural_output_token_neg_log_probs.append(neg_log_probs)
            heuristic = StaticNeuralProbabilityHeuristic(neural_output_token_neg_log_probs)
        elif heuristic == "CharacterLevelGeometricMean":
            prefix_strings = [sequence[1:-1] for sequence in neural_tokens]
            len_neural_characters = sum([len(''.join(sequence)) for sequence in prefix_strings])
            heuristic = CharacterLevelGeometricMeanHeuristic(len_neural_characters)

        # Search
        neurosymbolic_OCR_result = A_star_decoding(model, pixel_values_images, tokenizer, constraints, is_satisfiable, k, heuristic, max_iterations, max_time, device, expand_type=expand_type)

    # Fall back on neural results if necessary
    if neurosymbolic_OCR_result != None:
        neurosymbolic_OCR_result = [post_process_string(token_list_to_string(token_list)) for token_list in neurosymbolic_OCR_result.partial_sequences_tokens]
        for idx in range(0, len(cropped_images)):
            ocr_result_list[idx] = neurosymbolic_OCR_result[idx]
    else:
        defaults_to_neural_results = True
        neural_OCR_result = [post_process_string(token_list_to_string(token_list)) for token_list in neural_tokens]
        for idx in range(0, len(cropped_images)):
            ocr_result_list[idx] = neural_OCR_result[idx]
    
    # Compute OCR accuracy
    correct_cells = 0
    total_cells = len(cropped_images)
    all_correct = True
    for idx in range(0, len(cropped_images)):
        if ocr_result_list[idx] == ground_truth_strings[idx]:
            correct_cells += 1
        else:
            all_correct = False

    return (total_cells, correct_cells, all_correct, ocr_result_list, defaults_to_neural_results)


def print_evaluation_result(evaluation_result):

    try: 
        (total_cells,
        correct_cells_neurosymbolic,
        correct_cells_neural,
        avg_time_per_cell_neurosymbolic,
        avg_time_per_cell_neural,
        defaults_to_neural_results,
        total_examples,
        examples_correct_neurosymbolic,
        examples_correct_neural) = evaluation_result
    except:
        print(evaluation_result)
        return
    
    neurosymbolic_accuracy = correct_cells_neurosymbolic / total_cells
    neural_accuracy = correct_cells_neural / total_cells

    print("=== Evaluation Results ===")
    print(f"Total amount of text fields: {total_cells}\n")
    print(f"Total examples: {total_examples}")


    print("Neurosymbolic Model:")
    print(f"  Correct text fields: {correct_cells_neurosymbolic} ({neurosymbolic_accuracy:.2%})")
    print(f"  Avg time per text field: {avg_time_per_cell_neurosymbolic:.4f} seconds\n")
    print(f"  Total examples correct: {examples_correct_neurosymbolic} ({examples_correct_neurosymbolic / total_examples:.2%})\n")
    print(f"  Defaults to neural OCR results: {len(defaults_to_neural_results)} ({len(defaults_to_neural_results) / total_examples:.2%})")


    print("Neural Model:")
    print(f"  Correct text fields: {correct_cells_neural} ({neural_accuracy:.2%})")
    print(f"  Avg time per text field: {avg_time_per_cell_neural:.4f} seconds")
    print(f"  Total examples correct: {examples_correct_neural} ({examples_correct_neural / total_examples:.2%})\n")


##### Helper functions for evaluation with independence assumption #####


def neurosymbolic_OCR_evaluation_with_independence_assumption(cropped_images, ground_truth_strings, constraints, model, processor, tokenizer, is_satisfiable, post_process_string, k, max_iterations=None, max_time=None, heuristic="GeometricMean", device="cpu"):
    ocr_result_list = ['empty'] * len(cropped_images)
    pixel_values_images = multiple_images_to_pixel_values(cropped_images, processor, device)
    defaults_to_neural_results = False

    # First try neural OCR (also necessary for geometric mean heuristic and to create probabilities)
    neural_tokens, neural_token_ids = neural_OCR_multiple_images_token_output(model, processor, cropped_images, device, return_ids=True)
    neural_node = Node(neural_token_ids, neural_tokens)
    neural_OCR_result = [token_list_to_string(token_list) for token_list in neural_tokens]
    post_processed_neural_OCR_result = [post_process_string(token_list_to_string(token_list)) for token_list in neural_tokens]

    if is_satisfiable(neural_node, constraints):
        neurosymbolic_OCR_result = neural_node

    # Search if this violates the constraints
    else:
        # Make heuristic
        len_neural_tokens = sum([len(tokens) for tokens in neural_tokens])
        if heuristic == "GeometricMean":
            heuristic = GeometricMeanHeuristic(len_neural_tokens)

        # Construct probabilities with independence assumption
        probabilities = construct_probabilities_with_independence_assumption(pixel_values_images, neural_OCR_result, model, tokenizer, k=k, device=device)
        # probabilities = construct_probabilities_with_independence_assumption_parallel(pixel_values_images, neural_OCR_result, model, tokenizer, k=k, device=device)

        # Search
        neurosymbolic_OCR_result = A_star_decoding_with_independence_assumption(probabilities, constraints, is_satisfiable, k, heuristic, max_iterations, max_time, device)

    # Fall back on neural results if necessary
    if neurosymbolic_OCR_result != None:
        neurosymbolic_OCR_result = [post_process_string(token_list_to_string(token_list)) for token_list in neurosymbolic_OCR_result.partial_sequences_tokens]
        for idx in range(0, len(cropped_images)):
            ocr_result_list[idx] = neurosymbolic_OCR_result[idx]
    else:
        defaults_to_neural_results = True
        for idx in range(0, len(cropped_images)):
            ocr_result_list[idx] = post_processed_neural_OCR_result[idx]
    
    # Compute OCR accuracy
    correct_cells = 0
    total_cells = len(cropped_images)
    all_correct = True
    for idx in range(0, len(cropped_images)):
        if ocr_result_list[idx] == ground_truth_strings[idx]:
            correct_cells += 1
        else:
            all_correct = False

    return (total_cells, correct_cells, all_correct, ocr_result_list, defaults_to_neural_results)


##### Helper functions for VLM evaluation #####


def VLM_inference(
    image,
    prompt,
    model,
    processor,
    max_new_tokens=2048,
    enable_thinking=False,
    device="cpu",
):
    """
    VLM inference with Qwen-3-VL.

    If `enable_thinking` is True, the model may output reasoning before the final answer,
    separated by </think>. If </think> is missing, this function performs a second pass:
    it feeds the partial chain of thought back to the model, closes it with </think>,
    and asks the model to answer without further thinking.

    Returns:
        {"output_text": ...}
    or
        {"thinking_text": ..., "output_text": ...}
    """

    end_think_token_id = processor.tokenizer.convert_tokens_to_ids("</think>")

    # First pass
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    # First pass generation
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=enable_thinking,
    )
    inputs = inputs.to(model.device)

    if enable_thinking:
        generation_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            repetition_penalty=1.0,
        )
    else:
        generation_kwargs = dict(
            max_new_tokens=max_new_tokens,
        )

    with torch.no_grad():
        generated_ids = model.generate(**inputs, **generation_kwargs)

    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    first_output_ids = generated_ids_trimmed[0]

    if not enable_thinking:
        output_content = processor.batch_decode(
            [first_output_ids],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        return {"output_text": output_content}

    # Thinking-enabled path
    trimmed_ids = first_output_ids.tolist()

    try:
        index = trimmed_ids.index(end_think_token_id)

        thinking_ids = trimmed_ids[:index]
        output_ids = trimmed_ids[index + 1:]  # skip </think>

        thinking_content = processor.batch_decode(
            [thinking_ids],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        output_content = processor.batch_decode(
            [output_ids],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        return {
                "thinking_text": thinking_content,
                "output_text": output_content,
        }
        
    except ValueError:
        # No </think> token found: treat whole output as partial thinking
        partial_thinking_content = processor.batch_decode(
            [trimmed_ids],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        # Create a new message that feeds back the partial thinking, explicitly closes it, and prompts for final answer only
        initial_text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

        second_text = initial_text + " " + partial_thinking_content + " My final answer is: </think>"

        # Rebuild vision inputs from the original multimodal messages
        image_inputs, video_inputs = process_vision_info(messages)

        # IMPORTANT: use processor(...), not processor.tokenizer(...)
        inputs = processor(
            text=[second_text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)

        # print(processor.batch_decode(
        #     generated_ids,
        #     skip_special_tokens=False,
        #     clean_up_tokenization_spaces=False,
        # )[0])

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        second_output_ids = generated_ids_trimmed[0]
        output_content = processor.batch_decode(
            [second_output_ids],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        return {
                "thinking_text": partial_thinking_content,
                "output_text": output_content,
        }
    

def VLM_inference_token_output(
    image,
    prompt,
    model,
    processor,
    max_new_tokens=2048,
    device="cpu",
):
    """
    No thinking-enabled path only, and returns token ids instead of decoded text.
    """
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    )
    inputs = inputs.to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)

    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    first_output_ids = generated_ids_trimmed[0].tolist()
    output_tokens = processor.tokenizer.convert_ids_to_tokens(first_output_ids)

    return [output_tokens], [first_output_ids]


def token_list_to_string_VLM(token_list):
    """
    Converts a list of tokens to a string, removing special characters.
    This assumes that the last token is an EOS token.
    """
    core_tokens = token_list[:-1]  # Skip the EOS token
    return ''.join(core_tokens).replace("Ġ", " ").replace("Ċ", "\n")


def neural_VLM_evaluation(image, prompt, ground_truth_strings, model, processor, post_process_VLM_output, max_new_tokens=2048, enable_thinking=False, device="cpu"):
    from qwen_vl_utils import process_vision_info

    """
    Evaluates a VLM on the given image and prompt, comparing the output to the ground truth strings.
    The function post_process_VLM_output should convert the VLM output into the same format as ground_truth_string, which is a dict with variable names as keys and strings or lists of strings as values
    """
    vlm_output = VLM_inference(image, prompt, model, processor, max_new_tokens, enable_thinking, device=device)
    post_processed_output = post_process_VLM_output(vlm_output["output_text"])

    # Compute accuracy
    correct_cells = 0
    total_cells = 0
    all_correct = True

    for key, gt_value in ground_truth_strings.items():
        if isinstance(gt_value, list):
            total_cells += len(gt_value)

            output_value = post_processed_output.get(key)
            if not output_value:
                all_correct = False
                continue

            if not isinstance(output_value, list):
                all_correct = False
                continue

            for i, gt_item in enumerate(gt_value):
                if i < len(output_value) and output_value[i] == gt_item:
                    correct_cells += 1
                else:
                    all_correct = False

            if len(output_value) > len(gt_value):
                all_correct = False

        else:
            total_cells += 1

            output_value = post_processed_output.get(key)
            if not output_value:
                all_correct = False
                continue

            if output_value == gt_value:
                correct_cells += 1
            else:
                all_correct = False

    return total_cells, correct_cells, all_correct, post_processed_output


def neurosymbolic_OCR_evaluation_VLM(image, prompt, ground_truth_strings, constraints, model, processor, is_satisfiable, post_process_string, k, max_iterations=None, max_time=None, heuristic="GeometricMean", device="cpu", expand_type="left-to-right"):
    ocr_result_list = ['empty']
    defaults_to_neural_results = False

    # First try neural OCR (also necessary for geometric mean heuristic)
    neural_tokens, neural_token_ids = VLM_inference_token_output(image, prompt, model, processor, max_new_tokens=2048, device=device)
    neural_node = Node(neural_token_ids, neural_tokens)

    if is_satisfiable(neural_node, constraints, processor):
        neurosymbolic_OCR_result = neural_node

    # Search if this violates the constraints
    else:
        # Make heuristic
        len_neural_tokens = sum([len(tokens) for tokens in neural_tokens])
        if heuristic == "GeometricMean":
            heuristic = GeometricMeanHeuristic(len_neural_tokens)
        elif heuristic == "GeometricMeanOvershoot":
            heuristic = GeometricMeanOvershootHeuristic(len_neural_tokens, overshootfactor=1.1)
        elif heuristic == "TokenLength":
            heuristic = TokenLengthHeuristic(len_neural_tokens)

        # Search
        neurosymbolic_OCR_result = A_star_decoding_VLM(model, processor, image, prompt, constraints, is_satisfiable, k, heuristic, max_iterations, max_time, device, expand_type=expand_type)

    # Fall back on neural results if necessary
    if neurosymbolic_OCR_result != None:
        neurosymbolic_OCR_result = parse_VLM_output(token_list_to_string_VLM(neurosymbolic_OCR_result.partial_sequences_tokens[0]))
        neurosymbolic_OCR_result = [post_process_string(s) for s in neurosymbolic_OCR_result]
        ocr_result_list = neurosymbolic_OCR_result
    else:
        defaults_to_neural_results = True
        neural_OCR_result = parse_VLM_output(token_list_to_string_VLM(neural_tokens[0]))
        neural_OCR_result = [post_process_string(s) for s in neural_OCR_result]
        ocr_result_list = neural_OCR_result
    
    # Compute OCR accuracy
    correct_cells = 0
    total_cells = len(ground_truth_strings)
    all_correct = True
    for idx in range(0, total_cells):
        if len(ocr_result_list) > idx and ocr_result_list[idx] == ground_truth_strings[idx]:
            correct_cells += 1
        else:
            all_correct = False

    return (total_cells, correct_cells, all_correct, ocr_result_list, defaults_to_neural_results)


def neurosymbolic_OCR_evaluation_VLM_multiple_variables(image, neural_prompt, neurosymbolic_prompt_dict, ground_truth_strings, model, processor, is_neural_output_satisfiable, is_satisfiable, post_process_output, k, max_iterations=None, max_time=None, heuristic="GeometricMean", device="cpu", expand_type="left-to-right"):
    """
    Assumes that ground_truth_strings is a dictionary with variable names as keys and strings or lists of strings as values.
    """
    defaults_to_neural_results = False

    # print("ground truth: ", ground_truth_strings)

    # First try neural OCR (also necessary for geometric mean heuristic)
    neural_output = post_process_output([VLM_inference(image, neural_prompt, model, processor, max_new_tokens=2048, enable_thinking=False, device=device)["output_text"]])

    # print("neural result: ", neural_output)

    if is_neural_output_satisfiable(neural_output):
        neurosymbolic_OCR_result = neural_output

    # Search if this violates the constraints
    else:
        # Make heuristic
        if heuristic is not None:
            neural_tokens = []
            neural_token_ids = []
            for key, prompt in neurosymbolic_prompt_dict.items():
                neural_tokens_key, neural_token_ids_key = VLM_inference_token_output(image, prompt, model, processor, max_new_tokens=2048, device=device)
                neural_tokens.append(neural_tokens_key[0])
                neural_token_ids.append(neural_token_ids_key[0])
            len_neural_tokens = sum([len(tokens) for tokens in neural_tokens])

            if heuristic == "GeometricMean":
                heuristic = GeometricMeanHeuristic(len_neural_tokens)
            elif heuristic == "GeometricMeanOvershoot":
                heuristic = GeometricMeanOvershootHeuristic(len_neural_tokens, overshootfactor=1.1)
            elif heuristic == "TokenLength":
                heuristic = TokenLengthHeuristic(len_neural_tokens)

        # Search
        neurosymbolic_OCR_result = A_star_decoding_VLM_multiple_variables(model, processor, image, neurosymbolic_prompt_dict, is_satisfiable, k, heuristic, max_iterations, max_time, device, expand_type=expand_type)

        # Fall back on neural results if necessary
        if neurosymbolic_OCR_result != None:
            neurosymbolic_OCR_result = post_process_output([token_list_to_string_VLM(sequence) for sequence in neurosymbolic_OCR_result.partial_sequences_tokens])
        else:
            defaults_to_neural_results = True
            neurosymbolic_OCR_result = neural_output

    # print("neurosymbolic output: ", neurosymbolic_OCR_result)

    # Compute accuracy
    correct_cells = 0
    total_cells = 0
    all_correct = True

    for key, gt_value in ground_truth_strings.items():
        if isinstance(gt_value, list):
            total_cells += len(gt_value)

            output_value = neurosymbolic_OCR_result.get(key)
            if not output_value:
                all_correct = False
                continue

            if not isinstance(output_value, list):
                all_correct = False
                continue

            for i, gt_item in enumerate(gt_value):
                if i < len(output_value) and output_value[i] == gt_item:
                    correct_cells += 1
                else:
                    all_correct = False

            if len(output_value) > len(gt_value):
                all_correct = False

        else:
            total_cells += 1

            output_value = neurosymbolic_OCR_result.get(key)
            if not output_value:
                all_correct = False
                continue

            if output_value == gt_value:
                correct_cells += 1
            else:
                all_correct = False

    return (total_cells, correct_cells, all_correct, neurosymbolic_OCR_result, defaults_to_neural_results)


def neurosymbolic_OCR_evaluation_VLM_single_variable(image, neural_prompt, neurosymbolic_prompt, ground_truth_strings, model, processor, is_neural_output_satisfiable, is_satisfiable, post_process_output, k, max_iterations=None, max_time=None, heuristic="GeometricMean", device="cpu", expand_type="left-to-right"):
    """
    Assumes that ground_truth_strings is a dictionary with variable names as keys and strings or lists of strings as values.
    """
    defaults_to_neural_results = False

    # print("ground truth: ", ground_truth_strings)

    # First try neural OCR (also necessary for geometric mean heuristic)
    neural_output = post_process_output([VLM_inference(image, neural_prompt, model, processor, max_new_tokens=2048, enable_thinking=False, device=device)["output_text"]])

    # print("neural result: ", neural_output)

    if is_neural_output_satisfiable(neural_output):
        neurosymbolic_OCR_result = neural_output

    # Search if this violates the constraints
    else:
        # Make heuristic
        if heuristic is not None:
            neural_tokens, _ = VLM_inference_token_output(image, neurosymbolic_prompt, model, processor, max_new_tokens=2048, device=device)
            len_neural_tokens = sum([len(tokens) for tokens in neural_tokens])

            if heuristic == "GeometricMean":
                heuristic = GeometricMeanHeuristic(len_neural_tokens)
            elif heuristic == "GeometricMeanOvershoot":
                heuristic = GeometricMeanOvershootHeuristic(len_neural_tokens, overshootfactor=1.1)
            elif heuristic == "TokenLength":
                heuristic = TokenLengthHeuristic(len_neural_tokens)

        # Search
        neurosymbolic_OCR_result = A_star_decoding_VLM_single_variable(model, processor, image, neurosymbolic_prompt, is_satisfiable, k, heuristic, max_iterations, max_time, device, expand_type=expand_type)

        # Fall back on neural results if necessary
        if neurosymbolic_OCR_result != None:
            neurosymbolic_OCR_result = post_process_output([token_list_to_string_VLM(sequence) for sequence in neurosymbolic_OCR_result.partial_sequences_tokens])
        else:
            defaults_to_neural_results = True
            neurosymbolic_OCR_result = neural_output

    # print("neurosymbolic output: ", neurosymbolic_OCR_result)

    # Compute accuracy
    correct_cells = 0
    total_cells = 0
    all_correct = True

    for key, gt_value in ground_truth_strings.items():
        if isinstance(gt_value, list):
            total_cells += len(gt_value)

            output_value = neurosymbolic_OCR_result.get(key)
            if not output_value:
                all_correct = False
                continue

            if not isinstance(output_value, list):
                all_correct = False
                continue

            for i, gt_item in enumerate(gt_value):
                if i < len(output_value) and output_value[i] == gt_item:
                    correct_cells += 1
                else:
                    all_correct = False

            if len(output_value) > len(gt_value):
                all_correct = False

        else:
            total_cells += 1

            output_value = neurosymbolic_OCR_result.get(key)
            if not output_value:
                all_correct = False
                continue

            if output_value == gt_value:
                correct_cells += 1
            else:
                all_correct = False

    return (total_cells, correct_cells, all_correct, neurosymbolic_OCR_result, defaults_to_neural_results)
