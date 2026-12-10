from neurosymbolic_ocr.node import Node
import numpy as np
import torch
import heapq
import torch.nn.functional as F
import time
import copy


##### Functions token-level A* decoding with Qwen3-VL #####


def is_complete_node_VLM(node, processor):
    # A node is complete if all its partial sequences end with EOS_ID
    if all(len(seq) > 0 for seq in node.partial_sequences_token_ids):
        return all(seq[-1] == processor.tokenizer.eos_token_id for seq in node.partial_sequences_token_ids)
    else:
        return False
    

def is_complete_sequence(partial_sequence_token_ids, processor):
    if len(partial_sequence_token_ids) == 0:
        return False
    return partial_sequence_token_ids[-1] == processor.tokenizer.eos_token_id  # Check if the last token is </s> (EOS)
    

def to_number_string(token_sequence):
    joined = ''.join(token_sequence)
    cleaned = re.sub(r'[^0-9\-]', '', joined)
    if '(' in joined and not cleaned.startswith('-'):
        cleaned = '-' + cleaned
    if cleaned == '-' and token_sequence[-1] == '</s>':
        cleaned = '0'
    return cleaned


def append_token_ids_to_multimodal_inputs(inputs, token_ids_to_append):
        if token_ids_to_append.ndim == 1:
            token_ids_to_append = token_ids_to_append.unsqueeze(0)

        new_inputs = dict(inputs)
        new_inputs["input_ids"] = torch.cat([inputs["input_ids"], token_ids_to_append], dim=1)
        new_inputs["attention_mask"] = torch.cat(
            [
                inputs["attention_mask"],
                torch.ones(
                    (inputs["attention_mask"].shape[0], token_ids_to_append.shape[1]),
                    dtype=inputs["attention_mask"].dtype,
                    device=inputs["attention_mask"].device,
                ),
            ],
            dim=1,
        )
        new_inputs["mm_token_type_ids"] = torch.cat(
            [
                inputs["mm_token_type_ids"],
                torch.zeros(
                    (inputs["mm_token_type_ids"].shape[0], token_ids_to_append.shape[1]),
                    dtype=inputs["mm_token_type_ids"].dtype,
                    device=inputs["mm_token_type_ids"].device,
                ),
             ],
             dim=1,
        )
        return new_inputs


def expand(node, initial_inputs, model, processor, k, heuristic, device):
        """
        Expansion function for A* decoding. Given a node, generates its neighbors by expanding the next token in the chosen sequence using the VLM. Returns a list of neighbor nodes.
        The expansion uses the VLM to generate the next token probabilities, and creates new nodes for the top-k most likely next tokens.
        Each new node will have the new token appended to its partial sequence, and its score updated based on the model's output and the heuristic.
        This is left-to-right expansion.
        """
        neighbors = []
        idx_expanded_sequence = None

        # Step 0: Get the index of the leftmost non-complete token sequence
        for idx in range(len(initial_inputs)):
            if not is_complete_sequence(node.partial_sequences_token_ids[idx], processor):
                idx_expanded_sequence = idx
                break

        # Step 1: Prepare inputs of the current node
        token_ids_to_append = torch.tensor(node.partial_sequences_token_ids[idx_expanded_sequence], dtype=torch.long, device=device)
        inputs = append_token_ids_to_multimodal_inputs(initial_inputs[idx_expanded_sequence], token_ids_to_append)

        # Step 2: Get model output probabilities for the next token
        with torch.no_grad():
            outputs = model(**inputs)
            next_token_logits = outputs.logits[:, -1, :]
            next_token_logprobs = F.log_softmax(next_token_logits, dim=-1)

        # Step 3: Get top-k next tokens
        topk_logprobs, topk_token_ids = torch.topk(next_token_logprobs, k, dim=-1)
        topk_neg_logprobs = -topk_logprobs  # Convert logprobs to negative logprobs for A* scoring

        # Step 4: Create neighbor nodes for each of the top-k tokens
        for neg_logprob, token_id in zip(topk_neg_logprobs[0], topk_token_ids[0]):
            new_token_id = token_id.item()
            new_neg_logprob = neg_logprob.item()
            new_partial_sequence_token_ids = node.partial_sequences_token_ids[0:idx_expanded_sequence] + [node.partial_sequences_token_ids[idx_expanded_sequence] + [new_token_id]] + node.partial_sequences_token_ids[idx_expanded_sequence+1:]
            new_partial_sequence_tokens = node.partial_sequences_tokens[0:idx_expanded_sequence] + [node.partial_sequences_tokens[idx_expanded_sequence] + [processor.tokenizer.convert_ids_to_tokens(new_token_id)]] + node.partial_sequences_tokens[idx_expanded_sequence+1:]
            new_g_score = node.g_score + new_neg_logprob
            if heuristic != None:
                new_h_score = heuristic.compute(Node(new_partial_sequence_token_ids, new_partial_sequence_tokens, new_g_score, 0))
            else:
                new_h_score = 0
            new_node = Node(
                partial_sequences_token_ids=new_partial_sequence_token_ids,
                partial_sequences_tokens=new_partial_sequence_tokens,
                g_score = new_g_score,
                h_score = new_h_score,
            )
            neighbors.append(new_node)

        return neighbors


def expand_best_child_first(node, initial_inputs, model, processor, k, heuristic, device):
        """
        Expansion function for A* decoding. Given a node, generates its neighbors by expanding the next token in the chosen sequence using the VLM. Returns a list of neighbor nodes.
        The expansion uses the VLM to generate the next token probabilities, and creates new nodes for the top-k most likely next tokens.
        Each new node will have the new token appended to its partial sequence, and its score updated based on the model's output and the heuristic.
        This is best-child-first expansion.
        """
        neighbors = []
        idx_expanded_sequence = None

        # Gather indices whose sequences are *not* complete
        incomplete_idxs = [
            i for i, seq in enumerate(node.partial_sequences_token_ids)
            if not is_complete_sequence(seq, processor)
        ]

        # Generate next tokens for each incomplete sequence
        for idx in incomplete_idxs:
            if node.next_token_predictions[idx] is None:

                # Prepare inputs of the current node
                token_ids_to_append = torch.tensor(node.partial_sequences_token_ids[idx], dtype=torch.long, device=device)
                inputs = append_token_ids_to_multimodal_inputs(initial_inputs[idx], token_ids_to_append)

                # Get model output probabilities for the next token
                with torch.no_grad():
                    outputs = model(**inputs)
                    next_token_logits = outputs.logits[:, -1, :]
                    next_token_logprobs = F.log_softmax(next_token_logits, dim=-1)

                # Get top-k next tokens
                topk_logprobs, topk_token_ids = torch.topk(next_token_logprobs, k, dim=-1)
                topk_logprobs = topk_logprobs.squeeze(0)
                topk_token_ids = topk_token_ids.squeeze(0)
                topk_neg_logprobs = -topk_logprobs  # Convert logprobs to negative logprobs for A* scoring
                topk_results = [(topk_token_ids[i].item(), topk_neg_logprobs[i].item(), processor.tokenizer.convert_ids_to_tokens(topk_token_ids[i].item())) for i in range(0,k)]
                smallest_neg_log_prob = topk_neg_logprobs[0].item()
                node.next_token_predictions[idx] = (topk_results, smallest_neg_log_prob)

        # Retrieve idx of sequence with the smallest neg logprob and get top-k tokens
        idx_smallest_neg_log_prob_tuples = [(idx, node.next_token_predictions[idx][1]) for idx in incomplete_idxs]
        idx_smallest_neg_log_prob_tuples.sort(key=lambda x: x[1])  # Sort by smallest neg_log_prob
        idx_expanded_sequence, _ = idx_smallest_neg_log_prob_tuples[0]
        top_k_results = node.next_token_predictions[idx_expanded_sequence][0]
        node.next_token_predictions[idx_expanded_sequence] =  None

        # Create neighbor nodes for each of the top-k tokens
        for token_id, neg_logprob, token in top_k_results:
            new_token_ids = node.partial_sequences_token_ids[:idx_expanded_sequence] + [node.partial_sequences_token_ids[idx_expanded_sequence] + [token_id]] + node.partial_sequences_token_ids[idx_expanded_sequence+1:]
            new_tokens = node.partial_sequences_tokens[:idx_expanded_sequence] + [node.partial_sequences_tokens[idx_expanded_sequence] + [token]] + node.partial_sequences_tokens[idx_expanded_sequence+1:]
            new_g_score = node.g_score + neg_logprob
            if heuristic != None:
                new_h_score = heuristic.compute(Node(new_token_ids, new_tokens, new_g_score, 0))
            else:
                new_h_score = 0
            new_node = Node(
                partial_sequences_token_ids=new_token_ids,
                partial_sequences_tokens=new_tokens,
                g_score = new_g_score,
                h_score = new_h_score,
            )
            neighbors.append(new_node)

        return neighbors


def A_star_decoding_VLM_multiple_variables(model, processor, image, prompt_dict, is_satisfiable, k=5, heuristic=None, max_iterations=None, max_time=None, device='mps', expand_type="left-to-right"):
    from qwen_vl_utils import process_vision_info

    """
    A* decoding algorithm for VLM-based neurosymbolic OCR without text detection. This version takes a single image and one prompt per output variable.
    Designed for use with Qwen-3-VL-Instruct variants.
    The prompt_dict parameter is a dict with variable names as keys and the corresponding promts as values
    """
    if max_iterations is None and max_time is None:
        raise ValueError("You must specify either max_iterations or max_time")

    # Setup initial token sequence
    initial_inputs = []
    for key, prompt in prompt_dict.items():
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        initial_text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        image_inputs, video_inputs = process_vision_info(messages)
        initial_input = processor(
            text=[initial_text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(device)
        initial_inputs.append(initial_input)

    # Initial A* frontier
    start_node = Node(
        partial_sequences_token_ids=[[] for key in prompt_dict.keys()],
        partial_sequences_tokens=[[] for key in prompt_dict.keys()],
    )
    frontier = [start_node]
    frontier_set = {start_node.key}
    visited_set = set()

    iterations = 0
    start_ts = time.time() if max_time is not None else None
    time_limit = max_time if max_time is not None else None

    # Search
    while frontier:
        current = heapq.heappop(frontier)
        # print(f"\nIteration {iterations}: Current node tokens: {current.partial_sequences_tokens}, g_score: {current.g_score}, h_score: {current.h_score}, f_score: {current.f_score}")
        frontier_set.remove(current.key)
        visited_set.add(current.key)
        iterations += 1

        # Iteration limit check
        if max_iterations is not None and iterations > max_iterations:
            return None

        # Time limit check
        if time_limit is not None and (time.time() - start_ts) > time_limit:
            return None

        # If still valid under constraints
        if is_satisfiable(current):
            # Found a complete solution
            if is_complete_node_VLM(current, processor):
                return current

            # Otherwise, expand
            if expand_type == "left-to-right":
                neighbors = expand(current, initial_inputs, model, processor, k, heuristic, device)
            elif expand_type == "best-child-first":
                neighbors = expand_best_child_first(current, initial_inputs, model, processor, k, heuristic, device)
            else:
                raise ValueError(f"Unsupported expand_type: {expand_type}")

            for nbr in neighbors:
                if nbr.key in visited_set or nbr.key in frontier_set:
                    continue
                frontier_set.add(nbr.key)
                heapq.heappush(frontier, nbr)

    # no solution found
    return None


def A_star_decoding_VLM_single_variable(model, processor, image, prompt, is_satisfiable, k=5, heuristic=None, max_iterations=None, max_time=None, device='mps', expand_type="left-to-right"):
    prompt_dict = {"output_dict": prompt}
    return A_star_decoding_VLM_multiple_variables(model, processor, image, prompt_dict, is_satisfiable, k, heuristic, max_iterations, max_time, device, expand_type)
