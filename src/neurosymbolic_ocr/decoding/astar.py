from neurosymbolic_ocr.node import Node
from neurosymbolic_ocr.models.trocr import BOS_ID, EOS_ID
import numpy as np
import torch
import heapq
import torch.nn.functional as F
import time
import copy


##### Functions token-level A* decoding #####


def expand(node, ocr_model, processed_images, tokenizer, k=5, heuristic=None, device='mps'):
    """
    Expands the current node to generate max k * nb_of_images neighbor nodes by predicting the next token.

    Args:
        node (Node): The current node representing the partial sequence.
        ocr_model (VisionEncoderDecoderModel): The TrOCR model.
        processed_images (list of torch.Tensor): List of pre-processed image tensors.
        tokenizer (PreTrainedTokenizer): The tokenizer for converting token IDs to strings.
        k (int): The number of top tokens to consider (default is 5).

    Returns:
        List[Node]: A list of max k * nb_of_images new neighbor nodes.
    """
    neighbors = []
    for idx_current_image in range(node.nb_of_images):
        # Step 0: Check if partial sequence for selected image is already complete
        if is_complete_sequence(node.partial_sequences_token_ids[idx_current_image]):
            continue
        
        # Step 1: Feed the partial sequence and processed image to the OCR model
        # Convert partial_sequence to a tensor
        processed_image = processed_images[idx_current_image]
        partial_sequence_tensor = torch.tensor([node.partial_sequences_token_ids[idx_current_image]]).to(processed_image.device)
        
        # Get model predictions (logits) for the next token
        with torch.no_grad():
            outputs = ocr_model(decoder_input_ids=partial_sequence_tensor, pixel_values=processed_images[idx_current_image])
            logits = outputs.logits
        
        # Step 2: Apply softmax and then negative log to compute log-probabilities
        # We get logits for the next token in the sequence
        logits = logits[:, -1, :]  # Taking the last token logits (next token prediction)
        
        # Apply softmax to get probabilities, then log to get log-probabilities
        log_probs = F.log_softmax(logits, dim=-1)
    
        # Step 3: Take the top k tokens with the highest log-probabilities
        # Using torch.topk to get the top k log-probabilities and their indices
        top_k_values, top_k_indices = torch.topk(log_probs, k, dim=-1, largest=True, sorted=False)
    
        # If you want to convert log-probabilities to positive (neg_log_probs), just multiply by -1
        top_k_token_neg_log_probs = [(top_k_indices[0][i].item(), -1*top_k_values[0][i].item()) for i in range(k)]
        
        # Step 4: Generate neighbor nodes
        for token_id, neg_log_prob in top_k_token_neg_log_probs:
            new_token_ids = node.partial_sequences_token_ids[:idx_current_image] + [node.partial_sequences_token_ids[idx_current_image] + [token_id]] + node.partial_sequences_token_ids[idx_current_image+1:]
            new_tokens = node.partial_sequences_tokens[:idx_current_image] + [node.partial_sequences_tokens[idx_current_image] + [tokenizer.convert_ids_to_tokens([token_id])[0]]] + node.partial_sequences_tokens[idx_current_image+1:]
            new_g_score = node.g_score + neg_log_prob
            if heuristic != None:
                new_h_score = heuristic.compute(Node(new_token_ids, new_tokens, new_g_score, 0))
            else:
                new_h_score = 0
            
            neighbor = Node(
                partial_sequences_token_ids=new_token_ids,
                partial_sequences_tokens=new_tokens,
                g_score=new_g_score,
                h_score=new_h_score
            )
            neighbors.append(neighbor)

        # Step 5: Return list of neighbors early to enforce left-to-right decoding of text fields
        return neighbors
        
    # Return the list of neighbors
    return neighbors


def expand_smallest_partial_string(node, ocr_model, processed_images, tokenizer, k=5, heuristic=None, device='mps'):
    """
    Expands the current node to generate max k * nb_of_images neighbor nodes by predicting the next token.

    Args:
        node (Node): The current node representing the partial sequence.
        ocr_model (VisionEncoderDecoderModel): The TrOCR model.
        processed_images (list of torch.Tensor): List of pre-processed image tensors.
        tokenizer (PreTrainedTokenizer): The tokenizer for converting token IDs to strings.
        k (int): The number of top tokens to consider (default is 5).

    Returns:
        List[Node]: A list of max k * nb_of_images new neighbor nodes.
    """
    neighbors = []
    # Find the index of the image with the smallest partial sequence
    # idx_smallest_partial_sequence = min(range(node.nb_of_images), key=lambda i: len(node.partial_sequences_token_ids[i]))
    # Gather indices whose sequences are *not* complete
    incomplete_idxs = [
        i for i, seq in enumerate(node.partial_sequences_token_ids)
        if not is_complete_sequence(seq)
    ]

    # Pick the shortest of the incomplete ones, or fall back to 0 when none exist
    idx_smallest_partial_sequence = (
        min(incomplete_idxs, key=lambda i: len(node.partial_sequences_token_ids[i]))
        if incomplete_idxs
        else 0
    )
    
    # Step 0: Check if partial sequence for selected image is already complete
    if is_complete_sequence(node.partial_sequences_token_ids[idx_smallest_partial_sequence]):
        return neighbors  # No neighbors to expand if the sequence is complete
    
    # Step 1: Feed the partial sequence and processed image to the OCR model
    # Convert partial_sequence to a tensor
    processed_image = processed_images[idx_smallest_partial_sequence]
    partial_sequence_tensor = torch.tensor([node.partial_sequences_token_ids[idx_smallest_partial_sequence]]).to(processed_image.device)
    
    # Get model predictions (logits) for the next token
    with torch.no_grad():
        outputs = ocr_model(decoder_input_ids=partial_sequence_tensor, pixel_values=processed_images[idx_smallest_partial_sequence])
        logits = outputs.logits
    
    # Step 2: Apply softmax and then negative log to compute log-probabilities
    # We get logits for the next token in the sequence
    logits = logits[:, -1, :]  # Taking the last token logits (next token prediction)
    
    # Apply softmax to get probabilities, then log to get log-probabilities
    log_probs = F.log_softmax(logits, dim=-1)

    # Step 3: Take the top k tokens with the highest log-probabilities
    # Using torch.topk to get the top k log-probabilities and their indices
    top_k_values, top_k_indices = torch.topk(log_probs, k, dim=-1, largest=True, sorted=False)

    # If you want to convert log-probabilities to positive (neg_log_probs), just multiply by -1
    top_k_token_neg_log_probs = [(top_k_indices[0][i].item(), -1*top_k_values[0][i].item()) for i in range(k)]
    
    # Step 4: Generate neighbor nodes
    for token_id, neg_log_prob in top_k_token_neg_log_probs:
        new_token_ids = node.partial_sequences_token_ids[:idx_smallest_partial_sequence] + [node.partial_sequences_token_ids[idx_smallest_partial_sequence] + [token_id]] + node.partial_sequences_token_ids[idx_smallest_partial_sequence+1:]
        new_tokens = node.partial_sequences_tokens[:idx_smallest_partial_sequence] + [node.partial_sequences_tokens[idx_smallest_partial_sequence] + [tokenizer.convert_ids_to_tokens([token_id])[0]]] + node.partial_sequences_tokens[idx_smallest_partial_sequence+1:]
        new_g_score = node.g_score + neg_log_prob
        if heuristic != None:
            new_h_score = heuristic.compute(Node(new_token_ids, new_tokens, new_g_score, 0))
        else:
            new_h_score = 0
        
        neighbor = Node(
            partial_sequences_token_ids=new_token_ids,
            partial_sequences_tokens=new_tokens,
            g_score=new_g_score,
            h_score=new_h_score
        )
        neighbors.append(neighbor)

    # Step 5: Return list of neighbors
    return neighbors


def expand_best_child_first(node, ocr_model, processed_images, tokenizer, k=5, heuristic=None, device='mps'):
    neighbors = []

    # Gather indices whose sequences are *not* complete
    incomplete_idxs = [
        i for i, seq in enumerate(node.partial_sequences_token_ids)
        if not is_complete_sequence(seq)
    ]

    # Generate next tokens for each incomplete sequence
    for idx in incomplete_idxs:
        if node.next_token_predictions[idx] is None:
            pixel_values_image = processed_images[idx]
            input_ids = torch.tensor([node.partial_sequences_token_ids[idx]]).to(device)
            with torch.no_grad():
                # Forward pass
                outputs = ocr_model(pixel_values=pixel_values_image,
                                decoder_input_ids=input_ids)
                logits = outputs.logits

                # Get logits for next token
                next_token_logits = logits[:, -1, :]
                next_token_probs = torch.softmax(next_token_logits, dim=-1).squeeze(0)

                # Top-k by probability (largest probs = smallest neg-log)
                topk_probs, topk_indices = torch.topk(next_token_probs, k=k, largest=True)

                # Compute negative log probabilities
                neg_log_probs = -torch.log(topk_probs)

                # Convert token indices to token strings
                tokens = tokenizer.convert_ids_to_tokens(topk_indices.tolist())

            top_k_results = [(topk_indices[i].item(), neg_log_probs[i].item(), tokens[i]) for i in range(0, k)]
            smallest_neg_log_prob = neg_log_probs[0].item()
            node.next_token_predictions[idx] = (top_k_results, smallest_neg_log_prob)

    # Get target sequence with smallest neg-log prob
    idx_smallest_neg_log_prob_tuples = [(idx, node.next_token_predictions[idx][1]) for idx in incomplete_idxs]
    idx_smallest_neg_log_prob_tuples.sort(key=lambda x: x[1])  # Sort by smallest neg_log_prob
    idx, smallest_neg_log_prob = idx_smallest_neg_log_prob_tuples[0]
    top_k_results = node.next_token_predictions[idx][0]

    # Reset its next_token_predictions to None
    node.next_token_predictions[idx] = None

    # Generate neighbor nodes
    for token_id, neg_log_prob, token in top_k_results:
        new_token_ids = node.partial_sequences_token_ids[:idx] + [node.partial_sequences_token_ids[idx] + [token_id]] + node.partial_sequences_token_ids[idx+1:]
        new_tokens = node.partial_sequences_tokens[:idx] + [node.partial_sequences_tokens[idx] + [token]] + node.partial_sequences_tokens[idx+1:]
        new_g_score = node.g_score + neg_log_prob
        if heuristic != None:
            new_h_score = heuristic.compute(Node(new_token_ids, new_tokens, new_g_score, 0))
        else:
            new_h_score = 0
        
        neighbor = Node(
            partial_sequences_token_ids=new_token_ids,
            partial_sequences_tokens=new_tokens,
            g_score=new_g_score,
            h_score=new_h_score,
            next_token_predictions=copy.deepcopy(node.next_token_predictions)
        )
        neighbors.append(neighbor)

    return neighbors


def is_complete_sequence(partial_sequence_token_ids):
    return len(partial_sequence_token_ids) > 0 and partial_sequence_token_ids[-1] == EOS_ID


def is_complete_node(node):
    return all(is_complete_sequence(seq) for seq in node.partial_sequences_token_ids)


def A_star_decoding(ocr_model, processed_images, tokenizer, constraints, is_satisfiable, k=5, heuristic=None, max_iterations=None, max_time=None, device='mps', expand_type="left-to-right"):
    """
    Performs A* decoding using a priority queue based on f_score, with
    limits on the number of iterations and/or total inference time.
    Return None if either limit is reached before finding a valid complete sequence.

    Args:
        ocr_model (VisionEncoderDecoderModel): The TrOCR model.
        processed_images (List[torch.Tensor]): The list of preprocessed image inputs.
        tokenizer (PreTrainedTokenizer): The tokenizer used for decoding token IDs.
        constraints (Constraint): The applicable constraints.
        is_satisfiable (Callable[[Node, Constraint], bool]): Check if a node is still valid.
        k (int): Number of neighbors to consider at each expansion step.
        heuristic : Heuristic function for A*.
        max_iterations (int, optional): Maximum number of node expansions.
        max_time (float, optional): Maximum total decoding time _per image_ (in seconds).
        device (str): Device for model inference (e.g. 'cpu', 'cuda', 'mps').

    Returns:
        Node or None: The best valid and complete decoded node, or None if not found
        within the given limits.
    """
    if max_iterations is None and max_time is None:
        raise ValueError("You must specify either max_iterations or max_time")

    # Initial A* frontier
    start_node = Node(
        partial_sequences_token_ids=[[BOS_ID] for _ in processed_images],
        partial_sequences_tokens=[['<s>'] for _ in processed_images],
    )
    frontier = [start_node]
    frontier_set = {start_node.key}
    visited_set = set()

    iterations = 0
    start_ts = time.time() if max_time is not None else None
    # Scale total time by number of images
    time_limit = (max_time * len(processed_images)) if max_time is not None else None

    while frontier:
        current = heapq.heappop(frontier)
        frontier_set.remove(current.key)
        visited_set.add(current.key)
        iterations += 1

        # print(f"Iteration {iterations}: Current node sequences: {[seq for seq in current.partial_sequences_tokens]}")

        # Iteration limit check
        if max_iterations is not None and iterations > max_iterations:
            return None

        # Time limit check
        if time_limit is not None and (time.time() - start_ts) > time_limit:
            return None

        # If still valid under constraints
        if is_satisfiable(current, constraints):
            # Found a complete solution
            if is_complete_node(current):
                return current

            # Otherwise, expand
            if expand_type == "left-to-right":
                neighbors = expand(current, ocr_model, processed_images, tokenizer, k, heuristic, device)
            elif expand_type == "smallest-first":
                neighbors = expand_smallest_partial_string(current, ocr_model, processed_images, tokenizer, k, heuristic, device)
            elif expand_type == "best-child-first":
                neighbors = expand_best_child_first(current, ocr_model, processed_images, tokenizer, k, heuristic, device)

            for nbr in neighbors:
                if nbr.key in visited_set or nbr.key in frontier_set:
                    continue
                frontier_set.add(nbr.key)
                heapq.heappush(frontier, nbr)

    # no solution found
    return None


##### Functions for constrained decoding with independence assumption #####


def expand_with_independence_assumption(node, probabilities, k=5, heuristic=None, device='mps'):
    neighbors = []
    for idx_current_image in range(len(probabilities)):
        # Step 0: Check if partial sequence for selected image is already complete
        if is_complete_sequence(node.partial_sequences_token_ids[idx_current_image]):
            continue
        
        # Step 1: Get top-k next tokens for the current image and partial sequence
        current_prefix = "".join(node.partial_sequences_tokens[idx_current_image][1:])  # Join tokens to form the prefix string
        try:
            top_k_tokens = probabilities[idx_current_image][len(current_prefix)][:k]
        except:
            return neighbors

        # Step 2: Generate neighbor nodes
        for token_id, neg_log_prob, token in top_k_tokens:
            new_token_ids = node.partial_sequences_token_ids[:idx_current_image] + [node.partial_sequences_token_ids[idx_current_image] + [token_id]] + node.partial_sequences_token_ids[idx_current_image+1:]
            new_tokens = node.partial_sequences_tokens[:idx_current_image] + [node.partial_sequences_tokens[idx_current_image] + [token]] + node.partial_sequences_tokens[idx_current_image+1:]
            new_g_score = node.g_score + neg_log_prob
            if heuristic != None:
                new_h_score = heuristic.compute(Node(new_token_ids, new_tokens, new_g_score, 0))
            else:
                new_h_score = 0
            
            neighbor = Node(
                partial_sequences_token_ids=new_token_ids,
                partial_sequences_tokens=new_tokens,
                g_score=new_g_score,
                h_score=new_h_score
            )
            neighbors.append(neighbor)

        # Step 3: Return list of neighbors early to enforce left-to-right decoding of text fields
        return neighbors
        
    # Return the list of neighbors
    return neighbors


def A_star_decoding_with_independence_assumption(probabilities, constraints, is_satisfiable, k=5, heuristic=None, max_iterations=None, max_time=None, device='mps'):
    if max_iterations is None and max_time is None:
        raise ValueError("You must specify either max_iterations or max_time")

    # Initial A* frontier
    start_node = Node(
        partial_sequences_token_ids=[[BOS_ID] for _ in probabilities],
        partial_sequences_tokens=[['<s>'] for _ in probabilities],
    )
    frontier = [start_node]
    frontier_set = {start_node.key}
    visited_set = set()

    iterations = 0
    start_ts = time.time() if max_time is not None else None
    # Scale total time by number of images
    time_limit = (max_time * len(probabilities)) if max_time is not None else None

    while frontier:
        current = heapq.heappop(frontier)
        frontier_set.remove(current.key)
        visited_set.add(current.key)
        iterations += 1
        # print(iterations, current.partial_sequences_tokens)

        # Iteration limit check
        if max_iterations is not None and iterations > max_iterations:
            return None

        # Time limit check
        if time_limit is not None and (time.time() - start_ts) > time_limit:
            return None

        # If still valid under constraints
        if is_satisfiable(current, constraints):
            # Found a complete solution
            if is_complete_node(current):
                return current

            # Otherwise, expand
            neighbors = expand_with_independence_assumption(current, probabilities, k, heuristic, device)
            for nbr in neighbors:
                if nbr.key in visited_set or nbr.key in frontier_set:
                    continue
                frontier_set.add(nbr.key)
                heapq.heappush(frontier, nbr)

    # no solution found
    return None


##### Functions for constrained decoding with VLM #####


def is_complete_node_VLM(node, processor):
    # A node is complete if all its partial sequences end with EOS_ID
    if all(len(seq) > 0 for seq in node.partial_sequences_token_ids):
        return all(seq[-1] == processor.tokenizer.eos_token_id for seq in node.partial_sequences_token_ids)
    else:
        return False


def A_star_decoding_VLM(model, processor, image, prompt, constraints, is_satisfiable, k=5, heuristic=None, max_iterations=None, max_time=None, device='mps', expand_type="left-to-right"):
    from qwen_vl_utils import process_vision_info

    """
    A* decoding algorithm for VLM-based neurosymbolic OCR without text detection. This version takes a single image and initial prompt, and constrains the VLM's single output token sequence.
    Designed for use with Qwen-3-VL-Instruct variants.
    """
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
        Expansion function for A* decoding. Given a node, generates its neighbors by expanding the next token in the sequence using the VLM. Returns a list of neighbor nodes.
        For VLM-based decoding, we assume a single sequence of tokens is being generated, so we expand that sequence by one token at a time.
        The expansion uses the VLM to generate the next token probabilities, and creates new nodes for the top-k most likely next tokens.
        Each new node will have the new token appended to its partial sequence, and its score updated based on the model's output and the heuristic.
        """
        neighbors = []

        # Step 1: Prepare inputs of the current node
        token_ids_to_append = torch.tensor(node.partial_sequences_token_ids[0], dtype=torch.long, device=device)
        inputs = append_token_ids_to_multimodal_inputs(initial_inputs, token_ids_to_append)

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
            new_partial_sequence_token_ids = node.partial_sequences_token_ids[0] + [new_token_id]
            new_partial_sequence_tokens = node.partial_sequences_tokens[0] + [processor.tokenizer.convert_ids_to_tokens(new_token_id)]
            new_g_score = node.g_score + new_neg_logprob
            if heuristic != None:
                new_h_score = heuristic.compute(Node([new_partial_sequence_token_ids], [new_partial_sequence_tokens], new_g_score, 0))
            else:
                new_h_score = 0
            new_node = Node(
                partial_sequences_token_ids=[new_partial_sequence_token_ids],
                partial_sequences_tokens=[new_partial_sequence_tokens],
                g_score = new_g_score,
                h_score = new_h_score,
            )
            neighbors.append(new_node)

        return neighbors


    ##### Start the decoding #####


    if max_iterations is None and max_time is None:
        raise ValueError("You must specify either max_iterations or max_time")

    # Setup initial token sequence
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
    initial_inputs = processor(
        text=[initial_text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(device)

    # Initial A* frontier
    start_node = Node(
        partial_sequences_token_ids=[[]],
        partial_sequences_tokens=[[]],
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
        # print(f"\nIteration {iterations}: Current node tokens: {current.partial_sequences_tokens[0]}, g_score: {current.g_score}, h_score: {current.h_score}, f_score: {current.f_score}")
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
        if is_satisfiable(current, constraints, processor):
            # Found a complete solution
            if is_complete_node_VLM(current, processor):
                return current

            # Otherwise, expand
            if expand_type == "left-to-right":
                neighbors = expand(current, initial_inputs, model, processor, k, heuristic, device)
            else:
                raise ValueError(f"Unsupported expand_type: {expand_type}")

            for nbr in neighbors:
                if nbr.key in visited_set or nbr.key in frontier_set:
                    continue
                frontier_set.add(nbr.key)
                heapq.heappush(frontier, nbr)

    # no solution found
    return None
