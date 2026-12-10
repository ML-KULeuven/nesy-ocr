import torch


##### Helper functions for evaluating neurosymbolic OCR with the independence assumption #####


def predict_top_k_next_tokens(pixel_values_image, prefix_string, model, tokenizer, k, device):
    """
    Given an image and a prefix string, predict the top k next tokens using the neural OCR model.
    """
    # Ensure model in eval mode
    model.eval()

    # Tokenize prefix
    encoding = tokenizer(prefix_string, return_tensors="pt")

    # Drop trailing EOS so decoder only sees prefix + BOS
    input_ids = encoding.input_ids[:, :-1].to(device)

    with torch.no_grad():
        # Forward pass
        outputs = model(pixel_values=pixel_values_image,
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

    return [(topk_indices[i].item(), neg_log_probs[i].item(), tokens[i]) for i in range(0, k)]


def construct_probabilities_with_independence_assumption_single_image(pixel_values_image, neural_result, model, tokenizer, k=5, device='mps'):
    """
    Return a list of lists of tuples, a single list for each i in range(0, len(nerual_result)).
    """
    top_k_next_tokens_per_prefix_length = []

    for i in range(0, len(neural_result)+1):
        prefix_string = neural_result[:i]

        # Get top-k next tokens
        top_k_next_tokens = predict_top_k_next_tokens(
            pixel_values_image, prefix_string, model, tokenizer, k, device)

        # Append to list
        top_k_next_tokens_per_prefix_length.append(top_k_next_tokens)
    
    return top_k_next_tokens_per_prefix_length


def construct_probabilities_with_independence_assumption(pixel_values_images, neural_results, model, tokenizer, k=5, device='mps'):
    results_per_image = []

    for i in range(0, len(neural_results)):
        pixel_values_image = pixel_values_images[i]
        neural_result = neural_results[i]

        # Get top-k next tokens per prefix length for this image
        top_k_next_tokens_per_prefix_length = construct_probabilities_with_independence_assumption_single_image(
            pixel_values_image, neural_result, model, tokenizer, k, device)

        results_per_image.append(top_k_next_tokens_per_prefix_length)

    return results_per_image


def construct_probabilities_with_independence_assumption_single_image_parallel(
        pixel_values_image: torch.Tensor,
        neural_result: str,
        model,
        tokenizer,
        k: int = 5,
        device: torch.device = torch.device('cpu')):
    """
    Compute top-k next-token predictions for every prefix of `neural_result` in parallel.

    Returns a list (length = len(neural_result)+1) of lists of tuples
    (token_id, neg_log_prob, token_str) for each prefix.
    """
    # Generate all prefix strings: from empty to full
    prefixes = [neural_result[:i] for i in range(0, len(neural_result) + 1)]

    # Turn your raw prefixes into padded sequences of *just* token IDs (no specials):
    encoding = tokenizer(
        prefixes,                  # e.g. ["", "H", "He", "Hel", …]
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,  # ← no BOS/EOS/PAD injected
    )
    input_ids = encoding.input_ids.to(device)            # shape (B, L)
    attention_mask = encoding.attention_mask.to(device)  # shape (B, L)

    # Prepend BOS to *every* sequence:
    batch_size = input_ids.size(0)
    bos_column = torch.tensor([[0]] * batch_size, dtype=input_ids.dtype, device=device)    # BOS_ID = 0
    decoder_input_ids = torch.cat([bos_column, input_ids], dim=1)              # shape (B, L+1)
    decoder_attention_mask = torch.cat([torch.ones((batch_size, 1), dtype=attention_mask.dtype, device=device), attention_mask], dim=1)               # shape (B, L+1)

    # print(prefixes)
    # print(decoder_input_ids)
    # print(decoder_attention_mask)

    # Prepare a batch of identical images
    batch_size = len(prefixes)
    if pixel_values_image.ndim == 3:
        pixel_batch = pixel_values_image.unsqueeze(0).repeat(batch_size, 1, 1, 1).to(device)
    else:
        pixel_batch = pixel_values_image.repeat(batch_size, 1, 1, 1).to(device)

    with torch.no_grad():
        outputs = model(pixel_values=pixel_batch,
                        decoder_input_ids=decoder_input_ids,
                        decoder_attention_mask=decoder_attention_mask
                        )       
        logits = outputs.logits  # (batch_size, seq_len, vocab_size)

        # Extract logits for next-token position
        next_logits = logits[:, -1, :]
        probs = torch.softmax(next_logits, dim=-1)

        # Top-k per prefix in parallel
        topk_probs, topk_indices = torch.topk(probs, k=k, dim=-1, largest=True)
        neg_log_probs = -torch.log(topk_probs)

    # Decode tokens per prefix
    tokens_per_prefix = [tokenizer.convert_ids_to_tokens(indices.tolist())
                         for indices in topk_indices]

    # Assemble results as list of lists of (id, neg_log_prob, token)
    results = []
    for indices_row, neg_row, tok_row in zip(topk_indices, neg_log_probs, tokens_per_prefix):
        prefix_results = []
        for i, idx in enumerate(indices_row):
            prefix_results.append((idx.item(), neg_row[i].item(), tok_row[i]))
        results.append(prefix_results)

    return results


def construct_probabilities_with_independence_assumption_parallel(pixel_values_images, neural_results, model, tokenizer, k=5, device='mps'):
    results_per_image = []

    for i in range(0, len(neural_results)):
        pixel_values_image = pixel_values_images[i]
        neural_result = neural_results[i]

        # Get top-k next tokens per prefix length for this image
        top_k_next_tokens_per_prefix_length = construct_probabilities_with_independence_assumption_single_image_parallel(
            pixel_values_image, neural_result, model, tokenizer, k, device)

        results_per_image.append(top_k_next_tokens_per_prefix_length)

    return results_per_image
