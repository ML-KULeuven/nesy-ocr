from transformers import TrOCRProcessor, VisionEncoderDecoderModel, logging
import torch
import torch.nn.functional as F
import os

BOS_ID = 0  # <s>
EOS_ID = 2  # </s>


##### Functions neural OCR #####


logging.set_verbosity_error()      # or logging.set_verbosity_warning(


def load_neural_ocr_model(device="cpu", model_name="microsoft/trocr-base-printed"):
    processor = TrOCRProcessor.from_pretrained(model_name)
    model = VisionEncoderDecoderModel.from_pretrained(model_name).to(device)
    tokenizer = processor.tokenizer
    return model, processor, tokenizer


def image_to_pixel_values(image, processor, device):
    return processor(images=image, return_tensors="pt").pixel_values.to(device)


def multiple_images_to_pixel_values(images, processor, device):
    return [processor(images=image, return_tensors="pt").pixel_values.to(device) for image in images]


def neural_OCR(model, processor, image, device):
    pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
    # Generate output
    with torch.no_grad():
        generated_ids = model.generate(
            pixel_values,
            # max_length=20,  # you can adjust max length if needed
        )
    # Decode output
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    # print("Neural OCR output:", generated_text)

    return generated_text


def neural_OCR_multiple_images(model, processor, images, device, max_length=20):
    generated_text = []
    for image in images:
        pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
        # Generate output
        with torch.no_grad():
            generated_ids = model.generate(
                pixel_values,
                max_length=max_length,  # you can adjust max length if needed
            )
        # Decode output
        generated_text.append(processor.batch_decode(generated_ids, skip_special_tokens=True)[0])
    # print("Neural OCR output:", generated_text)

    return generated_text


def neural_OCR_multiple_images_token_output(model, processor, images, device, return_ids=False):
    generated_tokens = []
    generated_ids_list = []

    model.eval()
    for image in images:
        pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
        
        with torch.inference_mode():
            generated_ids = model.generate(pixel_values, 
                                           max_length=50,  # you can adjust max length if needed
                                           )

        # Convert to token strings with specials preserved
        tokens = processor.tokenizer.convert_ids_to_tokens(
            generated_ids[0],
            skip_special_tokens=False
        )

        generated_tokens.append(tokens)
        generated_ids_list.append(generated_ids[0].cpu().tolist())

    if not return_ids:
        return generated_tokens
    else:
        return generated_tokens, generated_ids_list


def candidate_sequence_neg_log_probability(model, processor, tokens, image, device):
    if len(tokens) == 0:
        raise ValueError("tokens must contain at least one token")

    token_ids = tokens
    if not all(isinstance(token, int) for token in token_ids):
        token_ids = processor.tokenizer.convert_tokens_to_ids(token_ids)

    if token_ids[0] != BOS_ID:
        token_ids = [BOS_ID] + token_ids
    if len(token_ids) < 2:
        raise ValueError("tokens must contain at least one token after the BOS token")

    pixel_values = image_to_pixel_values(image, processor, device)
    decoder_input_ids = torch.tensor([token_ids[:-1]], device=device)
    target_ids = torch.tensor(token_ids[1:], device=device)

    with torch.inference_mode():
        outputs = model(pixel_values=pixel_values, decoder_input_ids=decoder_input_ids)
        log_probs = F.log_softmax(outputs.logits[0], dim=-1)

    target_log_probs = log_probs[torch.arange(target_ids.shape[0], device=device), target_ids]
    return -target_log_probs.sum().item()
