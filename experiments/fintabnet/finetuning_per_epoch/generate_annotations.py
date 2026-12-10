from cpmpy import *
import sys
from pathlib import Path
import shutil

PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists())
for path in (PROJECT_ROOT / "src", PROJECT_ROOT):
    path = str(path)
    if path not in sys.path:
        sys.path.insert(0, path)

from neurosymbolic_ocr.evaluation.runners import neural_OCR_evaluation, neurosymbolic_OCR_evaluation, print_evaluation_result, append_to_json
from neurosymbolic_ocr.models.trocr import load_neural_ocr_model, multiple_images_to_pixel_values, neural_OCR_multiple_images_token_output, neural_OCR, BOS_ID, EOS_ID, neural_OCR_multiple_images
from experiments.fintabnet.dataset import pdf_to_image, custom_scanned_effect_image, load_cleaned_fintabnet_data, get_cropped_cell_image_and_text, get_multiple_cropped_cell_images_and_text, visualize_html, visualize_multiple_cells
from experiments.fintabnet.constraints import is_satisfiable, TabularFormulaConstraint
from experiments.fintabnet.dataset import post_process_string
from neurosymbolic_ocr.node import Node
import torch
import time
import numpy as np
from tqdm import tqdm
import json
from torch.utils.data import Dataset as TorchDataset
from PIL import Image


##### Fine-tuning dataset generation functions #####


def generate_supervised_finetuning_dataset(annotations, dpi=300, noise_intensity=0.1, noise_seed=42):
    images = []
    texts = []
    for table in tqdm(annotations):
            numerical_range = table['indices_numerical_content']
            orientation = table["constraints"][0]["orientation"]
            if orientation == 'COLUMN':      
                numerical_range = list(zip(*numerical_range))
            # Create image
            image = custom_scanned_effect_image(pdf_to_image(table['filepath'], dpi), noise_intensity, noise_seed)
            # # Threshold
            # image= (
            #         image.convert("L")  # grayscale
            #         .point(lambda p: 255 if p >= 128 else 0, mode="L")  # thresholded grayscale
            #         .convert("RGB")  # back to RGB (3 channels)
            #     )                      # grayscale (8-bit)
            for i in range(len(numerical_range)):
                cell_indices = numerical_range[i]
                cropped_images, ground_truth_strings = get_multiple_cropped_cell_images_and_text(table, image, cell_indices, dpi)

                # Flip
                cropped_images = [img.transpose(Image.FLIP_LEFT_RIGHT) for img in cropped_images]

                ground_truth_strings = [post_process_string(s) for s in ground_truth_strings]
                images.extend(cropped_images)
                texts.extend(ground_truth_strings)
    return images, texts


def generate_neural_finetuning_dataset(annotations, model, processor, dpi=300, noise_intensity=0.1, noise_seed=42, device="cpu"):
    images = []
    texts = []
    total = 0
    correct = 0
    neural_correct = 0
    print("Generating neural fine-tuning dataset...")
    for table in tqdm(annotations):
            numerical_range = table['indices_numerical_content']
            orientation = table["constraints"][0]["orientation"]
            if orientation == 'COLUMN':      
                numerical_range = list(zip(*numerical_range))
            # Create image
            image = custom_scanned_effect_image(pdf_to_image(table['filepath'], dpi), noise_intensity, noise_seed)
            for i in range(len(numerical_range)):
                cell_indices = numerical_range[i]
                cropped_images, ground_truth_strings = get_multiple_cropped_cell_images_and_text(table, image, cell_indices, dpi)
                ground_truth_strings = [post_process_string(s) for s in ground_truth_strings]

                # Neurosymbolic inference to produce training labels
                # Construct constraints, assume all constraints have the same orientation as the first constraint
                constraints = []
                for constraint_dict in table["constraints"]:
                    if constraint_dict["orientation"] == orientation:       # Assume that all constraints have identical orientation
                        constraints.append(TabularFormulaConstraint(constraint_dict['type'], constraint_dict['orientation'], constraint_dict['arguments'], constraint_dict['result']))

                # Neural OCR
                neural_tokens, neural_token_ids = neural_OCR_multiple_images_token_output(model, processor, cropped_images, device, return_ids=True)
                neural_node = Node(neural_token_ids, neural_tokens)

                if is_satisfiable(neural_node, constraints):
                    total_cells, neural_correct_cells, _ , neural_ocr_result_list = neural_OCR_evaluation(cropped_images, ground_truth_strings, model, processor, post_process_string, device=device)       
                    images.extend(cropped_images)
                    texts.extend(neural_ocr_result_list)
                    total += total_cells
                    correct += neural_correct_cells
                    neural_correct += neural_correct_cells

    print(f"Neural accuracy on new dataset: {neural_correct}/{total} = {neural_correct/total:.2%}")
    return images, texts


def generate_neurosymbolic_finetuning_dataset(annotations, model, processor, tokenizer, dpi=300, noise_intensity=0.1, noise_seed=42, k=10, device="cpu", max_iterations=None, max_time=2, heuristic="GeometricMean", expand_type="left-to-right"):
    images = []
    texts = []
    total = 0
    correct = 0
    neural_correct = 0
    print("Generating neurosymbolic fine-tuning dataset...")
    for table in tqdm(annotations):
            numerical_range = table['indices_numerical_content']
            orientation = table["constraints"][0]["orientation"]
            if orientation == 'COLUMN':      
                numerical_range = list(zip(*numerical_range))
            # Create image
            image = custom_scanned_effect_image(pdf_to_image(table['filepath'], dpi), noise_intensity, noise_seed)
            for i in range(len(numerical_range)):
                cell_indices = numerical_range[i]
                cropped_images, ground_truth_strings = get_multiple_cropped_cell_images_and_text(table, image, cell_indices, dpi)
                ground_truth_strings = [post_process_string(s) for s in ground_truth_strings]

                # Neurosymbolic inference to produce training labels
                # Construct constraints, assume all constraints have the same orientation as the first constraint
                constraints = []
                for constraint_dict in table["constraints"]:
                    if constraint_dict["orientation"] == orientation:       # Assume that all constraints have identical orientation
                        constraints.append(TabularFormulaConstraint(constraint_dict['type'], constraint_dict['orientation'], constraint_dict['arguments'], constraint_dict['result']))
                total_cells, correct_cells, all_correct, ocr_result_list, defaults_to_neural_results = neurosymbolic_OCR_evaluation(cropped_images, ground_truth_strings, constraints, model, processor, tokenizer, is_satisfiable, post_process_string, k, max_iterations, max_time, heuristic=heuristic, device=device, expand_type=expand_type)
                _, neural_correct_cells, _ , _ = neural_OCR_evaluation(cropped_images, ground_truth_strings, model, processor, post_process_string, device=device)
                                   
                if not defaults_to_neural_results:
                    images.extend(cropped_images)
                    texts.extend(ocr_result_list)
                    total += total_cells
                    correct += correct_cells
                    neural_correct += neural_correct_cells

    print(f"Neurosymbolic accuracy on new dataset: {correct}/{total} = {correct/total:.2%}")
    print(f"       Neural accuracy on new dataset: {neural_correct}/{total} = {neural_correct/total:.2%}")
    return images, texts


def save_ocr_dataset(images, texts, out_dir, prefix="cropped_image"):
    """
    Save images and texts to disk.

    out_dir/
      images/
        prefix_000000.png
        prefix_000001.png
        ...
      annotations.jsonl   # {"image_path": "images/prefix_000000.png", "text": "..."}
    """
    out_dir = Path(out_dir)

    # ⚠️ DANGER: this deletes *everything* in out_dir
    if out_dir.exists():
        shutil.rmtree(out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    ann_path = out_dir / "annotations.jsonl"

    with ann_path.open("w", encoding="utf-8") as f:
        for idx, (img, text) in enumerate(zip(images, texts)):
            filename = f"{prefix}_{idx:06d}.png"
            img_path = img_dir / filename

            # Handle PIL or numpy images
            if isinstance(img, np.ndarray):
                img = Image.fromarray(img)

            img.save(img_path)

            record = {
                "image_path": str(img_path.relative_to(out_dir)),
                "text": text,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


class SavedOCRDataset(TorchDataset):
    def __init__(self, root_dir, processor, max_length=16):
        self.root_dir = Path(root_dir)
        self.processor = processor
        self.max_length = max_length
        self.samples = []

        ann_path = self.root_dir / "annotations.jsonl"
        with ann_path.open("r", encoding="utf-8") as f:
            for line in f:
                self.samples.append(json.loads(line))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rec = self.samples[idx]
        img_path = self.root_dir / rec["image_path"]
        text = rec["text"]

        image = Image.open(img_path).convert("RGB")
        
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)
        labels = self.processor.tokenizer(text, 
                                          # add_special_tokens=True, 
                                          # return_tensors="pt",
                                          padding="max_length",
                                          max_length=self.max_length).input_ids
        
        # Important: make sure that PAD tokens are ignored by the loss function
        labels = [label if label != self.processor.tokenizer.pad_token_id else -100 for label in labels]
        return {"pixel_values": pixel_values, "labels": torch.tensor(labels)}
