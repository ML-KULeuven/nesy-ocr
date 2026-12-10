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
from neurosymbolic_ocr.decoding.astar import is_complete_node, is_complete_sequence, expand, expand_smallest_partial_string, A_star_decoding
from experiments.fintabnet.finetuning_per_epoch.generate_annotations import generate_supervised_finetuning_dataset, generate_neural_finetuning_dataset, generate_neurosymbolic_finetuning_dataset, save_ocr_dataset, SavedOCRDataset
from experiments.fintabnet.finetuning_per_epoch.run_evaluation import evaluation_with_logging
from experiments.fintabnet.finetuning_per_epoch.lightning_module import LitTrOCR, JsonMetricsLogger

import torch
import time
import numpy as np
import torch.nn.functional as F
import matplotlib.pyplot as plt
from tqdm import tqdm
from torchmetrics.text import CharErrorRate
import pytorch_lightning as pl
import os
import json
from typing import List, Dict
from dataclasses import dataclass
from torch.utils.data import Dataset as TorchDataset
from torch.utils.data import DataLoader
from transformers import default_data_collator
from PIL import Image
from transformers import get_cosine_schedule_with_warmup


##### Main fine-tuning script #####


def fine_tune(model, processor, train_ds, val_ds, test_ds, random_seed, output_dir, results_dir, batch_size, lr, epochs, num_workers, device):
    # Global seeding for Python, NumPy, PyTorch, and DataLoader workers
    pl.seed_everything(random_seed, workers=True)

    # Data loaders
    collator = default_data_collator
    g = torch.Generator()
    g.manual_seed(random_seed)
    train_loader = DataLoader(train_ds, batch_size, shuffle=True, num_workers=num_workers, collate_fn=collator, pin_memory=False, generator=g)    # pinning is CUDA-only; disable on MPS
    val_loader = DataLoader(val_ds,   batch_size, shuffle=False, num_workers=num_workers, collate_fn=collator, pin_memory=False)
    test_loader = DataLoader(test_ds, batch_size, shuffle=False, num_workers=num_workers, collate_fn=collator, pin_memory=False)

    # New lightning module
    steps_per_epoch = len(train_loader)
    lit = LitTrOCR(
        model=model,
        processor=processor,
        lr=lr,
        weight_decay=0.01,
        warmup_ratio=0.05,
        max_epochs=epochs,
        train_steps_per_epoch=max(1, steps_per_epoch),
    )

    # Trainer with JSON metrics logger
    results_dir = Path(results_dir)
    metrics_logger = JsonMetricsLogger(results_dir / "fine_tuning_metrics.json")

    trainer = pl.Trainer(
        default_root_dir=output_dir,
        max_epochs=epochs,
        accelerator=device.type,
        devices=1,
        gradient_clip_val=1.0,
        log_every_n_steps=1,
        limit_val_batches=10,
        val_check_interval=0.25,   # validate 4x/epoch
        enable_checkpointing=False, # set to True (see ModelCheckPoint callback) to enable model saving 
        deterministic=True,        # ← extra determinism where possible
        num_sanity_val_steps=0,  # disable sanity validation
        callbacks=[
            # pl.callbacks.ModelCheckpoint(
            #     save_top_k=1,
            #     monitor="val_loss",
            #     mode="min",
            #     save_last=False,
            #     every_n_epochs=1,
            # ),
            metrics_logger,  # ⬅ here
        ],
    )

    # Evaluate before training
    print("Evaluating before fine-tuning:")
    trainer.validate(lit, val_loader)
    trainer.test(lit, test_loader)

    # Fine-tune
    print("Starting fine-tuning:")
    trainer.fit(lit, train_loader, [val_loader, test_loader])

    # Evaluate after training
    print("Evaluating after fine-tuning:")
    trainer.validate(lit, val_loader)
    trainer.test(lit, test_loader)

    return lit.model.to(device)


if __name__ == "__main__":
    # Create settings
    config_dict = {
        # Data
        "train_partition_size": (train_partition_size := 5),
        "val_partition_size": (val_partition_size := 2),
        "test_partition_size": (test_partition_size := 0),
        "results_dir": (results_dir := str(PROJECT_ROOT / "outputs" / "fintabnet" / "finetuning_per_epoch" / "val_results" / "run5") + "/"),
        "random_seed": (random_seed := 42),
        "noise_intensity": (noise_intensity := 0.0),
        "dpi": (dpi := 300),

        # Neurosymbolic inference settings
        "k": (k := 20),
        "max_iterations": (max_iterations := None),
        "max_time": (max_time := 2),
        "heuristic": (heuristic := "GeometricMean"),
        "expand_type": (expand_type := "best-child-first"),

        # Fine-tuning settings
        "max_length": (max_length := 16),   # max length for tokenizer during fine-tuning
        "output_dir": (output_dir := "./trocr-pl"),
        "batch_size": (batch_size := 2),
        "lr": (lr := 1e-5),
        "epochs": (epochs := 5),
        "num_workers": (num_workers := 0),
    }

    # Set device
    device = torch.device("mps" if torch.has_mps else "cpu") # torch.device(f"cuda:{device_number}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model and processor
    model, processor, tokenizer = load_neural_ocr_model(device)

    # Load data for neurosymbolic inference
    train_annotations = load_cleaned_fintabnet_data("train")[:train_partition_size]
    val_annotations = load_cleaned_fintabnet_data("val")[:val_partition_size]
    test_annotations = load_cleaned_fintabnet_data("test")[:test_partition_size]

    # Save config
    append_to_json(Path(results_dir) / "fine_tuning_config.json", config_dict)

    # Generate and save fine-tuning datasets
    # images, texts = generate_neurosymbolic_finetuning_dataset(train_annotations, model, processor, tokenizer, dpi, noise_intensity, random_seed, k, device, max_iterations, max_time, heuristic, expand_type)
    # images, texts = generate_neural_finetuning_dataset(train_annotations, model, processor, dpi, noise_intensity, random_seed, device)
    images, texts = generate_supervised_finetuning_dataset(train_annotations, dpi, noise_intensity, random_seed)
    save_ocr_dataset(images, texts, out_dir="cropped_images/train", prefix="cropped_image")
    images, texts = generate_supervised_finetuning_dataset(val_annotations, dpi, noise_intensity, random_seed)
    save_ocr_dataset(images, texts, out_dir="cropped_images/val", prefix="cropped_image")
    images, texts = generate_supervised_finetuning_dataset(test_annotations, dpi, noise_intensity, random_seed)
    save_ocr_dataset(images, texts, out_dir="cropped_images/test", prefix="cropped_image")
    print("Finished generating fine-tuning datasets.")

    # Load saved fine-tuning datasets
    train_ds = SavedOCRDataset(root_dir="cropped_images/train", processor=processor, max_length=max_length)
    print("Length train dataset:", len(train_ds))
    val_ds = SavedOCRDataset(root_dir="cropped_images/val", processor=processor, max_length=max_length)
    print("Length val dataset:", len(val_ds))
    test_ds = SavedOCRDataset(root_dir="cropped_images/test", processor=processor, max_length=max_length)
    print("Length test dataset:", len(test_ds))

    # # Neurosymbolic inference before fine-tuning
    # print("##### Evaluating neurosymbolic OCR before fine-tuning #####")
    # if len(val_annotations) > 0:
    #     print("On validation set:")
    #     results = evaluation_with_logging("val", val_annotations, model, processor, tokenizer, log_filepath=Path(results_dir) / "evaluation_before_finetuning.json", k=k, max_iterations=max_iterations, max_time=max_time, dpi=dpi, noise_intensity=noise_intensity, noise_seed=random_seed, heuristic=heuristic, device=device, expand_type=expand_type)
    # if len(test_annotations) > 0:
    #     print("On test set:")
    #     results = evaluation_with_logging("test", test_annotations, model, processor, tokenizer, log_filepath=Path(results_dir) / "evaluation_before_finetuning.json", k=k, max_iterations=max_iterations, max_time=max_time, dpi=dpi, noise_intensity=noise_intensity, noise_seed=random_seed, heuristic=heuristic, device=device, expand_type=expand_type)

    # Fine-tune the model
    print("##### Starting fine-tuning process #####")
    model = fine_tune(model, processor, train_ds, val_ds, test_ds, random_seed, output_dir, results_dir, batch_size, lr, epochs, num_workers, device=device)

    # # Neurosymbolic inference after fine-tuning
    # print("##### Evaluating neurosymbolic OCR after fine-tuning #####")
    # if len(val_annotations) > 0:
    #     print("On val set:")
    #     results = evaluation_with_logging("val", val_annotations, model, processor, tokenizer, log_filepath=Path(results_dir) / "evaluation_after_finetuning.json", k=k, max_iterations=max_iterations, max_time=max_time, dpi=dpi, noise_intensity=noise_intensity, noise_seed=random_seed, heuristic=heuristic, device=device, expand_type=expand_type)
    # if len(test_annotations) > 0:
    #     print("On test set:")
    #     results = evaluation_with_logging("test", test_annotations, model, processor, tokenizer, log_filepath=Path(results_dir) / "evaluation_after_finetuning.json", k=k, max_iterations=max_iterations, max_time=max_time, dpi=dpi, noise_intensity=noise_intensity, noise_seed=random_seed, heuristic=heuristic, device=device, expand_type=expand_type)
