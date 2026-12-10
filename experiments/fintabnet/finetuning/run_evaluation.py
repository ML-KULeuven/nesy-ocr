from cpmpy import *
import sys
from pathlib import Path

PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists())
for path in (PROJECT_ROOT / "src", PROJECT_ROOT):
    path = str(path)
    if path not in sys.path:
        sys.path.insert(0, path)

from neurosymbolic_ocr.evaluation.runners import neural_OCR_evaluation, neurosymbolic_OCR_evaluation, print_evaluation_result, append_to_json
from neurosymbolic_ocr.models.trocr import load_neural_ocr_model
from experiments.fintabnet.dataset import post_process_string, pdf_to_image, custom_scanned_effect_image, load_constrained_fintabnet_data, get_cropped_cell_image_and_text, get_multiple_cropped_cell_images_and_text
from experiments.fintabnet.constraints import is_satisfiable, TabularFormulaConstraint, is_satisfiable_simple
from experiments.fintabnet.finetuning.lightning_module import LitTrOCR
import time
from tqdm import tqdm


##### Functions evaluation #####


def evaluation(tables, model, processor, tokenizer, k=30, max_iterations=None, max_time=None, dpi=300, noise_intensity=0.0, noise_seed=42, heuristic="GeometricMean", device="cpu", expand_type="left-to-right"):
    total_cells = 0
    correct_cells_neurosymbolic = 0
    correct_cells_neural = 0
    total_time_neural = 0
    total_time_neurosymbolic = 0
    default_to_neural_results = []
    total_tables = len(tables)
    neurosymbolic_tables_correct = 0
    neural_tables_correct = 0

    for i, table in tqdm(enumerate(tables), total=len(tables)):
        # Construct constraints, assume all constraints have the same orientation as the first constraint
        constraints = []
        orientation = table["constraints"][0]["orientation"]
        for constraint_dict in table["constraints"]:
            if constraint_dict["orientation"] == orientation:       # Assume that all constraints have identical orientation
                constraints.append(TabularFormulaConstraint(constraint_dict['type'], constraint_dict['orientation'], constraint_dict['arguments'], constraint_dict['result']))
        
        # Create image
        image = custom_scanned_effect_image(pdf_to_image(table['filepath'], dpi=dpi), noise_intensity, noise_seed + i)  # Different seed per table

        # Go over all rows or columns
        has_defaulted = False
        all_correct_neural = True
        all_correct_neurosymbolic = True
        numerical_range = table['indices_numerical_content']
        if orientation == 'COLUMN':      
            numerical_range = list(zip(*numerical_range))

        for cell_indices in numerical_range:
            cropped_images, ground_truth_strings = get_multiple_cropped_cell_images_and_text(table, image, cell_indices, dpi=dpi)
            ground_truth_strings = [post_process_string(str) for str in ground_truth_strings]

            # Neurosymbolic OCR timing
            start_ns = time.time()
            neurosymbolic_result = neurosymbolic_OCR_evaluation(cropped_images, ground_truth_strings, constraints, model, processor, tokenizer, is_satisfiable, post_process_string, k, max_iterations, max_time, heuristic=heuristic, device=device, expand_type=expand_type)
            total_time_neurosymbolic += time.time() - start_ns

            # Neural OCR timing
            start_n = time.time()
            neural_result = neural_OCR_evaluation(cropped_images, ground_truth_strings, model, processor, post_process_string, device)
            total_time_neural += time.time() - start_n

            # Update stats
            total_cells += neurosymbolic_result[0]
            correct_cells_neurosymbolic += neurosymbolic_result[1]
            correct_cells_neural += neural_result[1]
            if neurosymbolic_result[4] == True:
                has_defaulted = True
            if neurosymbolic_result[0] != neurosymbolic_result[1]:
                all_correct_neurosymbolic = False
            if neural_result[0] != neural_result[1]:
                all_correct_neural = False

        # Update stats for the entire table
        if has_defaulted:
            default_to_neural_results.append(i)
        if all_correct_neurosymbolic:
            neurosymbolic_tables_correct += 1
        if all_correct_neural:
            neural_tables_correct += 1

        # print(f"Table {i} processed. Defaulted to neural results: {has_defaulted}")

    # Compute average times per cell
    avg_time_per_constrained_cell_neurosymbolic = total_time_neurosymbolic / total_cells if total_cells else 0
    avg_time_per_constrained_cell_neural = total_time_neural / total_cells if total_cells else 0

    return (
        total_cells,
        correct_cells_neurosymbolic,
        correct_cells_neural,
        avg_time_per_constrained_cell_neurosymbolic,
        avg_time_per_constrained_cell_neural,
        default_to_neural_results,
        total_tables,
        neurosymbolic_tables_correct,
        neural_tables_correct)


def evaluation_with_logging(partition, tables, model, processor, tokenizer, log_filepath, k=30, max_iterations=None, max_time=None, dpi=300, noise_intensity=0.0, noise_seed=42, heuristic="GeometricMean", device="cpu", expand_type="left-to-right"):
    assert partition in ["train", "val", "test"], "Partition must be one of 'train', 'val', or 'test'"

    results = evaluation(tables, model, processor, tokenizer, k, max_iterations, max_time, dpi, noise_intensity, noise_seed, heuristic, device, expand_type)
    (   total_cells,
        correct_cells_neurosymbolic,
        correct_cells_neural,
        avg_time_per_constrained_cell_neurosymbolic,
        avg_time_per_constrained_cell_neural,
        default_to_neural_results,
        total_tables,
        neurosymbolic_tables_correct,
        neural_tables_correct) = results

    # Print evaluation results
    print_evaluation_result(results)

    # Append results to JSON log file
    append_to_json(
        log_filepath,
        {
            "partition": partition,
            "results":{
                    "total_cells": total_cells,
                    "correct_cells_neurosymbolic": correct_cells_neurosymbolic,
                    "correct_cells_neural": correct_cells_neural,
                    "neurosymbolic_cell_accuracy": correct_cells_neurosymbolic / total_cells if total_cells else 0,
                    "neural_cell_accuracy": correct_cells_neural / total_cells if total_cells else 0,
                    "avg_time_per_constrained_cell_neurosymbolic": avg_time_per_constrained_cell_neurosymbolic,
                    "avg_time_per_constrained_cell_neural": avg_time_per_constrained_cell_neural,
                    "default_to_neural_results": default_to_neural_results,
                    "total_tables": total_tables,
                    "neurosymbolic_tables_correct": neurosymbolic_tables_correct,
                    "neural_tables_correct": neural_tables_correct,
                    "neurosymbolic_table_accuracy": neurosymbolic_tables_correct / total_tables if total_tables else 0,
                    "neural_table_accuracy": neural_tables_correct / total_tables if total_tables else 0,
                }
        }
    )
    return results


def load_finetuned_model(model_path, device="cpu"):
    """Load a fine-tuned TrOCR model from a checkpoint such as "trocr-pl/lightning_logs/version_14/checkpoints/epoch=0-step=446.ckpt"""
    model, processor, tokenizer = load_neural_ocr_model(device)
    lit = LitTrOCR.load_from_checkpoint(model_path, model=model, processor=processor)
    return lit.model.to(device)


if __name__ == "__main__":
    # Add example usage where fine-tuned model is loaded and evaluation is run
    pass