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
from experiments.fintabnet.dataset import post_process_string, pdf_to_image, custom_scanned_effect_image, load_constrained_fintabnet_data, get_cropped_cell_image_and_text, get_multiple_cropped_cell_images_and_text, load_cleaned_fintabnet_data_for_inference
from experiments.fintabnet.constraints import is_satisfiable, TabularFormulaConstraint, is_satisfiable_simple
import json
import torch
import time


##### Functions evaluation #####


def evaluation(tables, model, processor, tokenizer, k=30, max_iterations=None, max_time=None, dpi=300, noise_intensity=0.0, noise_seed=42, heuristic="GeometricMean", device="cpu", expand_type="left-to-right", compute_satisfiability=True):
    total_cells = 0
    correct_cells_neurosymbolic = 0
    correct_cells_neural = 0
    total_time_neural = 0
    total_time_neurosymbolic = 0
    default_to_neural_results = []
    total_tables = len(tables)
    neurosymbolic_tables_correct = 0
    neural_tables_correct = 0

    if compute_satisfiability:
        satisfiability_checker = is_satisfiable
    else:
        satisfiability_checker = is_satisfiable_simple

    for i, table in enumerate(tables):
        # Construct constraints, assume all constraints have the same orientation as the first constraint
        constraints = []
        orientation = table["constraints"][0]["orientation"]
        for constraint_dict in table["constraints"]:
            if constraint_dict["orientation"] == orientation:       # Assume that all constraints have identical orientation
                constraints.append(TabularFormulaConstraint(constraint_dict['type'], constraint_dict['orientation'], constraint_dict['arguments'], constraint_dict['result']))
        
        # Create image
        image = custom_scanned_effect_image(pdf_to_image(table['filepath'], dpi=dpi), noise_intensity, noise_seed)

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
            neurosymbolic_result = neurosymbolic_OCR_evaluation(cropped_images, ground_truth_strings, constraints, model, processor, tokenizer, satisfiability_checker, post_process_string, k, max_iterations, max_time, heuristic=heuristic, device=device, expand_type=expand_type)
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

        print(f"Table {i} processed. Defaulted to neural results: {has_defaulted}")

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


def evaluate_different_compression_or_noise_levels(model, processor, tokenizer, annotations, config_dict, device="cpu"):
    if config_dict["dpi_list"] is not None:
        # Make json file name
        json_file_name = config_dict["file_name"]
        append_to_json(json_file_name, config_dict)

        for dpi in config_dict["dpi_list"]:
            print("dpi: ", dpi)
            results = evaluation(annotations, model, processor, tokenizer, config_dict["k"], config_dict["max_iterations"], config_dict["max_time"], dpi=dpi, heuristic=config_dict["heuristic"], device=device, expand_type=config_dict["expand"], compute_satisfiability=config_dict["compute_satisfiability"])
            record = {"dpi": dpi, "results": results}
            append_to_json(json_file_name, record)
            print_evaluation_result(results)

    elif config_dict["noise_intensity_list"] is not None:
        # Make json file name
        json_file_name = config_dict["file_name"]
        append_to_json(json_file_name, config_dict)

        for ni in config_dict["noise_intensity_list"]:
            print("noise intensity: ", ni)
            results = evaluation(annotations, model, processor, tokenizer, config_dict["k"], config_dict["max_iterations"], config_dict["max_time"], config_dict["quality_factor_list"][0], dpi=300, noise_intensity=ni, noise_seed=config_dict["noise_seed"], heuristic=config_dict["heuristic"], device=device, expand_type=config_dict["expand"], compute_satisfiability=config_dict["compute_satisfiability"])
            record = {"noise_intensity": ni, "results": results}
            append_to_json(json_file_name, record)
            print_evaluation_result(results)

    else:
        raise ValueError("You must specify either dpi or noise_intensity in the config_dict.")
       

if __name__ == "__main__":
    # Create settings
    config_dict = {
        "data_partition": (data_partition := "val"),
        "file_name": (results_dir := str(PROJECT_ROOT / "outputs" / "fintabnet" / "inference" / f"{data_partition}_results" / "run13.json")),
        "dpi_list": [300, 200, 100, 90, 80, 70, 65, 60],
        "noise_intensity_list": None,
        "noise_seed": 42,
        "k": 20,
        "max_iterations": None,
        "max_time": 1,
        "heuristic": "CharacterLevelGeometricMean",   # "GeometricMean",
        "expand": "best-child-first",
        "size": 20,
        "compute_satisfiability": True
    }

    # Set device
    device = torch.device("mps" if torch.has_mps else "cpu") # torch.device(f"cuda:{device_number}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model and processor
    model, processor, tokenizer = load_neural_ocr_model(device)

    # Load data
    annotations = load_cleaned_fintabnet_data_for_inference(config_dict["data_partition"])[:config_dict["size"]]
    print("Lenght dataset: ", len(annotations))

    # Evaluate
    evaluate_different_compression_or_noise_levels(model, processor, tokenizer, annotations, config_dict, device=device)
