import json
import sys
import time
from datetime import date
from pathlib import Path
from statistics import mean, stdev
from typing import Sequence

import torch
from transformers import set_seed


PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists())
for path in (PROJECT_ROOT / "src", PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.cord_v2.dataset import (  # noqa: E402
    extract_relevant_crops,
    load_satisfying_examples_cord_v2,
)
from experiments.cord_v2.inference.constraints import is_satisfiable, is_satisfiable_simple, is_consistent_constraint_propagation  # noqa: E402
from neurosymbolic_ocr.constraints import FormulaConstraint  # noqa: E402
from neurosymbolic_ocr.evaluation.runners import neurosymbolic_OCR_inference  # noqa: E402
from neurosymbolic_ocr.models.trocr import load_neural_ocr_model, neural_OCR_multiple_images  # noqa: E402


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_all_seeds(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def make_run_dir(output_root):
    output_root = Path(output_root)
    for suffix in [""] + [f"_{i:03d}" for i in range(1, 1000)]:
        run_dir = output_root / f"{date.today().isoformat()}{suffix}"
        if not run_dir.exists():
            run_dir.mkdir(parents=True)
            return run_dir
    raise RuntimeError(f"Could not create a unique run directory under {output_root}")


def output_root_for(data_partition):
    return PROJECT_ROOT / "outputs" / "cord_v2" / "inference" / f"{data_partition}_results"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def post_process_string(string):
    return string.upper().replace("—", "-").replace(".", ",").replace(" ", "")


def compute_accuracy_generated_amounts(
    generated_strings: Sequence[str],
    ground_truth_strings: Sequence[str],
) -> tuple[int, bool]:
    all_correct = True
    correct = 0

    for generated, ground_truth in zip(generated_strings, ground_truth_strings):
        generated_amount = post_process_string(generated)
        ground_truth_amount = post_process_string(ground_truth)
        if generated_amount == ground_truth_amount:
            correct += 1
        else:
            all_correct = False

    return correct, all_correct


def extract_number_crops_and_ground_truth(receipt, quality):
    menu_price_crops, subtotal_crop, menu_price_strings, subtotal_string = extract_relevant_crops(receipt, quality)
    if not menu_price_crops or subtotal_crop is None or subtotal_string is None:
        return None

    crops = menu_price_crops + [subtotal_crop]
    ground_truth = [post_process_string(text) for text in menu_price_strings + [subtotal_string]]
    constraint = FormulaConstraint("SUM", list(range(len(menu_price_crops))), len(menu_price_crops))
    return crops, ground_truth, [constraint]


def score_outputs(outputs, ground_truth_strings, runtime, defaulted_to_neural=False):
    correct, receipt_correct = compute_accuracy_generated_amounts(outputs, ground_truth_strings)
    return {
        "outputs": outputs,
        "runtime": runtime,
        "total_numbers": len(ground_truth_strings),
        "correct_numbers": correct,
        "number_accuracy": correct / len(ground_truth_strings) if ground_truth_strings else 0,
        "receipt_correct": receipt_correct,
        "defaulted_to_neural": bool(defaulted_to_neural),
    }


def evaluate_methods(crops, ground_truth_strings, constraints, model, processor, tokenizer, config, device):
    result = {"neural": None, "neurosymbolic": None}

    if config["run_neural"]:
        start = time.perf_counter()
        outputs = neural_OCR_multiple_images(model, processor, crops, device)
        result["neural"] = score_outputs(outputs, ground_truth_strings, time.perf_counter() - start)

    if config["run_neurosymbolic"]:
        start = time.perf_counter()
        outputs, defaulted = neurosymbolic_OCR_inference(
            crops,
            constraints,
            model,
            processor,
            tokenizer,
            config["consistency_checker"],
            lambda x: x,
            config["k"],
            max_iterations=config["max_iterations"],
            max_time=config["max_time"],
            heuristic=config["heuristic"],
            device=device,
            expand_type=config["expand_type"],
        )
        result["neurosymbolic"] = score_outputs(
            outputs,
            ground_truth_strings,
            time.perf_counter() - start,
            defaulted_to_neural=defaulted,
        )

    return result


def summarize_method(rows, method_name):
    rows = [row[method_name] for row in rows if row[method_name] is not None]
    if not rows:
        return None

    total_numbers = sum(row["total_numbers"] for row in rows)
    total_time = sum(row["runtime"] for row in rows)
    correct_numbers = sum(row["correct_numbers"] for row in rows)
    return {
        "n_receipts": len(rows),
        "total_numbers": total_numbers,
        "correct_numbers": correct_numbers,
        "number_accuracy": correct_numbers / total_numbers if total_numbers else 0,
        "receipt_accuracy": mean(row["receipt_correct"] for row in rows),
        "avg_time_per_receipt_seconds": total_time / len(rows),
        "avg_time_per_number_seconds": total_time / total_numbers if total_numbers else 0,
        "default_rate": mean(row["defaulted_to_neural"] for row in rows),
    }


def summarize_run(rows, skipped_receipts, quality, seed):
    return {
        "quality": quality,
        "seed": seed,
        "n_receipts": len(rows),
        "n_skipped_receipts": len(skipped_receipts),
        "skipped_receipts": skipped_receipts,
        "neural": summarize_method(rows, "neural"),
        "neurosymbolic": summarize_method(rows, "neurosymbolic"),
    }


def mean_std(values):
    return {"mean": mean(values), "std": stdev(values) if len(values) > 1 else 0.0}


def aggregate_method(summaries, method_name):
    present = [summary[method_name] for summary in summaries if summary[method_name] is not None]
    if not present:
        return None

    metric_names = [
        "number_accuracy",
        "receipt_accuracy",
        "avg_time_per_receipt_seconds",
        "avg_time_per_number_seconds",
        "default_rate",
    ]
    return {name: mean_std([summary[name] for summary in present]) for name in metric_names}


def aggregate_summaries(summaries, qualities):
    return {
        "qualities": {
            str(quality): {
                "seeds": [summary["seed"] for summary in summaries if summary["quality"] == quality],
                "n_runs": sum(summary["quality"] == quality for summary in summaries),
                "neural": aggregate_method(
                    [summary for summary in summaries if summary["quality"] == quality],
                    "neural",
                ),
                "neurosymbolic": aggregate_method(
                    [summary for summary in summaries if summary["quality"] == quality],
                    "neurosymbolic",
                ),
            }
            for quality in qualities
        }
    }


def load_receipts(config):
    receipts = load_satisfying_examples_cord_v2(config["data_partition"])
    if config["nr_receipts"] is not None:
        receipts = receipts[: config["nr_receipts"]]
    return receipts


def evaluate_run(receipts, model, processor, tokenizer, config, run_dir, quality, seed, device):
    set_all_seeds(seed)
    rows = []
    skipped = []
    per_receipt_path = run_dir / f"per_receipt_quality_{quality}_seed_{seed}.json"

    for receipt_idx, receipt in enumerate(receipts):
        extracted = extract_number_crops_and_ground_truth(receipt, quality=quality)
        if extracted is None:
            skipped.append({"receipt_idx": receipt_idx})
            continue

        crops, ground_truth, constraints = extracted
        row = {
            "receipt_idx": receipt_idx,
            "quality": quality,
            "seed": seed,
            "ground_truth_strings": ground_truth,
            **evaluate_methods(crops, ground_truth, constraints, model, processor, tokenizer, config, device),
        }
        rows.append(row)
        write_json(per_receipt_path, rows)
        print(f"Quality {quality}, seed {seed}, receipt {receipt_idx} processed.")

    write_json(per_receipt_path, rows)
    summary = summarize_run(rows, skipped, quality, seed)
    write_json(run_dir / f"summary_quality_{quality}_seed_{seed}.json", summary)
    return summary


def main(config):
    output_root = config.get("output_root") or output_root_for(config["data_partition"])
    run_dir = make_run_dir(output_root)
    device = torch.device(config["device"]) if config["device"] else select_device()
    config = {**config, "output_root": str(output_root), "run_dir": str(run_dir), "resolved_device": str(device)}
    config_for_json = {
        **config,
        "consistency_checker": config["consistency_checker"].__name__,
    }
    write_json(run_dir / "config.json", config_for_json)

    receipts = load_receipts(config)
    print(f"Writing CORD-v2 inference outputs to {run_dir}")
    print(f"Loaded {len(receipts)} receipts from CORD-v2 split '{config['data_partition']}'.")

    model, processor, tokenizer = load_neural_ocr_model(device, model_name=config["model_name"])
    model.eval()

    summaries = [
        evaluate_run(receipts, model, processor, tokenizer, config, run_dir, quality, seed, device)
        for quality in config["qualities"]
        for seed in config["seeds"]
    ]
    aggregate = aggregate_summaries(summaries, config["qualities"])
    write_json(run_dir / "aggregate_summary.json", aggregate)
    print(f"Wrote aggregate summary to {run_dir / 'aggregate_summary.json'}")
    return aggregate


def evaluation(
    receipts,
    model,
    processor,
    tokenizer,
    k=30,
    max_iterations=None,
    max_time=None,
    quality=95,
    heuristic="GeometricMean",
    device="cpu",
    expand_type="left-to-right",
):
    config = {
        "run_neural": True,
        "run_neurosymbolic": True,
        "k": k,
        "max_iterations": max_iterations,
        "max_time": max_time,
        "heuristic": heuristic,
        "expand_type": expand_type,
        "consistency_checker": is_satisfiable,
    }
    rows = []
    skipped = []
    for receipt_idx, receipt in enumerate(receipts):
        extracted = extract_number_crops_and_ground_truth(receipt, quality=quality)
        if extracted is None:
            skipped.append({"receipt_idx": receipt_idx})
            continue
        crops, ground_truth, constraints = extracted
        rows.append(evaluate_methods(crops, ground_truth, constraints, model, processor, tokenizer, config, device))

    neural = summarize_method(rows, "neural")
    neurosymbolic = summarize_method(rows, "neurosymbolic")
    return {
        "quality": quality,
        "n_receipts": len(rows),
        "n_skipped_receipts": len(skipped),
        "skipped_receipts": skipped,
        "neural": neural,
        "neurosymbolic": neurosymbolic,
    }


if __name__ == "__main__":
    config = {
        "data_partition": "val",
        "model_name": "microsoft/trocr-base-printed",
        "nr_receipts": 50,
        "qualities": [95, 20, 10],
        "seeds": [0],
        "run_neural": True,
        "run_neurosymbolic": True,
        "k": 20,
        "max_iterations": None,
        "max_time": 1.0,
        "heuristic": "GeometricMean",
        "expand_type": "best-child-first",
        "consistency_checker": is_consistent_constraint_propagation,
        "device": None,  # Set manually, e.g. "cuda:3"; use None for auto-select.
    }
    main(config)
