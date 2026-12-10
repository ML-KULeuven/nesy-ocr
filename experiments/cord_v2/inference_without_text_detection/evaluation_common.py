import json
import re
import sys
from pathlib import Path
from datetime import date
from statistics import mean, stdev
import torch

PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists())
for path in (PROJECT_ROOT / "src", PROJECT_ROOT):
    path = str(path)
    if path not in sys.path:
        sys.path.insert(0, path)

from experiments.cord_v2.dataset import (  # noqa: E402
    extract_relevant_crops,
    load_satisfying_examples_cord_v2,
    return_image,
)


##### Post-processing #####


def post_process_string(string):
    string = "".join(ch for ch in string if not ch.isalpha())
    return (
        string.upper()
        .replace("—", "-")
        .replace(".", ",")
        .replace(" ", "")
    )


def json_string_to_json(vlm_output):
    if not isinstance(vlm_output, str):
        raise TypeError("vlm_output must be a string")

    text = vlm_output.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def post_process_VLM_output(vlm_output):
    output_dict = {}
    keys = ["line_totals", "subtotal"]

    try:
        generated_dict = json_string_to_json(vlm_output)
        for key in keys:
            if key in generated_dict.keys():
                value = generated_dict[key]
                if isinstance(value, list):
                    value = [post_process_string(s) for s in value]
                else:
                    value = post_process_string(value)
                output_dict[key] = value
    except Exception:
        pass

    return output_dict


def post_process_VLM_output_neurosymbolic(neurosymbolic_vlm_output):
    output_dict = {}
    keys = ["line_totals", "subtotal"]

    for generated_dict_string in neurosymbolic_vlm_output:
        try:
            generated_dict = json_string_to_json(generated_dict_string)
            for key in keys:
                if key in generated_dict.keys():
                    value = generated_dict[key]
                    if isinstance(value, list):
                        value = [post_process_string(s) for s in value]
                    else:
                        value = post_process_string(value)
                    output_dict[key] = value
        except Exception:
            continue

    return output_dict


##### Data loading and writing #####


def ground_truth_from_receipt(example, quality):
    _, _, menu_price_strings, subtotal_string = extract_relevant_crops(example, quality)
    return {
        "line_totals": [post_process_string(s) for s in menu_price_strings],
        "subtotal": post_process_string(subtotal_string),
    }


def load_receipt_image(example, quality):
    return return_image(example, quality)


def default_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_neural_vlm(config):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    device = torch.device(config.get("device")) if config.get("device") else default_device()
    processor = AutoProcessor.from_pretrained(config["model_id"])
    tokenizer = processor.tokenizer
    torch_dtype = torch.float16 if device.type in {"cuda", "mps"} else torch.float32
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        config["model_id"],
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    return model, processor, tokenizer, device


def load_receipts(config):
    receipts = load_satisfying_examples_cord_v2(config["data_partition"])
    nr_tables = config.get("nr_tables")
    if nr_tables is None:
        return receipts
    return receipts[:nr_tables]


def make_run_dir(config):
    output_root = Path(config["output_root"])
    base_name = date.today().isoformat()
    for suffix in [""] + [f"_{i:03d}" for i in range(1, 1000)]:
        run_dir = output_root / f"{base_name}{suffix}"
        if not run_dir.exists():
            run_dir.mkdir(parents=True)
            return run_dir
    raise RuntimeError(f"Could not create a unique run directory under {output_root}")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


##### Evaluation utilities #####


def metric(runtime, total_cells, correct_cells, receipt_correct, timeout=False):
    return {
        "runtime": runtime,
        "total_cells": total_cells,
        "correct_cells": correct_cells,
        "cell_recall": correct_cells / total_cells if total_cells else 0,
        "receipt_accuracy": int(receipt_correct),
        "timeout": bool(timeout),
    }


def summarize_method(per_receipt_results, method_name):
    method_results = [result[method_name] for result in per_receipt_results if result[method_name] is not None]
    if not method_results:
        return None
    n = len(method_results)
    total_cells = sum(result["total_cells"] for result in method_results)
    correct_cells = sum(result["correct_cells"] for result in method_results)
    total_runtime = sum(result["runtime"] for result in method_results)
    avg_inference_time_per_receipt = total_runtime / n
    return {
        "total_cells": total_cells,
        "correct_cells": correct_cells,
        "total_runtime": total_runtime,
        "cell_recall": correct_cells / total_cells if total_cells else 0,
        "avg_inference_time_per_cell": total_runtime / total_cells if total_cells else 0,
        "avg_inference_time_per_receipt": avg_inference_time_per_receipt,
        "mean_runtime": avg_inference_time_per_receipt,
        "mean_receipt_cell_recall": sum(result["cell_recall"] for result in method_results) / n,
        "receipt_accuracy": sum(result["receipt_accuracy"] for result in method_results) / n,
        "timeout_rate": sum(result["timeout"] for result in method_results) / n,
    }


def summarize_results(per_receipt_results):
    return {
        "n_receipts": len(per_receipt_results),
        "neural": summarize_method(per_receipt_results, "neural"),
        "neurosymbolic": summarize_method(per_receipt_results, "neurosymbolic"),
    }


def numeric_mean_std(values):
    return {
        "mean": mean(values),
        "std": stdev(values) if len(values) > 1 else 0.0,
    }


def aggregate_metric(seed_summaries, method_name, metric_name):
    values = [
        summary[method_name][metric_name]
        for summary in seed_summaries
        if summary.get(method_name) is not None and summary[method_name].get(metric_name) is not None
    ]
    return numeric_mean_std(values) if values else None


def aggregate_summaries(run_summaries, image_qualities):
    aggregate = {"image_qualities": {}}
    metric_names = [
        "cell_recall",
        "mean_receipt_cell_recall",
        "receipt_accuracy",
        "timeout_rate",
        "avg_inference_time_per_cell",
        "avg_inference_time_per_receipt",
        "mean_runtime",
    ]

    for quality in image_qualities:
        quality_summaries = [summary for summary in run_summaries if summary["image_quality"] == quality]
        aggregate["image_qualities"][str(quality)] = {
            "seeds": [summary["seed"] for summary in quality_summaries],
            "n_runs": len(quality_summaries),
            "neural": {
                metric_name: aggregate_metric(quality_summaries, "neural", metric_name)
                for metric_name in metric_names
            },
            "neurosymbolic": {
                metric_name: aggregate_metric(quality_summaries, "neurosymbolic", metric_name)
                for metric_name in metric_names
            },
        }

    return aggregate
