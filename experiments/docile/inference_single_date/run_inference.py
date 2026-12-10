import json
import sys
import time
from datetime import date
from pathlib import Path
from statistics import mean, stdev

import torch
from transformers import set_seed


PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists())
for path in (PROJECT_ROOT / "src", PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.docile.dataset import (  # noqa: E402
    DATA_DIR,
    DATE_ISSUE_FIELD,
    extract_field_crops,
    load_docile_dataset,
)
from experiments.docile.inference_single_date.constraints import (  # noqa: E402
    is_consistent,
    is_consistent_formatting_only,
    parse_date_text,
)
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
    return PROJECT_ROOT / "outputs" / "docile" / "inference_single_date" / f"{data_partition}_results"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def generated_date_matches_ground_truth(generated_date, ground_truth_date):
    generated_date = parse_date_text(generated_date)
    ground_truth_date = parse_date_text(ground_truth_date)
    return generated_date is not None and generated_date == ground_truth_date


def extract_date_crop_and_ground_truth(document, dpi, padding=2):
    with document:
        issue_crops = extract_field_crops(document, DATE_ISSUE_FIELD, dpi=dpi, padding=padding)
    if not issue_crops:
        return None

    issue_crop, issue_text = issue_crops[0]
    return issue_crop, issue_text


def score_output(output, ground_truth_string, runtime, defaulted_to_neural=False):
    correct = generated_date_matches_ground_truth(output, ground_truth_string)
    return {
        "output": output,
        "runtime": runtime,
        "correct": correct,
        "defaulted_to_neural": bool(defaulted_to_neural),
    }


def evaluate_methods(crop, ground_truth_string, model, processor, tokenizer, config, device):
    result = {"neural": None, "neurosymbolic": None}

    if config["run_neural"]:
        start = time.perf_counter()
        output = neural_OCR_multiple_images(model, processor, [crop], device)[0]
        result["neural"] = score_output(output, ground_truth_string, time.perf_counter() - start)

    if config["run_neurosymbolic"]:
        start = time.perf_counter()
        outputs, defaulted = neurosymbolic_OCR_inference(
            [crop],
            [],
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
        result["neurosymbolic"] = score_output(
            outputs[0],
            ground_truth_string,
            time.perf_counter() - start,
            defaulted_to_neural=defaulted,
        )

    return result


def summarize_method(rows, method_name):
    rows = [row[method_name] for row in rows if row[method_name] is not None]
    if not rows:
        return None

    total_time = sum(row["runtime"] for row in rows)
    correct = sum(row["correct"] for row in rows)
    return {
        "n_documents": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows),
        "avg_time_per_document_seconds": total_time / len(rows),
        "default_rate": mean(row["defaulted_to_neural"] for row in rows),
    }


def summarize_run(rows, skipped_documents, dpi, seed):
    return {
        "dpi": dpi,
        "seed": seed,
        "n_documents": len(rows),
        "n_skipped_documents": len(skipped_documents),
        "skipped_documents": skipped_documents,
        "neural": summarize_method(rows, "neural"),
        "neurosymbolic": summarize_method(rows, "neurosymbolic"),
    }


def mean_std(values):
    return {"mean": mean(values), "std": stdev(values) if len(values) > 1 else 0.0}


def aggregate_method(summaries, method_name):
    metric_names = [
        "accuracy",
        "avg_time_per_document_seconds",
        "default_rate",
    ]
    return {
        name: mean_std([summary[method_name][name] for summary in summaries if summary[method_name] is not None])
        for name in metric_names
        if any(summary[method_name] is not None for summary in summaries)
    }


def aggregate_summaries(summaries, dpis):
    return {
        "dpis": {
            str(dpi): {
                "seeds": [summary["seed"] for summary in summaries if summary["dpi"] == dpi],
                "n_runs": sum(summary["dpi"] == dpi for summary in summaries),
                "neural": aggregate_method([summary for summary in summaries if summary["dpi"] == dpi], "neural"),
                "neurosymbolic": aggregate_method(
                    [summary for summary in summaries if summary["dpi"] == dpi],
                    "neurosymbolic",
                ),
            }
            for dpi in dpis
        }
    }


def load_documents(config):
    dataset = load_docile_dataset(
        split=config["data_partition"],
        dataset_path=config["dataset_path"],
        load_annotations=True,
        load_ocr=False,
    )
    documents = []
    for document in dataset:
        if config["nr_documents"] is not None and len(documents) >= config["nr_documents"]:
            break
        documents.append(document)
    return documents


def evaluate_run(documents, model, processor, tokenizer, config, run_dir, dpi, seed, device):
    set_all_seeds(seed)
    rows = []
    skipped = []
    per_document_path = run_dir / f"per_document_dpi_{dpi}_seed_{seed}.json"

    for document_idx, document in enumerate(documents):
        extracted = extract_date_crop_and_ground_truth(document, dpi=dpi, padding=config["padding"])
        if extracted is None:
            skipped.append({"document_idx": document_idx, "docid": document.docid})
            continue

        crop, ground_truth = extracted
        row = {
            "document_idx": document_idx,
            "docid": document.docid,
            "dpi": dpi,
            "seed": seed,
            "ground_truth_string": ground_truth,
            **evaluate_methods(crop, ground_truth, model, processor, tokenizer, config, device),
        }
        rows.append(row)
        write_json(per_document_path, rows)
        print(f"DPI {dpi}, seed {seed}, document {document_idx} ({document.docid}) processed.")

    write_json(per_document_path, rows)
    summary = summarize_run(rows, skipped, dpi, seed)
    write_json(run_dir / f"summary_dpi_{dpi}_seed_{seed}.json", summary)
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

    documents = load_documents(config)
    print(f"Writing DocILE single-date inference outputs to {run_dir}")
    print(f"Loaded {len(documents)} documents from DocILE split '{config['data_partition']}'.")

    model, processor, tokenizer = load_neural_ocr_model(device, model_name=config["model_name"])
    model.eval()

    summaries = [
        evaluate_run(documents, model, processor, tokenizer, config, run_dir, dpi, seed, device)
        for dpi in config["dpis"]
        for seed in config["seeds"]
    ]
    aggregate = aggregate_summaries(summaries, config["dpis"])
    write_json(run_dir / "aggregate_summary.json", aggregate)
    print(f"Wrote aggregate summary to {run_dir / 'aggregate_summary.json'}")
    return aggregate


if __name__ == "__main__":
    config = {
        "data_partition": "single_date_val",
        "dataset_path": str(DATA_DIR),
        "model_name": "microsoft/trocr-base-printed",
        "nr_documents": 100,
        "dpis": [300, 80, 60],
        "seeds": [0],
        "run_neural": True,
        "run_neurosymbolic": True,
        "k": 20,
        "max_iterations": None,
        "max_time": 1.0,
        "heuristic": "GeometricMean",
        "expand_type": "left-to-right",
        "consistency_checker": is_consistent,
        "padding": 2,
        "device": None,  # Set manually, e.g. "cuda:3"; use None for auto-select.
    }
    main(config)
