"""Evaluate saved TrOCR models on cropped RMCA taxon names."""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import torch


PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists())
for path in (PROJECT_ROOT / "src", PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.rmca_taxon_names.dataset import DATA_DIR  # noqa: E402
from experiments.rmca_taxon_names.finetuning.dataset import (  # noqa: E402
    TaxonNameDataset, load_taxon_records, select_manifest_records, split_records,
)
from experiments.rmca_taxon_names.finetuning.decoding import predict_taxon_name  # noqa: E402
from experiments.rmca_taxon_names.finetuning.utils import make_run_dir, select_device, taxon_metrics, write_json  # noqa: E402
from neurosymbolic_ocr.models.trocr import load_neural_ocr_model  # noqa: E402


def main(config):
    if config.get("limit") is not None and config["limit"] < 1:
        raise ValueError("limit must be positive")
    records = load_taxon_records(config["partition"], config["dataset_path"])
    if config.get("split_manifest"):
        manifest = json.loads(Path(config["split_manifest"]).read_text(encoding="utf-8"))
        records = select_manifest_records(records, manifest, "val")
    elif config["partition"] == "val":
        # Match the fixed training protocol when no run-specific manifest is supplied.
        _, records = split_records(records, config.get("train_size", 100))
    records = records[:config.get("limit")]
    dataset = TaxonNameDataset(records, padding=config["padding"])
    device = torch.device(config["device"]) if config["device"] else select_device()
    checker = None
    if config["neurosymbolic"]:
        from experiments.rmca_taxon_names.constraints import is_consistent
        checker = is_consistent
    run_dir = make_run_dir(config["output_root"], datetime.now().strftime("%Y-%m-%d_%H%M%S"))
    write_json(run_dir / "config.json", {**config, "resolved_device": str(device)})
    summaries = []
    for model_index, model_path in enumerate(config["model_paths"]):
        print(f"Loading {model_path}")
        model, processor, _ = load_neural_ocr_model(device, model_name=str(model_path))
        model.eval()
        rows = []
        for index in range(len(dataset)):
            item = dataset[index]
            row = {
                "specimen_id": item["specimen_id"], "image_path": str(item["image_path"]),
                "ground_truth": item["ground_truth"],
            }
            for method in (["neural", "neurosymbolic"] if config["neurosymbolic"] else ["neural"]):
                start = time.perf_counter()
                prediction, defaulted = predict_taxon_name(
                    item["crop"], model, processor, device, max_length=config["max_length"],
                    neurosymbolic=method == "neurosymbolic", consistency_checker=checker,
                    k=config["k"], max_time=config["max_time"], max_iterations=config["max_iterations"],
                    heuristic=config["heuristic"], expand_type=config["expand_type"],
                )
                row[method] = {
                    "output": prediction, "runtime_seconds": time.perf_counter() - start,
                    "defaulted_to_neural": defaulted,
                }
            rows.append(row)
            print(f"Model {model_index + 1}, crop {index + 1}/{len(dataset)}: {item['specimen_id']}")
        summary = {"model_path": str(model_path), "partition": config["partition"], "n_examples": len(rows)}
        for method in ("neural", "neurosymbolic"):
            if method not in rows[0]:
                continue
            scores = [row[method] for row in rows]
            summary[method] = {
                **taxon_metrics([score["output"] for score in scores], [row["ground_truth"] for row in rows]),
                "avg_runtime_seconds": sum(score["runtime_seconds"] for score in scores) / len(scores),
                "default_rate": sum(score["defaulted_to_neural"] for score in scores) / len(scores),
            }
        model_dir = run_dir / f"model_{model_index:03d}"
        write_json(model_dir / "evaluation.json", summary)
        write_json(model_dir / "per_example.json", rows)
        summaries.append(summary)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()
    write_json(run_dir / "summary.json", summaries)
    print(f"Evaluation outputs: {run_dir}")
    return summaries


if __name__ == "__main__":
    config = {
        # Hugging Face IDs or exported best_model/final_model directories.
        "model_paths": [
            "microsoft/trocr-base-handwritten",
        ],
        "dataset_path": str(DATA_DIR),
        "partition": "val",  # "val" uses the held-out labels; "test" uses all test labels.
        "train_size": 100,  # Exclude the first 100 val labels when split_manifest is None.
        "split_manifest": None,  # Optional path to a training run's split.json.
        "limit": None,
        "padding": 0,
        "max_length": 64,
        "neurosymbolic": False,  # Also evaluate constrained decoding when True.

        # Constrained decoding settings.
        "k": 20,
        "max_time": 1.0,
        "max_iterations": None,
        "heuristic": "GeometricMean",
        "expand_type": "left-to-right",

        "device": None,  # Auto-select; or specify "cpu", "mps", "cuda", "cuda:3", etc.
        "output_root": str(PROJECT_ROOT / "outputs" / "rmca_taxon_names" / "finetuning_evaluation"),
    }
    main(config)
