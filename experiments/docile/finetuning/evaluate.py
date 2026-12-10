import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path
from statistics import mean, stdev

import torch
from torchmetrics.text import CharErrorRate
from transformers import set_seed


PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists())
for path in (PROJECT_ROOT / "src", PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.docile.dataset import DATA_DIR  # noqa: E402
from experiments.docile.finetuning.dataset import (  # noqa: E402
    DEFAULT_CROP_CACHE_ROOT,
    SingleDateDocumentDataset,
    load_single_date_documents,
)
from experiments.docile.inference_single_date.constraints import is_consistent, parse_date_text  # noqa: E402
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


def output_root_for(eval_partition):
    return PROJECT_ROOT / "outputs" / "docile" / "finetuning_evaluation" / f"{eval_partition}_results"


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def json_ready(value):
    if callable(value):
        return value.__name__
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: json_ready(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(val) for val in value]
    return value


def noise_label(noise_intensity):
    return str(noise_intensity).replace("-", "m").replace(".", "p")


def parse_noise_label(label):
    if label is None or not label.startswith("noise_"):
        return None
    value = label.removeprefix("noise_").replace("m", "-").replace("p", ".")
    try:
        return float(value)
    except ValueError:
        return None


def parse_seed_label(label):
    if label is None or not label.startswith("seed_"):
        return None
    try:
        return int(label.removeprefix("seed_"))
    except ValueError:
        return None


def safe_label(text):
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(text))[:120]


def normalize_for_cer(text):
    return str(text).lower()


def parsed_date(text):
    value = parse_date_text(text)
    return str(value) if value is not None else None


def generated_date_matches_ground_truth(generated_date, ground_truth_date):
    generated_date = parse_date_text(generated_date)
    ground_truth_date = parse_date_text(ground_truth_date)
    return generated_date is not None and generated_date == ground_truth_date


def discover_model_runs(runs_root):
    runs_root = Path(runs_root)
    if runs_root.name in {"final_model", "best_model"}:
        return [str(runs_root)]
    return [
        str(path)
        for path in sorted(runs_root.rglob("*_model"))
        if path.is_dir() and path.name in {"final_model", "best_model"}
    ]


def resolve_model_paths(config):
    if config.get("model_paths"):
        return [str(path) for path in config["model_paths"]]
    if not config.get("runs_root"):
        raise ValueError("Set either config['model_paths'] or config['runs_root'].")
    model_paths = discover_model_runs(config["runs_root"])
    if not model_paths:
        raise ValueError(f"No final_model or best_model directories found under {config['runs_root']}")
    return model_paths


def read_json_if_exists(path):
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def model_metadata(model_path):
    path = Path(model_path)
    if not path.exists():
        return {
            "model_path": str(model_path),
            "training_noise_intensity": None,
            "training_seed": None,
            "training_run_dir": None,
        }

    model_dir = path
    run_dir = path.parent if path.name in {"final_model", "best_model"} else path
    checkpoint_config = read_json_if_exists(model_dir / "config.json")
    config_dir = model_dir
    if not checkpoint_config and run_dir.exists():
        checkpoint_config = read_json_if_exists(run_dir / "config.json")
        config_dir = run_dir

    if checkpoint_config:
        return {
            "model_path": str(path),
            "training_noise_intensity": checkpoint_config.get("noise_intensity"),
            "training_seed": checkpoint_config.get("seed"),
            "training_run_dir": str(config_dir),
        }

    seed_dir = path.parent
    noise_dir = seed_dir.parent
    run_dir = noise_dir.parent
    return {
        "model_path": str(path),
        "training_noise_intensity": parse_noise_label(noise_dir.name),
        "training_seed": parse_seed_label(seed_dir.name),
        "training_run_dir": str(run_dir),
    }


def score_output(output, ground_truth, runtime_seconds, defaulted_to_neural=False):
    return {
        "output": output,
        "parsed_output": parsed_date(output),
        "exact_match": output == ground_truth,
        "date_match": generated_date_matches_ground_truth(output, ground_truth),
        "runtime_seconds": runtime_seconds,
        "defaulted_to_neural": bool(defaulted_to_neural),
    }


def evaluate_methods(crop, ground_truth, model, processor, tokenizer, config, device):
    result = {"neural": None, "neurosymbolic": None}

    if config["run_neural"]:
        model.eval()
        start = time.perf_counter()
        output = neural_OCR_multiple_images(model, processor, [crop], device)[0]
        result["neural"] = score_output(output, ground_truth, time.perf_counter() - start)

    if config["run_neurosymbolic"]:
        model.eval()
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
        output = outputs[0] if outputs else "empty"
        result["neurosymbolic"] = score_output(output, ground_truth, time.perf_counter() - start, defaulted)

    return result


def summarize_method(rows, method_name):
    pairs = [(row[method_name], row["ground_truth"]) for row in rows if row.get(method_name) is not None]
    if not pairs:
        return None

    outputs = [score["output"] for score, _ in pairs]
    ground_truths = [ground_truth for _, ground_truth in pairs]
    cer = CharErrorRate()(
        [normalize_for_cer(output) for output in outputs],
        [normalize_for_cer(ground_truth) for ground_truth in ground_truths],
    )

    return {
        "n_documents": len(pairs),
        "exact_accuracy": mean(score["exact_match"] for score, _ in pairs),
        "date_accuracy": mean(score["date_match"] for score, _ in pairs),
        "cer": float(cer.detach().cpu().item()),
        "avg_time_per_document_seconds": mean(score["runtime_seconds"] for score, _ in pairs),
        "default_rate": mean(score["defaulted_to_neural"] for score, _ in pairs),
    }


def evaluate_model(model_path, model, processor, tokenizer, documents, config, device):
    set_all_seeds(config["eval_seed"])
    dataset = SingleDateDocumentDataset(
        documents,
        partition=config["eval_partition"],
        dpi=config["dpi"],
        padding=config["padding"],
        noise_intensity=config["eval_noise_intensity"],
        noise_seed=config["noise_seed"],
        cache_root=config["crop_cache_root"],
        use_cached_crops=config["use_cached_crops"],
        require_cached_crops=config["require_cached_crops"],
    )

    rows = []
    skipped_documents = []
    total_documents = len(dataset)
    for idx in range(len(dataset)):
        try:
            item = dataset[idx]
        except ValueError as exc:
            skipped_documents.append({"document_idx": idx, "error": str(exc)})
            continue

        print(f"Processing document {idx + 1}/{total_documents}: {item['docid']}")
        method_results = evaluate_methods(
            item["crop"],
            item["ground_truth"],
            model,
            processor,
            tokenizer,
            config,
            device,
        )
        rows.append(
            {
                "document_idx": item["document_idx"],
                "docid": item["docid"],
                "ground_truth": item["ground_truth"],
                "parsed_ground_truth": parsed_date(item["ground_truth"]),
                **method_results,
            }
        )

    metadata = model_metadata(model_path)
    summary = {
        **metadata,
        "partition": config["eval_partition"],
        "n_documents": len(rows),
        "n_skipped_documents": len(skipped_documents),
        "eval_noise_intensity": config["eval_noise_intensity"],
        "noise_seed": config["noise_seed"],
        "neural": summarize_method(rows, "neural"),
        "neurosymbolic": summarize_method(rows, "neurosymbolic"),
    }
    if skipped_documents:
        summary["skipped_documents"] = skipped_documents
    if config.get("save_rows", False):
        summary["rows"] = rows
    return summary


def numeric_mean_std(values):
    return {"mean": mean(values), "std": stdev(values) if len(values) > 1 else 0.0}


def aggregate_method(summaries, method_name):
    metric_names = [
        "exact_accuracy",
        "date_accuracy",
        "cer",
        "avg_time_per_document_seconds",
        "default_rate",
    ]
    result = {}
    for metric_name in metric_names:
        values = [
            summary[method_name][metric_name]
            for summary in summaries
            if summary.get(method_name) is not None and summary[method_name].get(metric_name) is not None
        ]
        if values:
            result[metric_name] = numeric_mean_std(values)
    return result or None


def aggregate_group(summaries):
    return {
        "n_models": len(summaries),
        "neural": aggregate_method(summaries, "neural"),
        "neurosymbolic": aggregate_method(summaries, "neurosymbolic"),
    }


def aggregate_summaries(summaries):
    by_noise = {}
    for summary in summaries:
        key = str(summary["training_noise_intensity"])
        by_noise.setdefault(key, []).append(summary)

    return {
        "models": [
            {
                "model_path": summary["model_path"],
                "training_noise_intensity": summary["training_noise_intensity"],
                "training_seed": summary["training_seed"],
                "partition": summary["partition"],
                "n_documents": summary["n_documents"],
                "n_skipped_documents": summary["n_skipped_documents"],
                "eval_noise_intensity": summary["eval_noise_intensity"],
                "noise_seed": summary["noise_seed"],
                "neural": summary["neural"],
                "neurosymbolic": summary["neurosymbolic"],
            }
            for summary in sorted(summaries, key=lambda item: item["model_path"])
        ],
        "training_noise_intensities": {
            noise: aggregate_group(noise_summaries) for noise, noise_summaries in sorted(by_noise.items())
        },
    }


def model_output_dir(run_dir, model_index, model_path):
    metadata = model_metadata(model_path)
    if metadata["training_noise_intensity"] is not None and metadata["training_seed"] is not None:
        label = f"noise_{noise_label(metadata['training_noise_intensity'])}_seed_{metadata['training_seed']}"
    else:
        label = safe_label(model_path)
    return run_dir / f"model_{model_index:03d}_{label}"


def main(config):
    device = torch.device(config["device"]) if config["device"] else select_device()
    model_paths = resolve_model_paths(config)
    output_root = config.get("output_root") or output_root_for(config["eval_partition"])
    run_dir = make_run_dir(output_root)
    config = {
        **config,
        "resolved_device": str(device),
        "model_paths": model_paths,
        "output_root": str(output_root),
        "run_dir": str(run_dir),
    }
    write_json(run_dir / "config.json", json_ready(config))

    documents = load_single_date_documents(
        config["eval_partition"],
        config["dataset_path"],
        limit=config["nr_documents"],
    )

    summaries = []
    for model_index, model_path in enumerate(model_paths):
        print(f"Loading model {model_path}")
        model, processor, tokenizer = load_neural_ocr_model(device, model_name=model_path)
        model.eval()

        per_model_dir = model_output_dir(run_dir, model_index, model_path)
        print(f"Evaluating model={model_path}")
        summary = evaluate_model(model_path, model, processor, tokenizer, documents, config, device)
        summaries.append(summary)
        write_json(per_model_dir / "evaluation.json", summary)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    aggregate = aggregate_summaries(summaries)
    write_json(run_dir / "aggregate_summary.json", aggregate)
    print(f"Wrote DocILE finetuning evaluation outputs to {run_dir}")
    return aggregate


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate DocILE single-date finetuning checkpoints.")
    parser.add_argument(
        "--noise-intensity",
        type=float,
        default=None,
        help="Evaluation scan-noise intensity. Overrides config['eval_noise_intensity'].",
    )
    return parser.parse_args()


if __name__ == "__main__":
    config = {
        "eval_partition": "single_date_val",
        "dataset_path": str(DATA_DIR),
        "crop_cache_root": str(DEFAULT_CROP_CACHE_ROOT),
        "use_cached_crops": True,
        "require_cached_crops": True,
        "runs_root": None,
        "model_paths": [
            str(PROJECT_ROOT/"checkpoints"/ "docile"/"finetuning"/"pretrained_trocr_base_printed"/"final_model"),
        ],
        "nr_documents": 10,
        "dpi": 300,
        "padding": 2,
        "eval_noise_intensity": 0.0,
        "noise_seed": 42,
        "eval_seed": 0,
        "save_rows": False,
        "run_neural": True,
        "run_neurosymbolic": False,
        "consistency_checker": is_consistent,
        "k": 20,
        "max_iterations": None,
        "max_time": 1.0,
        "heuristic": "GeometricMean",
        "expand_type": "best-child-first",
        "device": None,
    }
    args = parse_args()
    if args.noise_intensity is not None:
        config["eval_noise_intensity"] = args.noise_intensity
    main(config)
