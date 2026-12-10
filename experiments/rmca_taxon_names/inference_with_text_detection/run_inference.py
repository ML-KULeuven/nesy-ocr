import json
import sys
import time
from datetime import date
from pathlib import Path
from statistics import mean, stdev

import Levenshtein
import torch
from transformers import set_seed
from ultralytics import YOLO


PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists())
for path in (PROJECT_ROOT / "src", PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.rmca_taxon_names.constraints import is_consistent, load_taxon_name_set  # noqa: E402
from experiments.rmca_taxon_names.dataset import DATA_DIR, load_example  # noqa: E402
from neurosymbolic_ocr.decoding.astar import A_star_decoding  # noqa: E402
from neurosymbolic_ocr.decoding.heuristics import build_length_heuristic  # noqa: E402
from neurosymbolic_ocr.evaluation.runners import token_list_to_string  # noqa: E402
from neurosymbolic_ocr.models.trocr import (  # noqa: E402
    load_neural_ocr_model,
    multiple_images_to_pixel_values,
    neural_OCR_multiple_images_token_output,
)


def post_processing(neural_prediction, allowed_taxon_names):
    normalized_prediction = neural_prediction.lower()
    return min(
        allowed_taxon_names,
        key=lambda taxon_name: Levenshtein.distance(normalized_prediction, taxon_name.lower()),
    )


def prediction_matches_label(predicted_string, ground_truth_label):
    return predicted_string is not None and predicted_string.lower() == ground_truth_label.lower()


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def select_yolo_device():
    if torch.cuda.is_available():
        return 0
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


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
    return PROJECT_ROOT / "outputs" / "rmca_taxon_names" / "inference_with_text_detection" / f"{data_partition}_results"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_examples(partition, nr_examples=None):
    annotation_paths = sorted((DATA_DIR / partition).glob("*/*.txt"))
    if nr_examples is not None:
        annotation_paths = annotation_paths[:nr_examples]
    return [load_example(partition, index) for index in range(len(annotation_paths))]


def crop_xyxy(image, xyxy, padding=0):
    left, top, right, bottom = [round(value) for value in xyxy]
    image_width, image_height = image.size
    return image.crop((
        max(0, left - padding),
        max(0, top - padding),
        min(image_width, right + padding),
        min(image_height, bottom + padding),
    ))


def highest_confidence_detection(result):
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return None

    confidences = boxes.conf.detach().cpu().tolist()
    xyxys = boxes.xyxy.detach().cpu().tolist()
    classes = boxes.cls.detach().cpu().tolist()
    best_index = max(range(len(confidences)), key=lambda index: confidences[index])
    return {
        "xyxy": xyxys[best_index],
        "confidence": confidences[best_index],
        "class_id": int(classes[best_index]),
    }


def crop_highest_confidence_detection_with_metadata(image, yolo_model, conf=0.0, padding=0, device=None):
    results = yolo_model.predict(
        source=image,
        conf=conf,
        device=device,
        verbose=False,
    )
    detection = highest_confidence_detection(results[0])
    if detection is None:
        return None, None
    return crop_xyxy(image, detection["xyxy"], padding=padding), detection


def run_neural(crop, model, processor, device):
    tokens, token_ids = neural_OCR_multiple_images_token_output(model, processor, [crop], device, return_ids=True)
    return token_list_to_string(tokens[0]), tokens[0], token_ids[0]


def run_neurosymbolic(crop, model, processor, tokenizer, allowed_taxon_names, config, device):
    _, neural_tokens, _ = run_neural(crop, model, processor, device)
    neural_token_length = len(neural_tokens)
    heuristic = build_length_heuristic(config["heuristic"], neural_token_length)
    pixel_values = multiple_images_to_pixel_values([crop], processor, device)

    node = A_star_decoding(
        model,
        pixel_values,
        tokenizer,
        constraints=None,
        is_satisfiable=config["consistency_checker"],
        k=config["k"],
        heuristic=heuristic,
        max_iterations=config["max_iterations"],
        max_time=config["max_time"],
        device=device,
        expand_type=config["expand_type"],
    )
    if node is None:
        neural_output = token_list_to_string(neural_tokens)
        return post_processing(neural_output, allowed_taxon_names), True
    return token_list_to_string(node.partial_sequences_tokens[0]), False


def score_output(output, ground_truth_label, runtime, timed_out=False, detection_failed=False):
    return {
        "output": output,
        "runtime": runtime,
        "correct": prediction_matches_label(output, ground_truth_label),
        "timed_out": bool(timed_out),
        "detection_failed": bool(detection_failed),
    }


def no_detection_result(ground_truth_label, detection_runtime, config):
    result = {
        "neural": None,
        "neural_post_processed": None,
        "neurosymbolic": None,
    }
    if config["run_neural"]:
        result["neural"] = score_output(None, ground_truth_label, detection_runtime, detection_failed=True)
    if config["run_post_processing"]:
        result["neural_post_processed"] = score_output(None, ground_truth_label, detection_runtime, detection_failed=True)
    if config["run_neurosymbolic"]:
        result["neurosymbolic"] = score_output(None, ground_truth_label, detection_runtime, detection_failed=True)
    return result


def evaluate_methods(example, yolo_model, model, processor, tokenizer, allowed_taxon_names, config, ocr_device, yolo_device):
    image = example["image"]
    ground_truth_label = example["ground_truth"]["label"]["taxon_name"]
    result = {
        "detection": None,
        "neural": None,
        "neural_post_processed": None,
        "neurosymbolic": None,
    }

    start = time.perf_counter()
    crop, detection = crop_highest_confidence_detection_with_metadata(
        image,
        yolo_model,
        conf=config["yolo_confidence"],
        padding=config["detection_padding"],
        device=yolo_device,
    )
    detection_runtime = time.perf_counter() - start
    result["detection"] = {
        "found": detection is not None,
        "runtime": detection_runtime,
        "confidence": None if detection is None else detection["confidence"],
        "class_id": None if detection is None else detection["class_id"],
        "xyxy": None if detection is None else detection["xyxy"],
    }

    if crop is None:
        result.update(no_detection_result(ground_truth_label, detection_runtime, config))
        return result

    neural_output = None
    neural_runtime = None
    if config["run_neural"] or config["run_post_processing"]:
        start = time.perf_counter()
        neural_output, _, _ = run_neural(crop, model, processor, ocr_device)
        neural_runtime = time.perf_counter() - start

    if config["run_neural"]:
        result["neural"] = score_output(neural_output, ground_truth_label, detection_runtime + neural_runtime)

    if config["run_post_processing"]:
        start = time.perf_counter()
        post_processed_output = post_processing(neural_output, allowed_taxon_names)
        post_processing_runtime = time.perf_counter() - start
        result["neural_post_processed"] = score_output(
            post_processed_output,
            ground_truth_label,
            detection_runtime + neural_runtime + post_processing_runtime,
        )
        result["neural_post_processed"]["levenshtein_distance"] = Levenshtein.distance(
            neural_output.lower(),
            post_processed_output.lower(),
        )

    if config["run_neurosymbolic"]:
        start = time.perf_counter()
        neurosymbolic_output, timed_out = run_neurosymbolic(
            crop,
            model,
            processor,
            tokenizer,
            allowed_taxon_names,
            config,
            ocr_device,
        )
        runtime = time.perf_counter() - start
        result["neurosymbolic"] = score_output(
            neurosymbolic_output,
            ground_truth_label,
            detection_runtime + runtime,
            timed_out=timed_out,
        )

    return result


def summarize_method(rows, method_name):
    rows = [row[method_name] for row in rows if row[method_name] is not None]
    if not rows:
        return None

    total_time = sum(row["runtime"] for row in rows)
    correct = sum(row["correct"] for row in rows)
    return {
        "n_examples": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows),
        "avg_time_per_example_seconds": total_time / len(rows),
        "timeout_rate": mean(row["timed_out"] for row in rows),
        "detection_failure_rate": mean(row["detection_failed"] for row in rows),
    }


def summarize_detection(rows):
    detections = [row["detection"] for row in rows]
    if not detections:
        return None
    return {
        "n_examples": len(detections),
        "found": sum(row["found"] for row in detections),
        "detection_rate": mean(row["found"] for row in detections),
        "avg_time_per_example_seconds": mean(row["runtime"] for row in detections),
    }


def summarize_run(rows, seed):
    return {
        "seed": seed,
        "n_examples": len(rows),
        "detection": summarize_detection(rows),
        "neural": summarize_method(rows, "neural"),
        "neural_post_processed": summarize_method(rows, "neural_post_processed"),
        "neurosymbolic": summarize_method(rows, "neurosymbolic"),
    }


def mean_std(values):
    return {"mean": mean(values), "std": stdev(values) if len(values) > 1 else 0.0}


def aggregate_method(summaries, method_name):
    method_summaries = [summary[method_name] for summary in summaries if summary[method_name] is not None]
    if not method_summaries:
        return None

    return {
        metric: mean_std([summary[metric] for summary in method_summaries])
        for metric in ["accuracy", "avg_time_per_example_seconds", "timeout_rate", "detection_failure_rate"]
    }


def aggregate_detection(summaries):
    detection_summaries = [summary["detection"] for summary in summaries if summary["detection"] is not None]
    if not detection_summaries:
        return None
    return {
        metric: mean_std([summary[metric] for summary in detection_summaries])
        for metric in ["detection_rate", "avg_time_per_example_seconds"]
    }


def aggregate_summaries(summaries):
    return {
        "seeds": [summary["seed"] for summary in summaries],
        "n_runs": len(summaries),
        "detection": aggregate_detection(summaries),
        "neural": aggregate_method(summaries, "neural"),
        "neural_post_processed": aggregate_method(summaries, "neural_post_processed"),
        "neurosymbolic": aggregate_method(summaries, "neurosymbolic"),
    }


def evaluate_run(examples, yolo_model, model, processor, tokenizer, allowed_taxon_names, config, run_dir, seed, ocr_device, yolo_device):
    set_all_seeds(seed)
    rows = []
    per_example_path = run_dir / f"per_example_seed_{seed}.json"

    for example_idx, example in enumerate(examples):
        row = {
            "example_idx": example_idx,
            "seed": seed,
            "partition": example["partition"],
            "image_path": str(example["image_path"]),
            "specimen_id": example["ground_truth"]["specimen_id"],
            "label_taxon_name": example["ground_truth"]["label"]["taxon_name"],
            "database_taxon_name": example["ground_truth"]["database"]["taxon_name"],
            **evaluate_methods(
                example,
                yolo_model,
                model,
                processor,
                tokenizer,
                allowed_taxon_names,
                config,
                ocr_device,
                yolo_device,
            ),
        }
        rows.append(row)
        write_json(per_example_path, rows)
        print(f"Seed {seed}, example {example_idx} ({row['specimen_id']}) processed.")

    write_json(per_example_path, rows)
    summary = summarize_run(rows, seed)
    write_json(run_dir / f"summary_seed_{seed}.json", summary)
    return summary


def main(config):
    output_root = config.get("output_root") or output_root_for(config["data_partition"])
    run_dir = make_run_dir(output_root)
    ocr_device = torch.device(config["ocr_device"]) if config["ocr_device"] else select_device()
    yolo_device = config["yolo_device"] if config["yolo_device"] is not None else select_yolo_device()
    yolo_weights = Path(config["yolo_weights"])
    if not yolo_weights.exists():
        raise FileNotFoundError(yolo_weights)

    config = {
        **config,
        "yolo_weights": str(yolo_weights),
        "output_root": str(output_root),
        "run_dir": str(run_dir),
        "resolved_ocr_device": str(ocr_device),
        "resolved_yolo_device": yolo_device,
    }
    config_for_json = {**config, "consistency_checker": config["consistency_checker"].__name__}
    write_json(run_dir / "config.json", config_for_json)

    examples = load_examples(config["data_partition"], config["nr_examples"])
    allowed_taxon_names = load_taxon_name_set()
    print(f"Writing RMCA taxon-name inference-with-text-detection outputs to {run_dir}")
    print(f"Loaded {len(examples)} examples from split '{config['data_partition']}'.")
    print(f"Loaded {len(allowed_taxon_names)} allowed taxon names.")
    print(f"Loading YOLO detector from {yolo_weights}.")

    yolo_model = YOLO(yolo_weights)
    model, processor, tokenizer = load_neural_ocr_model(ocr_device, model_name=config["model_name"])
    model.eval()

    summaries = [
        evaluate_run(
            examples,
            yolo_model,
            model,
            processor,
            tokenizer,
            allowed_taxon_names,
            config,
            run_dir,
            seed,
            ocr_device,
            yolo_device,
        )
        for seed in config["seeds"]
    ]
    aggregate = aggregate_summaries(summaries)
    write_json(run_dir / "aggregate_summary.json", aggregate)
    print(f"Wrote aggregate summary to {run_dir / 'aggregate_summary.json'}")
    return aggregate


if __name__ == "__main__":
    config = {
        "data_partition": "val",
        "model_name": "microsoft/trocr-large-handwritten",
        "yolo_weights": str(
            PROJECT_ROOT
            / "checkpoints"
            / "rmca_taxon_names"
            / "inference_with_text_detection"
            / "yolo_runs"
            / "taxon_name_val_seed_0_mps_memory_safe-7"
            / "weights"
            / "best.pt"
        ),
        "nr_examples": 50,
        "seeds": [0],
        "run_neural": True,
        "run_post_processing": True,
        "run_neurosymbolic": True,
        "yolo_confidence": 0.0,
        "detection_padding": 20,
        "k": 100,
        "max_iterations": None,
        "max_time": 30.0,
        "heuristic": "GeometricMean",
        "expand_type": "left-to-right",
        "consistency_checker": is_consistent,
        "ocr_device": None,  # Set manually, e.g. "cuda:3"; use None for auto-select.
        "yolo_device": None,  # Set manually, e.g. "mps", 0, or "cpu"; use None for auto-select.
        "output_root": None,
    }
    main(config)
