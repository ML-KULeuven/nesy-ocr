"""Local experiment I/O and taxon-name metrics."""

import json
from pathlib import Path

import Levenshtein
import torch


PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists())


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def make_run_dir(root, name):
    root = Path(root)
    for index in range(1000):
        path = root / (name if index == 0 else f"{name}_{index:03d}")
        try:
            path.mkdir(parents=True, exist_ok=False)
            return path
        except FileExistsError:
            continue
    raise RuntimeError(f"Could not create a unique run directory under {root}")


def taxon_metrics(predictions, labels):
    if len(predictions) != len(labels) or not labels:
        raise ValueError("Metrics require equally sized, nonempty predictions and labels")
    lower_predictions = [text.lower() for text in predictions]
    lower_labels = [text.lower() for text in labels]
    return {
        "n_examples": len(labels),
        "exact_accuracy": sum(pred == label for pred, label in zip(predictions, labels)) / len(labels),
        "taxon_accuracy": sum(pred == label for pred, label in zip(lower_predictions, lower_labels)) / len(labels),
        "cer": sum(Levenshtein.distance(pred, label) for pred, label in zip(lower_predictions, lower_labels))
        / max(1, sum(map(len, lower_labels))),
    }
