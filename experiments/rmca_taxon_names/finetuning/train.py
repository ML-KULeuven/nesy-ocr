"""Fine-tune TrOCR on annotated RMCA taxon-name crops."""

import math
import sys
import time
from datetime import datetime
from pathlib import Path

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists())
for path in (PROJECT_ROOT / "src", PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.rmca_taxon_names.dataset import DATA_DIR  # noqa: E402
from experiments.rmca_taxon_names.finetuning.dataset import (  # noqa: E402
    TaxonNameDataset, load_taxon_records, split_records, taxon_name_collator,
)
from experiments.rmca_taxon_names.finetuning.lightning_module import JsonMetricsLogger, LitTrOCR  # noqa: E402
from experiments.rmca_taxon_names.finetuning.utils import make_run_dir, select_device, write_json  # noqa: E402
from neurosymbolic_ocr.models.trocr import load_neural_ocr_model  # noqa: E402


def load_train_val_records(config):
    records = load_taxon_records(config["train_partition"], config["dataset_path"])
    val_partition = config.get("val_partition") or config["train_partition"]
    if val_partition == config["train_partition"]:
        train, val = split_records(records, config["train_size"])
    else:
        train = records
        val = load_taxon_records(val_partition, config["dataset_path"])
    train_ids = {record["specimen_id"] for record in train}
    if train_ids & {record["specimen_id"] for record in val}:
        raise ValueError("Train and validation partitions contain overlapping specimens")
    for key in ("limit_train", "limit_val"):
        if config.get(key) is not None and config[key] < 1:
            raise ValueError(f"{key} must be positive")
    train = train[:config.get("limit_train")]
    val = val[:config.get("limit_val")]
    return train, val


def main(config):
    start = time.perf_counter()
    if config["epochs"] < 1 or config["batch_size"] < 1 or config["evaluations_per_epoch"] < 1:
        raise ValueError("epochs, batch_size and evaluations_per_epoch must be positive")
    pl.seed_everything(config["seed"], workers=True)
    train_records, val_records = load_train_val_records(config)
    device = torch.device(config["device"]) if config["device"] else select_device()
    checker = None
    if config["training_mode"] == "neurosymbolic":
        from experiments.rmca_taxon_names.constraints import is_consistent
        checker = is_consistent
    model, processor, _ = load_neural_ocr_model(device, model_name=config["model_name"])
    model.train()

    generator = torch.Generator().manual_seed(config["seed"])
    loader_kwargs = dict(
        batch_size=config["batch_size"], num_workers=config["num_workers"],
        collate_fn=taxon_name_collator,
    )
    train_loader = DataLoader(
        TaxonNameDataset(train_records, padding=config["padding"]),
        shuffle=True, generator=generator, **loader_kwargs,
    )
    val_loader = DataLoader(TaxonNameDataset(val_records, padding=config["padding"]), **loader_kwargs)
    lit = LitTrOCR(
        model=model, processor=processor, training_mode=config["training_mode"],
        lr=config["lr"], max_length=config["max_length"], max_epochs=config["epochs"],
        train_steps_per_epoch=len(train_loader), consistency_checker=checker,
        k=config["k"], max_iterations=config["max_iterations"], max_time=config["max_time"],
        heuristic=config["heuristic"], expand_type=config["expand_type"],
    )

    name = config.get("run_name") or (
        f"{datetime.now().strftime('%Y-%m-%d_%H%M%S')}_{config['training_mode']}_seed_{config['seed']}"
    )
    run_dir = make_run_dir(config["output_root"], name)
    checkpoint_dir = Path(config["checkpoint_root"]) / run_dir.name
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "dataset_path": str(Path(config["dataset_path"]).resolve()),
        "ordering": "sorted annotation paths", "train_size": config["train_size"],
        "train_partition": config["train_partition"],
        "val_partition": config.get("val_partition") or config["train_partition"],
        "train_specimen_ids": sorted({record["specimen_id"] for record in train_records}),
        "val_specimen_ids": sorted({record["specimen_id"] for record in val_records}),
        "train_annotations": [str(record["annotation_path"].relative_to(config["dataset_path"])) for record in train_records],
        "val_annotations": [str(record["annotation_path"].relative_to(config["dataset_path"])) for record in val_records],
    }
    config = {**config, "resolved_device": str(device), "run_dir": str(run_dir), "checkpoint_run_dir": str(checkpoint_dir)}
    for directory in (run_dir, checkpoint_dir):
        write_json(directory / "config.json", config)
        write_json(directory / "split.json", manifest)

    metrics_logger = JsonMetricsLogger(run_dir / "fine_tuning_metrics.json")
    checkpoint = pl.callbacks.ModelCheckpoint(
        dirpath=run_dir / "lightning_checkpoints", monitor="val_taxon_acc", mode="max",
        filename="best-{epoch:02d}-{step:06d}-{val_taxon_acc:.4f}",
        auto_insert_metric_name=False, save_top_k=1, save_weights_only=True,
    )
    if device.type == "cuda":
        accelerator, devices = "gpu", [device.index] if device.index is not None else 1
    else:
        accelerator, devices = device.type, 1
    trainer = pl.Trainer(
        default_root_dir=run_dir, accelerator=accelerator, devices=devices,
        max_epochs=config["epochs"], deterministic=True, num_sanity_val_steps=0,
        callbacks=[metrics_logger, checkpoint],
        logger=pl.loggers.CSVLogger(str(run_dir), name="logs", version=""),
        val_check_interval=max(1, math.ceil(len(train_loader) / config["evaluations_per_epoch"])),
        log_every_n_steps=1, enable_model_summary=False,
    )
    print(f"Training on {len(train_records)} crops; validating on {len(val_records)} crops ({device}).")
    before = trainer.validate(lit, val_loader)[0]
    fit_start = time.perf_counter()
    trainer.fit(lit, train_loader, val_loader)
    train_seconds = time.perf_counter() - fit_start
    after = trainer.validate(lit, val_loader)[0]
    final_model = checkpoint_dir / "final_model"
    lit.model.save_pretrained(final_model)
    processor.save_pretrained(final_model)
    best_model = None
    if checkpoint.best_model_path:
        # These checkpoints were written by the trainer immediately above.
        state = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=False)
        lit.load_state_dict(state["state_dict"])
        best_model = checkpoint_dir / "best_model"
        lit.model.save_pretrained(best_model)
        processor.save_pretrained(best_model)
    summary = {
        "training_mode": config["training_mode"], "seed": config["seed"],
        "optimizer_steps": trainer.global_step,
        "n_train_examples": len(train_records), "n_val_examples": len(val_records),
        "before": before, "after": after,
        "best_val_taxon_accuracy": float(checkpoint.best_model_score) if checkpoint.best_model_score is not None else None,
        "train_time_seconds": train_seconds, "total_run_time_seconds": time.perf_counter() - start,
        "final_model_path": str(final_model), "best_model_path": str(best_model) if best_model else None,
        "best_checkpoint_path": checkpoint.best_model_path,
    }
    for directory in (run_dir, checkpoint_dir):
        write_json(directory / "summary.json", summary)
    print(f"Saved final model to {final_model}")
    if best_model:
        print(f"Saved best model to {best_model}")
    return summary


if __name__ == "__main__":
    config = {
        # Cropped taxon-name data: first 100 val labels train, remaining 61 validate.
        "dataset_path": str(DATA_DIR),
        "train_partition": "val",
        "val_partition": None,  # None holds out the remaining labels from train_partition.
        "train_size": 100,
        "padding": 0,
        "limit_train": None,
        "limit_val": None,

        # Starting checkpoint and training settings.
        "model_name": "microsoft/trocr-large-handwritten",  # Hugging Face ID or local model directory.
        "training_mode": "neurosymbolic",  # "neurosymbolic" or "supervised".
        "seed": 0,
        "epochs": 3,
        "batch_size": 1,
        "lr": 5e-6,
        "max_length": 64,
        "evaluations_per_epoch": 2,
        "num_workers": 0,
        "device": None,  # Auto-select; or specify "cpu", "mps", "cuda", "cuda:3", etc.

        # Neurosymbolic pseudo-label decoding.
        "k": 100,
        "max_time": 60.0,
        "max_iterations": None,
        "heuristic": "GeometricMean",
        "expand_type": "left-to-right",

        # Run artifacts.
        "run_name": None,  # Generate a timestamped name when omitted.
        "output_root": str(PROJECT_ROOT / "outputs" / "rmca_taxon_names" / "finetuning"),
        "checkpoint_root": str(PROJECT_ROOT / "checkpoints" / "rmca_taxon_names" / "finetuning"),
    }
    main(config)
