import argparse
import json
import random
import sys
import time
from datetime import date
from pathlib import Path

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader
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
    single_date_collator,
)
from experiments.docile.finetuning.lightning_module import JsonMetricsLogger, LitTrOCR  # noqa: E402
from experiments.docile.inference_single_date.constraints import is_consistent  # noqa: E402
from neurosymbolic_ocr.models.trocr import load_neural_ocr_model  # noqa: E402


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
    pl.seed_everything(seed, workers=True)


def noise_label(noise_intensity):
    return str(noise_intensity).replace("-", "m").replace(".", "p")


def make_run_dir(output_root, run_name):
    output_root = Path(output_root)
    for suffix in [""] + [f"_{i:03d}" for i in range(1, 1000)]:
        run_dir = output_root / f"{run_name}{suffix}"
        if not run_dir.exists():
            run_dir.mkdir(parents=True)
            return run_dir
    raise RuntimeError(f"Could not create a unique run directory under {output_root}")


def output_root_for():
    return PROJECT_ROOT / "outputs" / "docile" / "finetuning"


def checkpoint_root_for():
    return PROJECT_ROOT / "checkpoints" / "docile" / "finetuning"


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def lightning_accelerator_and_devices(device):
    if device.type == "cuda":
        return "gpu", [device.index] if device.index is not None else 1
    if device.type == "mps":
        return "mps", 1
    return "cpu", 1


def make_tensorboard_logger(run_dir):
    try:
        from pytorch_lightning.loggers import TensorBoardLogger

        return TensorBoardLogger(save_dir=str(run_dir), name="tensorboard", version="")
    except (ImportError, ModuleNotFoundError) as exc:
        raise ModuleNotFoundError(
            "TensorBoard logging requires tensorboard. Install it with: "
            "conda run -n nesy_ocr_paper python -m pip install tensorboard"
        ) from exc


def config_for_json(config):
    return {
        **config,
        "consistency_checker": config["consistency_checker"].__name__,
    }


def make_dataset(documents, document_indices, config, partition, noise_intensity):
    return SingleDateDocumentDataset(
        documents,
        document_indices=document_indices,
        partition=partition,
        dpi=config["dpi"],
        padding=config["padding"],
        noise_intensity=noise_intensity,
        noise_seed=config["noise_seed"],
        cache_root=config["crop_cache_root"],
        use_cached_crops=config["use_cached_crops"],
        require_cached_crops=config["require_cached_crops"],
    )


def load_train_documents(config):
    if config["sample_train_documents"] and config["nr_train_documents"] is not None:
        documents = load_single_date_documents(
            config["train_partition"],
            config["dataset_path"],
            limit=None,
        )
        if config["nr_train_documents"] > len(documents):
            raise ValueError(
                f"Cannot sample {config['nr_train_documents']} train documents from only {len(documents)} documents"
            )

        rng = random.Random(config["seed"])
        document_indices = sorted(rng.sample(range(len(documents)), config["nr_train_documents"]))
        return [documents[idx] for idx in document_indices], document_indices

    documents = load_single_date_documents(
        config["train_partition"],
        config["dataset_path"],
        limit=config["nr_train_documents"],
    )
    return documents, list(range(len(documents)))


def make_loaders(train_ds, val_ds, config, seed):
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader_kwargs = {
        "batch_size": config["batch_size"],
        "num_workers": config["num_workers"],
        "collate_fn": single_date_collator,
        "pin_memory": False,
    }
    return (
        DataLoader(train_ds, shuffle=True, generator=generator, **loader_kwargs),
        DataLoader(val_ds, shuffle=False, **loader_kwargs),
    )


def load_metric_events(metrics_path):
    if not metrics_path.exists():
        return {"val": []}
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def best_metric(events, name):
    values = [event.get(name) for event in events if event.get(name) is not None]
    return max(values) if values else None


def summarize_run(
    metrics_path,
    train_time_seconds,
    total_run_time_seconds,
    noise_intensity,
    seed,
    save_best_model,
    final_model_path,
    best_model_path,
    best_checkpoint_path,
    best_model_val_date_accuracy,
):
    metrics = load_metric_events(metrics_path)
    val_events = metrics.get("val", [])

    before_val = val_events[0] if val_events else {}
    final_val = val_events[-1] if val_events else {}

    attempted = sum(event.get("pseudolabel_attempted", 0) for event in val_events)
    defaulted = sum(event.get("pseudolabel_defaulted", 0) for event in val_events)
    used = sum(event.get("pseudolabel_used", 0) for event in val_events)

    before_val_date_accuracy = before_val.get("val_date_acc")
    final_val_date_accuracy = final_val.get("val_date_acc")

    return {
        "noise_intensity": noise_intensity,
        "seed": seed,
        "save_best_model": save_best_model,
        "train_time_seconds": train_time_seconds,
        "total_run_time_seconds": total_run_time_seconds,
        "validation_events": val_events,
        "best_val_date_accuracy": best_metric(val_events, "val_date_acc"),
        "final_val_date_accuracy": final_val_date_accuracy,
        "delta_val_date_accuracy": (
            final_val_date_accuracy - before_val_date_accuracy
            if final_val_date_accuracy is not None and before_val_date_accuracy is not None
            else None
        ),
        "pseudolabel_attempted": attempted,
        "pseudolabel_used": used,
        "pseudolabel_defaulted": defaulted,
        "pseudolabel_default_rate": defaulted / attempted if attempted else 0.0,
        "final_model_path": str(final_model_path),
        "best_model_path": str(best_model_path) if best_model_path is not None else None,
        "best_checkpoint_path": str(best_checkpoint_path) if best_checkpoint_path is not None else None,
        "best_model_val_date_accuracy": best_model_val_date_accuracy,
    }


def metric_value(metrics, name):
    if not metrics:
        return None
    value = metrics[0].get(name)
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().item()
    return value


def export_hf_model_from_checkpoint(lit, processor, checkpoint_path, output_path):
    if checkpoint_path is not None:
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
        lit.load_state_dict(checkpoint["state_dict"])

    output_path.mkdir(parents=True, exist_ok=True)
    lit.model.save_pretrained(output_path)
    processor.save_pretrained(output_path)


def train_one_run(
    train_documents,
    train_document_indices,
    val_documents,
    val_document_indices,
    config,
    run_dir,
    checkpoint_run_dir,
    device,
):
    set_all_seeds(config["seed"])
    metrics_path = run_dir / "fine_tuning_metrics.json"
    final_model_path = checkpoint_run_dir / "final_model"
    best_model_path = checkpoint_run_dir / "best_model" if config["save_best_model"] else None
    lightning_checkpoint_dir = run_dir / "lightning_checkpoints" if config["save_best_model"] else None
    if lightning_checkpoint_dir is not None:
        lightning_checkpoint_dir.mkdir(parents=True, exist_ok=True)

    model, processor, tokenizer = load_neural_ocr_model(device, model_name=config["model_name"])
    model.train()

    train_ds = make_dataset(
        train_documents,
        train_document_indices,
        config,
        config["train_partition"],
        config["noise_intensity"],
    )
    val_ds = make_dataset(
        val_documents,
        val_document_indices,
        config,
        config["val_partition"],
        config["noise_intensity"],
    )
    train_loader, val_loader = make_loaders(train_ds, val_ds, config, config["seed"])

    lit = LitTrOCR(
        model=model,
        processor=processor,
        tokenizer=tokenizer,
        lr=config["lr"],
        max_length=config["max_length"],
        max_epochs=config["epochs"],
        train_steps_per_epoch=max(1, len(train_loader)),
        consistency_checker=config["consistency_checker"],
        k=config["k"],
        max_iterations=config["max_iterations"],
        max_time=config["max_time"],
        heuristic=config["heuristic"],
        device=device,
        expand_type=config["expand_type"],
    )

    accelerator, devices = lightning_accelerator_and_devices(device)
    callbacks = [JsonMetricsLogger(metrics_path)]
    checkpoint_callback = None
    if config["save_best_model"]:
        checkpoint_callback = pl.callbacks.ModelCheckpoint(
            dirpath=lightning_checkpoint_dir,
            filename="best-{epoch:02d}-{step:06d}-{val_date_acc:.4f}",
            monitor="val_date_acc",
            mode="max",
            save_top_k=1,
            save_last=False,
            auto_insert_metric_name=False,
        )
        callbacks.append(checkpoint_callback)

    trainer = pl.Trainer(
        default_root_dir=run_dir,
        max_epochs=config["epochs"],
        accelerator=accelerator,
        devices=devices,
        logger=make_tensorboard_logger(run_dir),
        log_every_n_steps=1,
        val_check_interval=1.0 / config["evaluations_per_epoch"],
        check_val_every_n_epoch=1,
        enable_checkpointing=config["save_best_model"],
        deterministic=True,
        num_sanity_val_steps=0,
        callbacks=callbacks,
    )

    initial_val_metrics = trainer.validate(lit, val_loader)
    initial_val_date_acc = metric_value(initial_val_metrics, "val_date_acc")
    initial_checkpoint_path = None
    if config["save_best_model"]:
        initial_checkpoint_path = lightning_checkpoint_dir / "initial.ckpt"
        trainer.save_checkpoint(initial_checkpoint_path)

    start = time.perf_counter()
    trainer.fit(lit, train_loader, val_loader)
    train_time_seconds = time.perf_counter() - start

    trainer.validate(lit, val_loader)

    final_model_path.mkdir(parents=True, exist_ok=True)
    lit.model.save_pretrained(final_model_path)
    processor.save_pretrained(final_model_path)

    best_checkpoint_path = None
    best_model_val_date_accuracy = None
    if config["save_best_model"]:
        best_fit_checkpoint_path = Path(checkpoint_callback.best_model_path) if checkpoint_callback.best_model_path else None
        best_fit_score = (
            checkpoint_callback.best_model_score.detach().cpu().item()
            if checkpoint_callback.best_model_score is not None
            else None
        )
        if initial_val_date_acc is not None and (best_fit_score is None or initial_val_date_acc >= best_fit_score):
            best_checkpoint_path = initial_checkpoint_path
            best_model_val_date_accuracy = initial_val_date_acc
        else:
            best_checkpoint_path = best_fit_checkpoint_path
            best_model_val_date_accuracy = best_fit_score

        export_hf_model_from_checkpoint(lit, processor, best_checkpoint_path, best_model_path)

    return summarize_run(
        metrics_path,
        train_time_seconds,
        None,
        config["noise_intensity"],
        config["seed"],
        config["save_best_model"],
        final_model_path,
        best_model_path,
        best_checkpoint_path,
        best_model_val_date_accuracy,
    )


def main(config):
    total_start = time.perf_counter()
    output_root = config.get("output_root") or output_root_for()
    run_name = config.get("run_name") or (
        f"{date.today().isoformat()}_noise_{noise_label(config['noise_intensity'])}_seed_{config['seed']}_k_{config['k']}"
    )
    run_dir = make_run_dir(output_root, run_name)
    checkpoint_root = config.get("checkpoint_root") or checkpoint_root_for()
    checkpoint_run_dir = Path(checkpoint_root) / run_dir.name
    device = torch.device(config["device"]) if config["device"] else select_device()
    config = {
        **config,
        "output_root": str(output_root),
        "run_dir": str(run_dir),
        "checkpoint_root": str(checkpoint_root),
        "checkpoint_run_dir": str(checkpoint_run_dir),
        "resolved_device": str(device),
    }
    write_json(run_dir / "config.json", config_for_json(config))
    write_json(checkpoint_run_dir / "config.json", config_for_json(config))

    train_documents, train_document_indices = load_train_documents(config)
    val_documents = load_single_date_documents(
        config["val_partition"],
        config["dataset_path"],
        limit=config["nr_val_documents"],
    )
    val_document_indices = list(range(len(val_documents)))

    print(f"Training DocILE single-date model with noise={config['noise_intensity']}, seed={config['seed']}")
    summary = train_one_run(
        train_documents,
        train_document_indices,
        val_documents,
        val_document_indices,
        config,
        run_dir,
        checkpoint_run_dir,
        device,
    )
    summary["total_run_time_seconds"] = time.perf_counter() - total_start
    summary["n_train_documents"] = len(train_documents)
    summary["sample_train_documents"] = config["sample_train_documents"]
    if config["sample_train_documents"]:
        summary["train_document_indices"] = train_document_indices
    write_json(run_dir / "summary.json", summary)
    write_json(checkpoint_run_dir / "summary.json", summary)
    print(f"Wrote DocILE finetuning outputs to {run_dir}")
    print(f"Wrote DocILE final finetuned model to {summary['final_model_path']}")
    if summary["best_model_path"] is not None:
        print(f"Wrote DocILE best finetuned model to {summary['best_model_path']}")
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Finetune TrOCR on DocILE single-date crops.")
    parser.add_argument("--seed", type=int, default=None, help="Training seed. Overrides config['seed'].")
    parser.add_argument("--k", type=int, default=None, help="Beam/search width. Overrides config['k'].")
    parser.add_argument(
        "--noise-intensity",
        type=float,
        default=None,
        help="Training scan-noise intensity. Overrides config['noise_intensity'].",
    )
    return parser.parse_args()


if __name__ == "__main__":
    config = {
        "train_partition": "single_date_train",
        "val_partition": "single_date_val",
        "dataset_path": str(DATA_DIR),
        "checkpoint_root": str(checkpoint_root_for()),
        "save_best_model": False,
        "crop_cache_root": str(DEFAULT_CROP_CACHE_ROOT),
        "use_cached_crops": True,
        "require_cached_crops": True,
        "model_name": "microsoft/trocr-base-printed",
        "nr_train_documents": 250,
        "sample_train_documents": True,
        "nr_val_documents": 200,
        "dpi": 300,
        "padding": 2,
        "noise_intensity": 0.25,
        "noise_seed": 42,   # Seed for artificial noise
        "seed": 0,
        "consistency_checker": is_consistent,
        "k": 20,
        "max_iterations": None,
        "max_time": 1.0,
        "heuristic": "GeometricMean",
        "expand_type": "left-to-right",
        "batch_size": 1,
        "lr": 5e-6,
        "epochs": 5,
        "evaluations_per_epoch": 2,
        "max_length": 32,
        "num_workers": 0,
        "device": None,
    }
    args = parse_args()
    if args.seed is not None:
        config["seed"] = args.seed
    if args.k is not None:
        config["k"] = args.k
    if args.noise_intensity is not None:
        config["noise_intensity"] = args.noise_intensity
    main(config)
