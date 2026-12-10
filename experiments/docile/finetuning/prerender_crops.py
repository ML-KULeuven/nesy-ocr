import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists())
for path in (PROJECT_ROOT / "src", PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.docile.dataset import DATA_DIR, DATE_ISSUE_FIELD  # noqa: E402
from experiments.docile.finetuning.dataset import (  # noqa: E402
    DEFAULT_CROP_CACHE_ROOT,
    crop_cache_dir,
    crop_manifest_path,
    extract_noisy_date_issue_example,
    load_single_date_documents,
)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def prerender_partition_noise(
    partition,
    dataset_path,
    cache_root,
    dpi,
    padding,
    noise_intensity,
    noise_seed,
    limit=None,
    overwrite=False,
):
    output_dir = crop_cache_dir(
        partition,
        dpi=dpi,
        padding=padding,
        noise_intensity=noise_intensity,
        noise_seed=noise_seed,
        cache_root=cache_root,
    )
    manifest_path = crop_manifest_path(
        partition,
        dpi=dpi,
        padding=padding,
        noise_intensity=noise_intensity,
        noise_seed=noise_seed,
        cache_root=cache_root,
    )
    if manifest_path.exists() and not overwrite:
        print(f"Skipping existing cache: {manifest_path}")
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    documents = load_single_date_documents(partition, dataset_path, limit=limit)
    output_dir.mkdir(parents=True, exist_ok=True)

    examples = []
    skipped = []
    total_documents = len(documents)
    for idx, document in enumerate(documents):
        print(
            f"Prerendering {partition} noise={noise_intensity} "
            f"document {idx + 1}/{total_documents}: {document.docid}"
        )
        example = extract_noisy_date_issue_example(
            document,
            document_idx=idx,
            dpi=dpi,
            padding=padding,
            noise_intensity=noise_intensity,
            noise_seed=noise_seed + idx,
        )
        if example is None:
            skipped.append({"document_idx": idx, "docid": document.docid})
            continue

        crop_filename = f"{idx:06d}_{document.docid}.png"
        example["crop"].save(output_dir / crop_filename)
        examples.append(
            {
                "document_idx": idx,
                "docid": example["docid"],
                "page": example["page"],
                "ground_truth": example["ground_truth"],
                "crop_path": crop_filename,
            }
        )

    manifest = {
        "partition": partition,
        "field_type": DATE_ISSUE_FIELD,
        "dataset_path": str(dataset_path),
        "cache_root": str(cache_root),
        "dpi": dpi,
        "padding": padding,
        "noise_intensity": noise_intensity,
        "noise_seed": noise_seed,
        "n_documents": total_documents,
        "n_examples": len(examples),
        "n_skipped_documents": len(skipped),
        "skipped_documents": skipped,
        "examples": examples,
    }
    write_json(manifest_path, manifest)
    print(f"Wrote {len(examples)} cached crops to {output_dir}")
    return manifest


def main(config):
    for partition in config["partitions"]:
        for noise_intensity in config["noise_intensities"]:
            prerender_partition_noise(
                partition=partition,
                dataset_path=config["dataset_path"],
                cache_root=config["crop_cache_root"],
                dpi=config["dpi"],
                padding=config["padding"],
                noise_intensity=noise_intensity,
                noise_seed=config["noise_seed"],
                limit=config["limit"],
                overwrite=config["overwrite"],
            )


def parse_args():
    parser = argparse.ArgumentParser(description="Prerender DocILE single-date crops for finetuning.")
    parser.add_argument("--partitions", nargs="+", default=None)
    parser.add_argument("--noise-intensities", nargs="+", type=float, default=None)
    parser.add_argument("--crop-cache-root", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    config = {
        "partitions": ["single_date_train", "single_date_val", "single_date_test"],
        "dataset_path": str(DATA_DIR),
        "crop_cache_root": str(DEFAULT_CROP_CACHE_ROOT),
        "dpi": 300,
        "padding": 2,
        "noise_intensities": [0.0, 0.25, 0.5, 0.75],
        "noise_seed": 42,
        "limit": None,
        "overwrite": False,
    }
    args = parse_args()
    if args.partitions is not None:
        config["partitions"] = args.partitions
    if args.noise_intensities is not None:
        config["noise_intensities"] = args.noise_intensities
    if args.crop_cache_root is not None:
        config["crop_cache_root"] = args.crop_cache_root
    if args.limit is not None:
        config["limit"] = args.limit
    if args.overwrite:
        config["overwrite"] = True
    main(config)
