"""Specimen-level records and ground-truth taxon-box crops."""

import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from experiments.rmca_taxon_names.dataset import DATA_DIR, crop_box, load_yolo_boxes


def load_taxon_records(partition="val", dataset_path=DATA_DIR):
    partition_dir = Path(dataset_path) / partition
    if not partition_dir.is_dir():
        raise FileNotFoundError(f"RMCA partition does not exist: {partition_dir}")
    records = []
    for annotation_path in sorted(partition_dir.glob("*/*.txt")):
        image_path = annotation_path.with_suffix(".jpg")
        ground_truth_path = annotation_path.parent / "ground_truth.json"
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        ground_truth = json.loads(ground_truth_path.read_text(encoding="utf-8"))
        label = ground_truth["label"]["taxon_name"]
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"Missing label.taxon_name in {ground_truth_path}")
        specimen_id = ground_truth["specimen_id"]
        if specimen_id != annotation_path.parent.name:
            raise ValueError(f"Specimen ID does not match folder: {ground_truth_path}")
        records.append({
            "partition": partition,
            "specimen_id": specimen_id,
            "image_path": image_path,
            "annotation_path": annotation_path,
            "ground_truth": label,
        })
    if not records:
        raise ValueError(f"No RMCA annotations found under {partition_dir}")
    return records


def split_records(records, train_size=100):
    """Use the first train_size sorted labels for training, the rest for validation."""
    if not 0 < train_size < len(records):
        raise ValueError(f"train_size must be between 1 and {len(records) - 1}")
    records = sorted(records, key=lambda record: str(record["annotation_path"]))
    train, val = records[:train_size], records[train_size:]
    if {record["specimen_id"] for record in train} & {record["specimen_id"] for record in val}:
        raise ValueError("The label boundary splits a specimen between training and validation")
    return train, val


def select_manifest_records(records, manifest, split="val"):
    partition = manifest[f"{split}_partition"]
    wanted = set(manifest[f"{split}_specimen_ids"])
    selected = [record for record in records if record["specimen_id"] in wanted]
    if not selected or {record["partition"] for record in selected} != {partition}:
        raise ValueError(f"Manifest {split} split does not match the loaded partition")
    missing = wanted - {record["specimen_id"] for record in selected}
    if missing:
        raise ValueError(f"Manifest specimens missing from dataset: {sorted(missing)}")
    return selected


class TaxonNameDataset(Dataset):
    def __init__(self, records, padding=0):
        if padding < 0:
            raise ValueError("padding must be nonnegative")
        self.records = list(records)
        self.padding = padding

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(record["image_path"]) as image:
            image = image.convert("RGB")
        boxes = [
            box for box in load_yolo_boxes(record["annotation_path"], image.size)
            if box["class_id"] == 0
        ]
        if len(boxes) != 1:
            raise ValueError(f"Expected one taxon box in {record['annotation_path']}, got {len(boxes)}")
        left, top, right, bottom = boxes[0]["xyxy"]
        width, height = image.size
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError(f"Invalid taxon box in {record['annotation_path']}: {boxes[0]['xyxy']}")
        crop = crop_box(image, boxes[0], padding=self.padding)
        return {**record, "crop": crop}


def taxon_name_collator(batch):
    # PIL crops have different sizes; TrOCR's processor resizes them later.
    return batch
