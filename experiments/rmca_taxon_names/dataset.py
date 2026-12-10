import json
from pathlib import Path

from PIL import Image


PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists())
DATA_DIR = PROJECT_ROOT / "data" / "rmca_taxon_names"


def load_example(partition="val", index=0):
    partition_dir = DATA_DIR / partition
    annotation_paths = sorted(partition_dir.glob("*/*.txt"))
    annotation_path = annotation_paths[index]
    image_path = annotation_path.with_suffix(".jpg")
    ground_truth_path = annotation_path.parent / "ground_truth.json"

    image = Image.open(image_path).convert("RGB")
    boxes = load_yolo_boxes(annotation_path, image.size)
    ground_truth = json.loads(ground_truth_path.read_text(encoding="utf-8"))

    return {
        "partition": partition,
        "image_path": image_path,
        "annotation_path": annotation_path,
        "ground_truth_path": ground_truth_path,
        "ground_truth": ground_truth,
        "image": image,
        "boxes": boxes,
    }


def load_yolo_boxes(annotation_path, image_size):
    image_width, image_height = image_size
    boxes = []

    for line in annotation_path.read_text(encoding="utf-8").splitlines():
        class_id, x_center, y_center, width, height = line.split()
        x_center = float(x_center) * image_width
        y_center = float(y_center) * image_height
        width = float(width) * image_width
        height = float(height) * image_height

        boxes.append(
            {
                "class_id": int(class_id),
                "label": "taxon_name",
                "xyxy": (
                    round(x_center - width / 2),
                    round(y_center - height / 2),
                    round(x_center + width / 2),
                    round(y_center + height / 2),
                ),
            }
        )

    return boxes


def crop_box(image, box, padding=0):
    left, top, right, bottom = box["xyxy"]
    image_width, image_height = image.size
    return image.crop((
        max(0, left - padding),
        max(0, top - padding),
        min(image_width, right + padding),
        min(image_height, bottom + padding),
    ))


def crop_taxon_name_box(example, padding=0):
    box = next(box for box in example["boxes"] if box["class_id"] == 0)
    return crop_box(example["image"], box, padding=padding)
