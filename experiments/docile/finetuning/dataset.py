import json
import os
import tempfile
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset as TorchDataset

from experiments.docile.dataset import (
    DATA_DIR,
    DATE_ISSUE_FIELD,
    crop_field_from_page,
    field_text,
    load_docile_dataset,
    render_document_page,
)


DEFAULT_CROP_CACHE_ROOT = DATA_DIR / "single_date_crops"


def noise_label(noise_intensity):
    return str(noise_intensity).replace("-", "m").replace(".", "p")


def crop_cache_dir(
    partition,
    dpi=300,
    padding=2,
    noise_intensity=0.0,
    noise_seed=42,
    cache_root=DEFAULT_CROP_CACHE_ROOT,
):
    return (
        Path(cache_root)
        / partition
        / DATE_ISSUE_FIELD
        / f"dpi_{dpi}_padding_{padding}_noise_seed_{noise_seed}"
        / f"noise_{noise_label(noise_intensity)}"
    )


def crop_manifest_path(
    partition,
    dpi=300,
    padding=2,
    noise_intensity=0.0,
    noise_seed=42,
    cache_root=DEFAULT_CROP_CACHE_ROOT,
):
    return crop_cache_dir(partition, dpi, padding, noise_intensity, noise_seed, cache_root) / "manifest.json"


def load_crop_manifest(
    partition,
    dpi=300,
    padding=2,
    noise_intensity=0.0,
    noise_seed=42,
    cache_root=DEFAULT_CROP_CACHE_ROOT,
):
    manifest_path = crop_manifest_path(partition, dpi, padding, noise_intensity, noise_seed, cache_root)
    if not manifest_path.exists():
        return None

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_dir = manifest_path.parent
    examples_by_idx = {example["document_idx"]: example for example in manifest["examples"]}
    return manifest, manifest_dir, examples_by_idx


def load_cached_crop(example, manifest_dir):
    crop_path = manifest_dir / example["crop_path"]
    with Image.open(crop_path) as image:
        crop = image.convert("RGB").copy()
    return {
        "document_idx": example["document_idx"],
        "docid": example["docid"],
        "page": example["page"],
        "crop": crop,
        "ground_truth": example["ground_truth"],
    }


def apply_scanned_effect(image, noise_intensity, seed):
    if noise_intensity == 0.0:
        return image

    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib-docile"))
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    from experiments.fintabnet.dataset import custom_scanned_effect_image

    return custom_scanned_effect_image(image, noise_intensity, seed=seed)


def load_single_date_documents(split, dataset_path, limit=None):
    dataset = load_docile_dataset(
        split=split,
        dataset_path=dataset_path,
        load_annotations=True,
        load_ocr=False,
    )
    documents = []
    for document in dataset:
        if limit is not None and len(documents) >= limit:
            break
        documents.append(document)
    return documents


def first_date_issue_field(document):
    fields = [
        field
        for field in (*document.annotation.fields, *document.annotation.li_fields)
        if field.fieldtype == DATE_ISSUE_FIELD
    ]
    return fields[0] if fields else None


def extract_noisy_date_issue_example(
    document,
    document_idx=0,
    dpi=300,
    padding=2,
    noise_intensity=0.0,
    noise_seed=42,
    include_page_image=False,
):
    with document:
        field = first_date_issue_field(document)
        if field is None:
            return None

        page_image = render_document_page(document, field.page, dpi=dpi)
        page_image = apply_scanned_effect(page_image, noise_intensity, seed=noise_seed)
        crop = crop_field_from_page(page_image, field, padding=padding)

    example = {
        "document_idx": document_idx,
        "docid": document.docid,
        "page": field.page,
        "crop": crop,
        "ground_truth": field_text(field),
    }
    if include_page_image:
        example["page_image"] = page_image
    return example


class SingleDateDocumentDataset(TorchDataset):
    def __init__(
        self,
        documents,
        document_indices=None,
        partition=None,
        dpi=300,
        padding=2,
        noise_intensity=0.0,
        noise_seed=42,
        cache_root=DEFAULT_CROP_CACHE_ROOT,
        use_cached_crops=False,
        require_cached_crops=False,
    ):
        self.documents = documents
        self.document_indices = list(document_indices) if document_indices is not None else list(range(len(documents)))
        if len(self.document_indices) != len(self.documents):
            raise ValueError("document_indices must have the same length as documents")
        self.partition = partition
        self.dpi = dpi
        self.padding = padding
        self.noise_intensity = noise_intensity
        self.noise_seed = noise_seed
        self.cache_root = Path(cache_root)
        self.use_cached_crops = use_cached_crops
        self.require_cached_crops = require_cached_crops

        self.crop_manifest = None
        self.crop_manifest_dir = None
        self.crop_examples_by_idx = {}
        if self.use_cached_crops and self.partition is not None:
            cached = load_crop_manifest(
                self.partition,
                dpi=self.dpi,
                padding=self.padding,
                noise_intensity=self.noise_intensity,
                noise_seed=self.noise_seed,
                cache_root=self.cache_root,
            )
            if cached is not None:
                self.crop_manifest, self.crop_manifest_dir, self.crop_examples_by_idx = cached

    def __len__(self):
        return len(self.documents)

    def __getitem__(self, idx):
        document_idx = self.document_indices[idx]
        if self.use_cached_crops:
            cached_example = self.crop_examples_by_idx.get(document_idx)
            if cached_example is not None:
                docid = self.documents[idx].docid
                if cached_example["docid"] != docid:
                    raise ValueError(
                        f"Cached crop idx {document_idx} is for docid {cached_example['docid']}, "
                        f"but loaded document has docid {docid}"
                    )
                return load_cached_crop(cached_example, self.crop_manifest_dir)

            if self.require_cached_crops:
                raise FileNotFoundError(
                    f"No cached crop for partition={self.partition}, idx={document_idx}, "
                    f"dpi={self.dpi}, padding={self.padding}, "
                    f"noise_intensity={self.noise_intensity}, noise_seed={self.noise_seed}"
                )

        example = extract_noisy_date_issue_example(
            self.documents[idx],
            document_idx=document_idx,
            dpi=self.dpi,
            padding=self.padding,
            noise_intensity=self.noise_intensity,
            noise_seed=self.noise_seed + document_idx,
        )
        if example is None:
            raise ValueError(f"Document {self.documents[idx].docid} has no {DATE_ISSUE_FIELD} field")
        return example


def single_date_collator(batch):
    return batch
