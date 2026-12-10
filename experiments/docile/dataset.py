from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = next(parent for parent in HERE.parents if (parent / "pyproject.toml").exists())
DATA_DIR = PROJECT_ROOT / "data" / "docile"


DATE_ISSUE_FIELD = "date_issue"
DATE_DUE_FIELD = "date_due"


@dataclass
class DocILEFormulaConstraint:
    constraint_type: str
    arguments: list[int]
    result: int


@dataclass
class DocILEConstrainedExample:
    docid: str
    page: int
    cropped_images: list[Image.Image]
    ground_truth_strings: list[str]
    constraints: list[DocILEFormulaConstraint]
    fieldtypes: list[str]
    line_item_ids: list[int | None]


def _require_docile():
    try:
        from docile.dataset import Dataset
        from docile.dataset.cached_object import CachingConfig
    except ImportError as exc:
        raise ImportError(
            "DocILE support requires the optional package 'docile-benchmark'. "
            "Install it in the experiment environment with: "
            "conda run -n nesy_tacle_env pip install --no-deps docile-benchmark"
        ) from exc

    return Dataset, CachingConfig


def load_docile_dataset(
    split: str = "val",
    dataset_path: str | Path = DATA_DIR,
    load_annotations: bool = True,
    load_ocr: bool = False,
):
    Dataset, CachingConfig = _require_docile()
    return Dataset(
        split,
        Path(dataset_path),
        load_annotations=load_annotations,
        load_ocr=load_ocr,
        cache_images=CachingConfig.DISK,
    )


def field_text(field) -> str:
    return "" if field.text is None else str(field.text)


def render_document_page(document, page: int = 0, dpi: int = 200) -> Image.Image:
    import fitz

    pdf_path = DATA_DIR / "date_pdfs" / f"{document.docid}.pdf"
    if not pdf_path.exists():
        pdf_path = document.data_paths.pdf_path(document.docid)

    pdf_bytes = pdf_path.read_bytes()
    pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    pdf_page = pdf[page]
    pixmap = pdf_page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False)
    return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)


def field_to_crop(document, field, padding: int = 2, dpi: int = 200) -> Image.Image:
    image = render_document_page(document, field.page, dpi=dpi)
    return crop_field_from_page(image, field, padding=padding)


def crop_field_from_page(image: Image.Image, field, padding: int = 2) -> Image.Image:
    """Crop a DocILE field from an already-rendered page image."""
    bbox = field.bbox.to_absolute_coords(*image.size)
    left = max(0, bbox.left - padding)
    top = max(0, bbox.top - padding)
    right = min(image.width, bbox.right + padding)
    bottom = min(image.height, bbox.bottom + padding)
    return image.crop((left, top, right, bottom))


def extract_field_crops(
    document,
    field_type: str,
    dpi: int = 200,
    padding: int = 2,
) -> list[tuple[Image.Image, str]]:
    """Render a document and return every crop and label for one field type.

    Matching fields are collected from both KILE fields and line-item fields.
    Each page containing a match is rendered once at ``dpi`` and reused for all
    crops on that page. The returned tuples contain ``(PIL.Image, text)``.
    """
    fields = [
        field
        for field in (*document.annotation.fields, *document.annotation.li_fields)
        if field.fieldtype == field_type
    ]
    rendered_pages = {
        page: render_document_page(document, page=page, dpi=dpi)
        for page in {field.page for field in fields}
    }
    return [
        (
            crop_field_from_page(rendered_pages[field.page], field, padding=padding),
            field_text(field),
        )
        for field in fields
    ]


def count_fieldtypes(dataset, limit: int | None = None) -> Counter:
    counts: Counter = Counter()
    for index, document in enumerate(dataset):
        if limit is not None and index >= limit:
            break
        counts.update(field.fieldtype for field in document.annotation.fields)
        counts.update(field.fieldtype for field in document.annotation.li_fields)
    return counts


def group_line_item_fields(document) -> dict[int, list]:
    grouped: dict[int, list] = defaultdict(list)
    for field in document.annotation.li_fields:
        if field.line_item_id is not None:
            grouped[field.line_item_id].append(field)
    return dict(grouped)


def document_summary(document) -> dict:
    return {
        "docid": document.docid,
        "page_count": document.page_count,
        "document_type": document.annotation.document_type,
        "currency": document.annotation.currency,
        "language": document.annotation.language,
        "kile_fields": len(document.annotation.fields),
        "lir_fields": len(document.annotation.li_fields),
        "line_items": len(group_line_item_fields(document)),
    }


def fields_for_page(
    document,
    page: int,
    include_kile: bool = True,
    include_lir: bool = True,
    fieldtypes: Sequence[str] | None = None,
) -> list[tuple[str, object]]:
    selected_fieldtypes = set(fieldtypes or [])
    fields = []

    if include_kile:
        fields.extend(("KILE", field) for field in document.annotation.page_fields(page))
    if include_lir:
        fields.extend(("LIR", field) for field in document.annotation.page_li_fields(page))
    if selected_fieldtypes:
        fields = [(kind, field) for kind, field in fields if field.fieldtype in selected_fieldtypes]

    return fields


def plot_document_page(
    document,
    page: int = 0,
    dpi: int = 200,
    include_kile: bool = True,
    include_lir: bool = True,
    fieldtypes: Sequence[str] | None = None,
    show_text: bool = True,
    figsize: tuple[int, int] = (12, 16),
):
    import os
    import tempfile

    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib-docile"))
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    image = render_document_page(document, page, dpi=dpi)
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(image)
    ax.set_title(f"{document.docid} page {page}")
    ax.axis("off")

    colors = {"KILE": "tab:blue", "LIR": "tab:orange"}
    for kind, field in fields_for_page(document, page, include_kile, include_lir, fieldtypes):
        bbox = field.bbox.to_absolute_coords(*image.size)
        color = colors[kind]
        rect = patches.Rectangle(
            (bbox.left, bbox.top),
            bbox.width,
            bbox.height,
            linewidth=1.5,
            edgecolor=color,
            facecolor="none",
        )
        ax.add_patch(rect)

        if show_text:
            label_parts = [kind, field.fieldtype or ""]
            if field.line_item_id is not None:
                label_parts.append(f"li={field.line_item_id}")
            label = " ".join(label_parts)
            ax.text(
                bbox.left,
                max(0, bbox.top - 4),
                label,
                color="white",
                fontsize=7,
                bbox={"facecolor": color, "alpha": 0.85, "pad": 1, "edgecolor": "none"},
            )

    return fig, ax


def plot_constrained_example(example: DocILEConstrainedExample, figsize: tuple[int, int] | None = None):
    import os
    import tempfile

    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib-docile"))
    import matplotlib.pyplot as plt

    count = len(example.cropped_images)
    if figsize is None:
        figsize = (max(8, 2.4 * count), 2.8)
    fig, axes = plt.subplots(1, count, figsize=figsize)
    if count == 1:
        axes = [axes]

    for index, (ax, image, text, fieldtype, line_item_id) in enumerate(
        zip(
            axes,
            example.cropped_images,
            example.ground_truth_strings,
            example.fieldtypes,
            example.line_item_ids,
        )
    ):
        ax.imshow(image)
        title = f"{index}: {fieldtype}"
        if line_item_id is not None:
            title += f"\nli={line_item_id}"
        title += f"\n{text}"
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    fig.suptitle(f"{example.docid} page {example.page} constrained crops")
    fig.tight_layout()
    return fig, axes


def _first_field(fields: Iterable, fieldtypes: Sequence[str]):
    fieldtype_set = set(fieldtypes)
    return next(
        (
            field
            for field in fields
            if field.fieldtype in fieldtype_set and field_text(field).strip()
        ),
        None,
    )


def _matching_fields(fields: Iterable, fieldtypes: Sequence[str]) -> list:
    fieldtype_set = set(fieldtypes)
    return [
        field
        for field in fields
        if field.fieldtype in fieldtype_set and field_text(field).strip()
    ]


def document_has_date_pair(document) -> bool:
    fieldtypes = {field.fieldtype for field in document.annotation.fields}
    return {DATE_ISSUE_FIELD, DATE_DUE_FIELD}.issubset(fieldtypes)


def document_has_date_issue(document) -> bool:
    fieldtypes = {field.fieldtype for field in document.annotation.fields}
    return {DATE_ISSUE_FIELD}.issubset(fieldtypes)


def count_documents_with_date_pair(dataset) -> int:
    return sum(document_has_date_pair(document) for document in dataset)


def build_date_order_example(
    document,
    require_parseable: bool = True,
    require_satisfied: bool = True,
) -> DocILEConstrainedExample | None:
    issue_field = _first_field(document.annotation.fields, [DATE_ISSUE_FIELD])
    due_field = _first_field(document.annotation.fields, [DATE_DUE_FIELD])
    if issue_field is None or due_field is None:
        return None

    if require_parseable:
        from experiments.docile.inference.constraints import parse_date_text

        issue_date = parse_date_text(field_text(issue_field))
        due_date = parse_date_text(field_text(due_field))
        if issue_date is None or due_date is None:
            return None
        if require_satisfied and issue_date > due_date:
            return None

    fields = [issue_field, due_field]
    return DocILEConstrainedExample(
        docid=document.docid,
        page=issue_field.page,
        cropped_images=[field_to_crop(document, field) for field in fields],
        ground_truth_strings=[field_text(field) for field in fields],
        constraints=[DocILEFormulaConstraint("DATE_LTE", [0], 1)],
        fieldtypes=[field.fieldtype or "" for field in fields],
        line_item_ids=[None, None],
    )


def iter_date_order_examples(
    split: str = "val",
    dataset_path: str | Path = DATA_DIR,
    max_examples: int | None = None,
    require_parseable: bool = True,
    require_satisfied: bool = True,
):
    dataset = load_docile_dataset(split=split, dataset_path=dataset_path)
    yielded = 0

    for document in dataset:
        example = build_date_order_example(
            document,
            require_parseable=require_parseable,
            require_satisfied=require_satisfied,
        )
        if example is None:
            continue

        yield example
        yielded += 1
        if max_examples is not None and yielded >= max_examples:
            break


def load_date_order_examples(*args, **kwargs) -> list[DocILEConstrainedExample]:
    return list(iter_date_order_examples(*args, **kwargs))


def _main() -> None:
    parser = argparse.ArgumentParser(description="Inspect DocILE field types.")
    parser.add_argument("--dataset-path", default=str(DATA_DIR))
    parser.add_argument("--split", default="val")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    dataset = load_docile_dataset(args.split, args.dataset_path)
    counts = count_fieldtypes(dataset, limit=args.limit)
    for fieldtype, count in counts.most_common():
        print(f"{fieldtype}\t{count}")


if __name__ == "__main__":
    _main()
