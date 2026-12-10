from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import fitz  # PyMuPDF
import random
import json
import os
from IPython.display import display, HTML
from augraphy import AugraphyPipeline, default_augraphy_pipeline
from augraphy.augmentations.inkbleed import InkBleed
from augraphy.augmentations.dirtyrollers import DirtyRollers
from augraphy.augmentations.dirtydrum import DirtyDrum
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = next(parent for parent in HERE.parents if (parent / "pyproject.toml").exists())
DATA_DIR = PROJECT_ROOT / "data" / "fintabnet"


##### Helper functions for loading and visualization #####


def pdf_to_image(pdf_path: str, dpi: int = 300) -> Image.Image:
    """
    Load the first page of the PDF at `pdf_path` and rasterize it at `dpi`,
    returning a single PIL Image.
    """
    pdf_path = DATA_DIR / "fintabnet" / pdf_path
    doc = fitz.open(pdf_path)
    zoom = dpi / 72  # MuPDF’s base is 72 dpi
    mat = fitz.Matrix(zoom, zoom)

    # Render only the first page
    page = doc[0]
    pix = page.get_pixmap(matrix=mat, alpha=False)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

    doc.close()
    return img


def display_image(input_data, dpi):
    """
    Display an image given:
      - a file path (str)
      - a PIL Image
      - a NumPy array
    """
    if isinstance(input_data, str):
        input_data = DATA_DIR / "fintabnet" / input_data
        img = Image.open(input_data)
    elif isinstance(input_data, Image.Image):
        img = input_data
    elif isinstance(input_data, np.ndarray):
        img = Image.fromarray(input_data)
    else:
        raise TypeError("Must be file path, PIL Image, or NumPy array")

    plt.figure(figsize=(6, 8), dpi=dpi)
    plt.axis('off')
    plt.imshow(img)
    plt.show()


def default_scanned_effect_image(img_input) -> Image.Image:
    """
    Take a PIL Image or NumPy array, apply Augraphy’s default
    “scanned paper” pipeline, and return a new PIL Image.
    """
    if isinstance(img_input, Image.Image):
        arr = np.array(img_input)
    elif isinstance(img_input, np.ndarray):
        arr = img_input
    else:
        raise TypeError("Input must be PIL Image or NumPy array")

    pipeline = default_augraphy_pipeline()
    dirty = pipeline(arr)
    return Image.fromarray(dirty)


def custom_scanned_effect_image(
    img: Image.Image,
    noise_intensity: float,
    seed: int = 42
) -> Image.Image:
    """
    Deterministic scanned-paper effect: same augmentations every time,
    only their strength scales with noise_intensity (0→1).
    """
    # clamp intensity
    # ni = max(0.0, min(1.0, noise_intensity))
    ni = noise_intensity
    if ni == 0.0:
        return img

    # fixed seed for repeatable pattern
    random.seed(seed)
    np.random.seed(seed)

    # 1) ink-phase
    # ensure shift-scale is never zero
    max_shift = max(1, int(10 * ni))
    ink_phase = [
        InkBleed(
            intensity_range=(1* ni, 2* ni), 
            kernel_size=(7, 7),
            severity=(1* ni, 2* ni),
            p=1
        )
    ]
    
    # 2) paper-phase: always swap paper texture
    # always generate both primary and blend textures
    paper_phase = []

    # 3) post-phase: always run
    post_phase = [
        # DirtyDrum(line_width_range=(2, 5),
        #               line_concentration=0.3,
        #               direction=2,
        #               noise_intensity=ni/2,
        #               noise_value=(0, 5),
        #               ksize=(3, 3),
        #               sigmaX=0,
        #               )
        DirtyDrum(line_width_range=(0, 2),
                      line_concentration=0.3,
                      direction=2,
                      noise_intensity=ni/2,
                      noise_value=(0, 10),
                      ksize=(1, 1),
                      sigmaX=0,
                      )
    ]

    pipeline = AugraphyPipeline(
        ink_phase=ink_phase,
        paper_phase=paper_phase,
        post_phase=post_phase
    )

    arr = np.array(img)
    out = pipeline.augment(arr)["output"]
    return Image.fromarray(out)


def custom_scanned_effect_image_no_inkbleed(
    img: Image.Image,
    noise_intensity: float,
    seed: int = 42
) -> Image.Image:
    """
    Deterministic scanned-paper effect: same augmentations every time,
    only their strength scales with noise_intensity (0→1).
    """
    # clamp intensity
    # ni = max(0.0, min(1.0, noise_intensity))
    ni = noise_intensity
    if ni == 0.0:
        return img

    # fixed seed for repeatable pattern
    random.seed(seed)
    np.random.seed(seed)

    # 1) ink-phase
    # ensure shift-scale is never zero
    max_shift = max(1, int(10 * ni))
    ink_phase = [
        # InkBleed(
        #     intensity_range=(1* ni, 2* ni), 
        #     kernel_size=(7, 7),
        #     severity=(1* ni, 2* ni),
        #     p=1
        # )
    ]
    
    # 2) paper-phase: always swap paper texture
    # always generate both primary and blend textures
    paper_phase = []

    # 3) post-phase: always run
    post_phase = [
        # DirtyDrum(line_width_range=(2, 5),
        #               line_concentration=0.3,
        #               direction=2,
        #               noise_intensity=ni/2,
        #               noise_value=(0, 5),
        #               ksize=(3, 3),
        #               sigmaX=0,
        #               )
        DirtyDrum(line_width_range=(0, 2),
                      line_concentration=0.3,
                      direction=2,
                      noise_intensity=ni/2,
                      noise_value=(0, 10),
                      ksize=(1, 1),
                      sigmaX=0,
                      )
    ]

    pipeline = AugraphyPipeline(
        ink_phase=ink_phase,
        paper_phase=paper_phase,
        post_phase=post_phase
    )

    arr = np.array(img)
    out = pipeline.augment(arr)["output"]
    return Image.fromarray(out)


def load_constrained_fintabnet_data(type):
    with (DATA_DIR / "fintabnet" / "annotations_with_constraints" / f"{type}.jsonl").open("r", encoding="utf-8") as fp:
        annotations = []
        for line in fp:
            sample = json.loads(line)
            annotations.append(sample)
    return annotations


def load_cleaned_fintabnet_data(split_type):
    """
    The data split for the fine-tuning experiments
    """
    jsonl_path = DATA_DIR / "fintabnet" / "neurosymbolic_cleaned_split" / f"finetuning_{split_type}_cleaned.jsonl"

    annotations = []
    with jsonl_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            annotations.append(json.loads(line))

    return annotations


def load_cleaned_fintabnet_data_for_inference(split_type):
    """
    For the inference experiments there is no training so we only use the validation part of the fine-tuning split to set hyperparameters
    and combine the train and test splits of the fine-tuning split into a large test partition for inference
    """
    annotations = []
    assert ((split_type=="val") or (split_type=="test"))

    if split_type == "val":
        jsonl_path = DATA_DIR / "fintabnet" / "neurosymbolic_cleaned_split" / f"finetuning_{split_type}_cleaned.jsonl"
        with jsonl_path.open("r", encoding="utf-8") as fp:
            for line in fp:
                annotations.append(json.loads(line))
                
    elif split_type == "test":
        jsonl_path = DATA_DIR / "fintabnet" / "neurosymbolic_cleaned_split" / f"finetuning_{split_type}_cleaned.jsonl"
        with jsonl_path.open("r", encoding="utf-8") as fp:
            for line in fp:
                annotations.append(json.loads(line))
        split_type = "train"
        jsonl_path = DATA_DIR / "fintabnet" / "neurosymbolic_cleaned_split" / f"finetuning_{split_type}_cleaned.jsonl"
        with jsonl_path.open("r", encoding="utf-8") as fp:
            for line in fp:
                annotations.append(json.loads(line))

    return annotations


def visualize_multiple_cells(table, img, cell_indices, dpi=300):
    table_bbox = table['annotations'][-1]['bbox']

    # Render image from PDF
    zoom = dpi / 72

    # Convert table bbox to image coordinates
    x0_table, y0_table, x1_table, y1_table = table_bbox
    x0_img_table = x0_table * zoom
    x1_img_table = x1_table * zoom
    y0_img_table = img.height - (y1_table * zoom)
    y1_img_table = img.height - (y0_table * zoom)
    cropped_table = img.crop((x0_img_table, y0_img_table, x1_img_table, y1_img_table))

    # Plot the table
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(cropped_table)

    # Draw each cell bbox and label
    for i, idx in enumerate(cell_indices):
        x0, y0, x1, y1 = table['annotations'][idx]['bbox']
        x0_img = x0 * zoom
        x1_img = x1 * zoom
        y0_img = img.height - (y1 * zoom)
        y1_img = img.height - (y0 * zoom)

        rel_x0 = x0_img - x0_img_table
        rel_y0 = y0_img - y0_img_table
        rel_width = x1_img - x0_img
        rel_height = y1_img - y0_img

        # Draw rectangle
        rect = patches.Rectangle(
            (rel_x0, rel_y0), rel_width, rel_height,
            edgecolor='red', facecolor='none', linewidth=1
        )
        ax.add_patch(rect)

        # Add label near top-left corner of box
        # ax.text(
        #     rel_x0 - 10, rel_y0 + 6, str(i),
        #     color='red', fontsize=8, backgroundcolor='none'
        # )

    ax.set_title("Table with Cell BBoxes")
    ax.axis('off')
    plt.tight_layout()
    plt.show()


def visualize_html(table):
    display(HTML(table['html']))


def get_cropped_cell_image_and_text(table, img, cell_idx, dpi=300):
    cell = table['annotations'][cell_idx]
    table_bbox = table['annotations'][-1]['bbox']
    cell_bbox = cell['bbox']
    cell_text = cell['string']

    # Set zoom factor
    zoom = dpi / 72

    # Convert full cell bbox to image coordinates
    x0, y0, x1, y1 = cell_bbox
    x0_img = x0 * zoom
    x1_img = x1 * zoom
    y0_img = img.height - (y1 * zoom)
    y1_img = img.height - (y0 * zoom)
    cell_crop = img.crop((x0_img, y0_img, x1_img, y1_img))

    return cell_crop, cell_text


def get_multiple_cropped_cell_images_and_text(table, img, cell_indices, dpi=300):
    table_bbox = table['annotations'][-1]['bbox']

    # Render full page once for efficiency
    zoom = dpi / 72

    results_images = []
    results_texts = []

    for cell_idx in cell_indices:
        cell = table['annotations'][cell_idx]
        cell_bbox = cell['bbox']
        cell_text = cell['string']

        # Convert bbox to image coordinates
        x0, y0, x1, y1 = cell_bbox
        x0_img = x0 * zoom
        x1_img = x1 * zoom
        y0_img = img.height - (y1 * zoom)
        y1_img = img.height - (y0 * zoom)

        # Crop region
        cell_crop = img.crop((x0_img, y0_img, x1_img, y1_img))
        results_images.append(cell_crop)
        results_texts.append(cell_text)

    return results_images, results_texts


##### Post-processing function #####


def post_process_string(string):
     # return string.upper().replace('—', '-').replace('.', ',').replace(' ', '')
     return string.upper().replace('—', '-').replace(' ', '')
