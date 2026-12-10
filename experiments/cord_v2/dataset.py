from PIL import Image
import io
import json
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from datasets import load_dataset
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = next(parent for parent in HERE.parents if (parent / "pyproject.toml").exists())
DATA_DIR = PROJECT_ROOT / "data" / "cord_v2"


##### Helper functions for CORD v2 #####


def clean_number(num):
    """
    Cleans a number string and returns the corresponding integer. Assume that we are dealing with a whole-unit price (no cents).
    """
    # Keep only digits, minus sign, decimal point, and commas
    filtered = ''.join(ch for ch in num if ch.isdigit() or ch in '-.,')
    # Remove commas and points (thousands separators)
    cleaned = filtered.replace(',', '').replace('.', '')
    # Handle empty or just minus sign
    if cleaned in ('', '-', '.', '-.'):
        return 0
    # Convert to integer
    return int(cleaned)


def load_satisfying_examples_cord_v2(data_partition):
    # Load all data files from the CORD-v2 dataset
    # Filter out the data points not corresponding to the constraint: SUM(prices) == subtotal
    satisfying_examples = []

    if data_partition=="val":
        ds = load_dataset(
        "parquet",
        data_files=str(DATA_DIR / "validation*.parquet")
        )

        for idx, example in enumerate(ds["train"]):
            gt = json.loads(example["ground_truth"])
            
            try:
                menu_price_strings, subtotal_string = extract_relevant_strings(example)
                if sum([clean_number(price) for price in menu_price_strings]) == clean_number(subtotal_string):
                    satisfying_examples.append(example)
            except:
                continue

        return satisfying_examples
    
    elif data_partition == "test":
        # Add all the train examples to the test split to create a larger test split
        # this is okay as there is no learning of (hyper)parameters using the train data
        ds = load_dataset(
            "parquet",
            data_files=[
                str(DATA_DIR / "train-*.parquet"),
                str(DATA_DIR / "test-*.parquet")
            ],
            split="train"   # name is arbitrary here—it just returns the union of the files
        )

        for idx, example in enumerate(ds):
            gt = json.loads(example["ground_truth"])
            
            try:
                menu_price_strings, subtotal_string = extract_relevant_strings(example)
                if sum([clean_number(price) for price in menu_price_strings]) == clean_number(subtotal_string):
                    satisfying_examples.append(example)
            except:
                continue

        return satisfying_examples
    

def load_all_examples_cord_v2(data_partition):
    # Load all data files from the CORD-v2 dataset
    all_examples = []

    if data_partition=="val":
        ds = load_dataset(
        "parquet",
        data_files=str(DATA_DIR / "validation*.parquet")
        )

        for idx, example in enumerate(ds["train"]):
            gt = json.loads(example["ground_truth"])
            
            try:
                menu_price_strings, subtotal_string = extract_relevant_strings(example)
                all_examples.append(example)
            except:
                continue

        return all_examples
    
    elif data_partition == "test":
        # Add all the train examples to the test split to create a larger test split
        # this is okay as there is no learning of (hyper)parameters using the train data
        ds = load_dataset(
            "parquet",
            data_files=[
                str(DATA_DIR / "train-*.parquet"),
                str(DATA_DIR / "test-*.parquet")
            ],
            split="train"   # name is arbitrary here—it just returns the union of the files
        )

        for idx, example in enumerate(ds):
            gt = json.loads(example["ground_truth"])
            
            try:
                menu_price_strings, subtotal_string = extract_relevant_strings(example)
                all_examples.append(example)
            except:
                continue

        return all_examples


def load_unsatisfying_examples_cord_v2(data_partition):
    # Load all data files from the CORD-v2 dataset
    # Filter out the data points not corresponding to the constraint: SUM(prices) == subtotal
    unsatisfying_examples = []

    if data_partition=="val":
        ds = load_dataset(
        "parquet",
        data_files=str(DATA_DIR / "validation*.parquet")
        )

        for idx, example in enumerate(ds["train"]):
            gt = json.loads(example["ground_truth"])
            
            try:
                menu_price_strings, subtotal_string = extract_relevant_strings(example)
                if sum([clean_number(price) for price in menu_price_strings]) != clean_number(subtotal_string):
                    unsatisfying_examples.append(example)
            except:
                continue

        return unsatisfying_examples
    
    elif data_partition == "test":
        # Add all the train examples to the test split to create a larger test split
        # this is okay as there is no learning of (hyper)parameters using the train data
        ds = load_dataset(
            "parquet",
            data_files=[
                str(DATA_DIR / "train-*.parquet"),
                str(DATA_DIR / "test-*.parquet")
            ],
            split="train"   # name is arbitrary here—it just returns the union of the files
        )

        for idx, example in enumerate(ds):
            gt = json.loads(example["ground_truth"])
            
            try:
                menu_price_strings, subtotal_string = extract_relevant_strings(example)
                if sum([clean_number(price) for price in menu_price_strings]) != clean_number(subtotal_string):
                    unsatisfying_examples.append(example)
            except:
                continue

        return unsatisfying_examples


def extract_relevant_strings(example):
    """
    Given a single CORD-v2 example, returns:
    1. List of menu price strings
    2. Subtotal price string
    """
    # Parse ground truth
    gt = json.loads(example["ground_truth"])
    valid_lines = gt.get("valid_line", [])

    # Determine type, subtotal or total
    if "sub_total" in gt["gt_parse"].keys():
        if "subtotal_price" in gt["gt_parse"]["sub_total"].keys():
            price_type = "sub_total"
    elif "total" in gt["gt_parse"].keys():
        if "total_price" in gt["gt_parse"]["total"].keys():
            price_type = "total_price"
    else:
        raise Exception("No valid price type found in ground truth")
    
    menu_price_strings = []
    subtotal_string = None

    # Process each valid_line entry
    for line in valid_lines:
        category = line["category"]
        # We only care about numeric amounts: last word in the line
        last_word = line["words"][-1]
        text = last_word["text"]
        
        if category == "menu.price":
            menu_price_strings.append(text)
        if category == "menu.sub.price":
            menu_price_strings.append(text)
        elif price_type == "sub_total" and category == "sub_total.subtotal_price":
            subtotal_string = text
        elif price_type == "total_price" and category == "total.total_price":
            subtotal_string = text

    return menu_price_strings, subtotal_string


def compress_to_jpeg(img: Image.Image, quality: int) -> Image.Image:
    """
    Compress a PIL Image to JPEG at the given quality, then reload it.

    Parameters
    ----------
    img : PIL.Image.Image
        Source image.
    quality : int
        JPEG quality factor (0 = max compression/poor quality, 100 = no compression/best quality).

    Returns
    -------
    PIL.Image.Image
        The image after JPEG compression artifacts have been applied.
    """
    # Clamp quality into valid range
    q = max(0, min(100, int(quality)))

    # Write to in-memory buffer at that JPEG quality
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=q)
    buf.seek(0)

    # Reload so artifacts are baked into the pixel data
    return Image.open(buf)


def extract_relevant_crops(example, quality=95):
    """
    Given a single CORD-v2 example, returns:
    1. List of cropped PIL Images for each menu.price item
    2. Cropped PIL Image for sub_total.subtotal_price
    3. List of menu price strings
    4. Subtotal price string
    """
    # Load the image
    img = compress_to_jpeg(Image.open(io.BytesIO(example["image"]["bytes"])), quality)
    
    # Parse ground truth
    gt = json.loads(example["ground_truth"])
    valid_lines = gt.get("valid_line", [])

    # Determine type, subtotal or total
    if "sub_total" in gt["gt_parse"].keys():
        if "subtotal_price" in gt["gt_parse"]["sub_total"].keys():
            price_type = "sub_total"
    elif "total" in gt["gt_parse"].keys():
        if "total_price" in gt["gt_parse"]["total"].keys():
            price_type = "total_price"
    else:
        raise Exception("No valid price type found in ground truth")
    
    menu_price_crops = []
    menu_price_strings = []
    subtotal_crop = None
    subtotal_string = None

    # Process each valid_line entry
    for line in valid_lines:
        category = line["category"]
        # We only care about numeric amounts: last word in the line
        last_word = line["words"][-1]
        quad = last_word["quad"]
        # Compute bounding box for this quad
        xs = [quad[k] for k in ("x1","x2","x3","x4")]
        ys = [quad[k] for k in ("y1","y2","y3","y4")]
        x0, y0 = min(xs), min(ys)
        x1, y1 = max(xs), max(ys)
        crop = img.crop((x0, y0, x1, y1))
        text = last_word["text"]
        
        if category == "menu.price":
            menu_price_crops.append(crop)
            menu_price_strings.append(text)
        elif category == "menu.sub.price":
            menu_price_crops.append(crop)
            menu_price_strings.append(text)
        elif price_type == "sub_total" and category == "sub_total.subtotal_price":
            subtotal_crop = crop
            subtotal_string = text
        elif price_type == "total_price" and category == "total.total_price":
            subtotal_crop = crop
            subtotal_string = text

    return menu_price_crops, subtotal_crop, menu_price_strings, subtotal_string


def visualize_example(example, quality=95):
    img = compress_to_jpeg(Image.open(io.BytesIO(example["image"]["bytes"])), quality)

    # Parse the ground-truth JSON
    gt = json.loads(example["ground_truth"])
    valid_lines = gt.get("valid_line", [])

    # Display image and draw each word's bounding box
    fig, ax = plt.subplots(figsize=(6, 8))
    ax.imshow(img)
    ax.axis("off")

    for line in valid_lines:
        for word in line["words"]:
            quad = word["quad"]
            xs = [quad[k] for k in ("x1","x2","x3","x4")]
            ys = [quad[k] for k in ("y1","y2","y3","y4")]
            x0, y0 = min(xs), min(ys)
            w, h = max(xs)-x0, max(ys)-y0
            rect = patches.Rectangle((x0, y0), w, h, linewidth=1, facecolor='none', edgecolor='red')
            ax.add_patch(rect)

    plt.show()


def visualize_relevant_crops(example, quality=95):
    img = compress_to_jpeg(Image.open(io.BytesIO(example["image"]["bytes"])), quality)

    # Parse ground truth
    gt = json.loads(example["ground_truth"])
    valid_lines = gt.get("valid_line", [])

    # Determine type, subtotal or total
    if "sub_total" in gt["gt_parse"].keys():
        if "subtotal_price" in gt["gt_parse"]["sub_total"].keys():
            price_type = "sub_total"
    elif "total" in gt["gt_parse"].keys():
        if "total_price" in gt["gt_parse"]["total"].keys():
            price_type = "total_price"
    else:
        raise Exception("No valid price type found in ground truth")

    # Parse the ground-truth JSON
    valid_lines = gt.get("valid_line", [])

    # Display image and draw each word's bounding box
    fig, ax = plt.subplots(figsize=(6, 8))
    ax.imshow(img)
    ax.axis("off")

    for line in valid_lines:
        category = line["category"]
        # We only care about numeric amounts: last word in the line
        last_word = line["words"][-1]
        quad = last_word["quad"]
        # Compute bounding box for this quad
        xs = [quad[k] for k in ("x1","x2","x3","x4")]
        ys = [quad[k] for k in ("y1","y2","y3","y4")]
        x0, y0 = min(xs), min(ys)
        x1, y1 = max(xs), max(ys)
        w, h = max(xs)-x0, max(ys)-y0
        rect = patches.Rectangle((x0, y0), w, h, linewidth=1, facecolor='none', edgecolor='red')
        
        if category == "menu.price":
            ax.add_patch(rect)
        elif category == "menu.sub.price":
            ax.add_patch(rect)
        elif price_type == "sub_total" and category == "sub_total.subtotal_price":
            ax.add_patch(rect)
        elif price_type == "total_price" and category == "total.total_price":
            ax.add_patch(rect)

    plt.show()


def annotate_img_with_relevant_crops(example, quality=95, draw_digit_indices=False):
    img = compress_to_jpeg(Image.open(io.BytesIO(example["image"]["bytes"])), quality)

    gt = json.loads(example["ground_truth"])
    valid_lines = gt.get("valid_line", [])

    # Determine type: subtotal or total
    if "sub_total" in gt["gt_parse"] and "subtotal_price" in gt["gt_parse"]["sub_total"]:
        price_type = "sub_total"
    elif "total" in gt["gt_parse"] and "total_price" in gt["gt_parse"]["total"]:
        price_type = "total_price"
    else:
        raise ValueError("No valid price type found in ground truth")

    fig, ax = plt.subplots(figsize=(6, 8))
    ax.imshow(img)
    ax.axis("off")

    digit_idx = 0

    for line in valid_lines:
        category = line["category"]
        last_word = line["words"][-1]
        quad = last_word["quad"]

        xs = [quad[k] for k in ("x1", "x2", "x3", "x4")]
        ys = [quad[k] for k in ("y1", "y2", "y3", "y4")]
        x0, y0 = min(xs), min(ys)
        x1, y1 = max(xs), max(ys)
        # Make the bounding box slightly larger to ensure the whole digit is captured, especially if the digit is small
        x_padding = 5
        y_padding = 0
        x0 = max(0, x0 - x_padding)
        y0 = max(0, y0 - y_padding)
        x1 = min(img.width, x1 + x_padding)
        y1 = min(img.height, y1 + y_padding)
        w, h = x1 - x0, y1 - y0

        should_draw = (
            category == "menu.price"
            or category == "menu.sub.price"
            or (price_type == "sub_total" and category == "sub_total.subtotal_price")
            or (price_type == "total_price" and category == "total.total_price")
        )

        if should_draw:
            rect = patches.Rectangle(
                (x0, y0), w, h,
                linewidth=1,
                facecolor="none",
                edgecolor="red",
            )
            ax.add_patch(rect)

            if draw_digit_indices:
                # Draw the digit index to the left of the bounding box, vertically centered
                fontsize = min(14, max(4, h * 72 / fig.dpi * 0.8))

                ax.text(
                    x0 - 3,
                    y0 + h / 2,
                    str(digit_idx),
                    color="red",
                    fontsize=fontsize,
                    va="center",
                    ha="right",
                )

            digit_idx += 1

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)

    return Image.open(buf).copy()


def return_image(example, quality=95):
    img = compress_to_jpeg(Image.open(io.BytesIO(example["image"]["bytes"])), quality)
    fig, ax = plt.subplots(figsize=(6, 8))
    ax.imshow(img)
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()


if __name__ == "__main__":
    # Example usage
    ds = load_satisfying_examples_cord_v2("train+test")
    print("Lenght dataset: ", len(ds))
