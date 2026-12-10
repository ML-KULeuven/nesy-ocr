import re
import os
from PIL import Image
from typing import List, Tuple
from pathlib import Path


##### Helper functions for loading #####


PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").exists())
DATA_DIR = PROJECT_ROOT / "data" / "cvl"
DATA_PATH = DATA_DIR / "cvl-database-1-1" / "trainset" / "words"


def natural_key(s):
    """Split string into list of strings/ints for natural sorting."""
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'([0-9]+)', s)]


def get_word_image(root_dir, writer_idx, image_idx):
    writer_dirs = sorted(
        [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))], key=natural_key
    )
    if writer_idx >= len(writer_dirs):
        raise IndexError(f"Writer index {writer_idx} out of range ({len(writer_dirs)} writers).")
    
    writer_dir = writer_dirs[writer_idx]
    writer_path = os.path.join(root_dir, writer_dir)

    images = sorted(
        [f for f in os.listdir(writer_path) if f.lower().endswith(".tif")], key=natural_key
    )
    if image_idx >= len(images):
        raise IndexError(f"Image index {image_idx} out of range ({len(images)} images).")

    print(images)

    image_name = images[image_idx]
    image_path = os.path.join(writer_path, image_name)

    # extract the text between the last '-' and the extension
    base = os.path.splitext(os.path.basename(image_name))[0]
    # rpartition returns (head, sep, tail); tail is after the last '-'
    word_text = base.rpartition('-')[2]

    # open and fully load the image so file handles are not left open
    with Image.open(image_path) as im:
        img = im.convert("RGB")  # remove if you want original mode

    return img, word_text


def get_word_images(root_dir, writer_indices, image_idx):
    """
    Given a list of writer indices and a single image index,
    return ([PIL.Image, ...], common_word_string).
    
    Checks that all images correspond to the same word (based on filename).
    Raises ValueError if not all word strings match.
    """
    # get sorted writer directories
    writer_dirs = sorted(
        [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))],
        key=natural_key
    )

    images = []
    words = []

    for writer_idx in writer_indices:
        if writer_idx >= len(writer_dirs):
            raise IndexError(f"Writer index {writer_idx} out of range (max {len(writer_dirs)-1}).")

        writer_dir = writer_dirs[writer_idx]
        writer_path = os.path.join(root_dir, writer_dir)

        # get sorted image list
        image_files = sorted(
            [f for f in os.listdir(writer_path) if f.lower().endswith(".tif")],
            key=natural_key
        )

        if image_idx >= len(image_files):
            raise IndexError(f"Image index {image_idx} out of range for writer {writer_dir} ({len(image_files)} images).")

        image_name = image_files[image_idx]
        image_path = os.path.join(writer_path, image_name)

        # extract word (text between last '-' and extension)
        base = os.path.splitext(os.path.basename(image_name))[0]
        word_text = base.rpartition('-')[2]

        # load the image
        with Image.open(image_path) as im:
            img = im.convert("RGB")

        images.append(img)
        words.append(word_text)

    # verify all words are identical
    if len(set(words)) != 1:
        raise ValueError(f"Not all images share the same word: {set(words)}")

    return images, words[0]


def get_word_images_advanced(root_dir: str, writer_indices: List[int], nb_images: int) -> List[tuple]:
    """
    Build, for each writer, a dictionary {word -> one image path for that word},
    compute the intersection of words across all chosen writers, and return
    `nb_images` entries they all share as a list of tuples:
        [(img_w1, img_w2, ..., img_wN, word), ...]
    where img_wk is a PIL.Image for writer k and `word` is the common word string.

    Selection preserves the natural encounter order (no sorting of common words).
    Raises ValueError if fewer than `nb_images` common words exist.

    Assumptions:
    - Images are .tif files in each writer's directory.
    - The word is parsed as the text after the last '-' in the filename (before extension).
    - `natural_key` is available in scope (same as your existing function).
    """

    # get sorted writer directories
    writer_dirs = sorted(
        [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))],
        key=natural_key
    )

    # --- Build per-writer dict: word -> one image path ---
    per_writer_word2path: List[dict] = []
    for writer_idx in writer_indices:
        if writer_idx >= len(writer_dirs):
            raise IndexError(f"Writer index {writer_idx} out of range (max {len(writer_dirs)-1}).")

        writer_dir = writer_dirs[writer_idx]
        writer_path = os.path.join(root_dir, writer_dir)

        image_files = sorted(
            [f for f in os.listdir(writer_path) if f.lower().endswith(".tif")],
            key=natural_key
        )

        word2path = {}
        for fname in image_files:
            base = os.path.splitext(os.path.basename(fname))[0]
            word_text = base.rpartition('-')[2] if '-' in base else base
            if word_text not in word2path:
                word2path[word_text] = os.path.join(writer_path, fname)

        per_writer_word2path.append(word2path)

    # --- Find common words across all selected writers ---
    common_words = set(per_writer_word2path[0].keys())
    for d in per_writer_word2path[1:]:
        common_words &= set(d.keys())

    if not common_words:
        raise ValueError("No common words found across the selected writers.")

    # preserve encounter order based on the first writer’s list
    ordered_common_words = [w for w in per_writer_word2path[0].keys() if w in common_words]

    if len(ordered_common_words) < nb_images:
        raise ValueError(
            f"Only {len(ordered_common_words)} common words available; "
            f"cannot return nb_images={nb_images}."
        )

    selected_words = ordered_common_words[:nb_images]

    # --- Load images and assemble tuples ---
    results: List[tuple] = []
    for w in selected_words:
        imgs = []
        for word2path in per_writer_word2path:
            img_path = word2path[w]
            with Image.open(img_path) as im:
                imgs.append(im.convert("RGB"))
        results.append((imgs, w))

    return results
