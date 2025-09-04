from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from skimage.feature import peak_local_max
from skimage.filters import gaussian, threshold_otsu
from skimage.morphology import remove_small_objects, disk, closing
from skimage.segmentation import watershed
from skimage.color import label2rgb

from src.config import (
    BORDER_MASKS_DIR,
    LABELING_DIR,
    ensure_directory_exists,
)


def _read_grayscale(image_path: Path) -> Optional[np.ndarray]:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    return image


def _save_labeled_color(label_image: np.ndarray, out_path: Path) -> None:
    # Convert label image to RGB visualization and save as JPG
    rgb = (label2rgb(label_image, bg_label=0) * 255).astype(np.uint8)
    # OpenCV expects BGR
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_path), bgr)


def _voronoi_otsu_from_border_mask(
    border_mask: np.ndarray,
    spot_sigma: float = 3.0,
    outline_sigma: float = 1.0,
    min_size: int = 300,
    closing_radius: int = 1,
) -> np.ndarray:
    # Interpret input mask values: 255 = object/foreground, 127 = border, 0 = background
    is_border = border_mask == 127
    is_foreground = border_mask == 255

    # Smooth foreground for peak detection (Voronoi seed estimation)
    # Use Gaussian blur on the foreground mask (float) and Otsu to refine
    fg_float = is_foreground.astype(np.float32)
    blurred = gaussian(fg_float, sigma=max(spot_sigma, 0.0), preserve_range=True)

    # Threshold to obtain a clean binary mask for distance computation
    # If Otsu fails (all zeros), fall back to the original foreground
    if np.any(blurred > 0):
        try:
            thr = threshold_otsu(blurred)
            binary = blurred > thr
        except Exception:
            binary = is_foreground
    else:
        binary = is_foreground

    # Exclude explicit border pixels from the binary mask
    binary = np.logical_and(binary, np.logical_not(is_border))

    # Optional morphological closing to unify fragmented regions
    if closing_radius and closing_radius > 0:
        selem = disk(int(closing_radius))
        binary = closing(binary, selem)

    # Remove very small objects to reduce noise
    if min_size and min_size > 0:
        binary = remove_small_objects(binary, min_size=min_size)

    # Distance transform on the refined binary mask
    distance = cv2.distanceTransform((binary.astype(np.uint8)) * 255, cv2.DIST_L2, 5)

    # Find peaks as markers for watershed (min_distance ~ spot_sigma scaled)
    min_distance = max(int(round(spot_sigma * 2)), 1)
    local_maxi = peak_local_max(
        distance,
        min_distance=min_distance,
        labels=binary.astype(np.uint8),
        exclude_border=False,
    )

    # Build markers image
    markers = np.zeros_like(distance, dtype=np.int32)
    for idx, (r, c) in enumerate(local_maxi, start=1):
        markers[r, c] = idx

    # Apply watershed on inverted distance; mask confines to binary foreground
    labels = watershed(-distance, markers, mask=binary)

    # Ensure borders are background (label 0)
    labels[is_border] = 0

    return labels.astype(np.int32)


def process_border_masks_folder(
    spot_sigma: float = 3.0,
    outline_sigma: float = 1.0,
    min_size: int = 300,
    closing_radius: int = 1,
) -> None:
    """
    Processes all JPG images in BORDER_MASKS_DIR and writes color-labeled JPGs
    into LABELING_DIR. No printing or GUI side-effects.

    The input masks are expected to be grayscale images where pixel values
    follow the convention produced by the border generation step:
      - 255: foreground/object interior
      - 127: border pixels
      - 0: background
    """

    input_dir = BORDER_MASKS_DIR
    output_dir = ensure_directory_exists(LABELING_DIR)

    for image_path in sorted(Path(input_dir).glob("*.jpg")):
        image = _read_grayscale(image_path)
        if image is None:
            continue

        labels = _voronoi_otsu_from_border_mask(
            image,
            spot_sigma=spot_sigma,
            outline_sigma=outline_sigma,
            min_size=min_size,
            closing_radius=closing_radius,
        )

        name = image_path.stem
        out_path = Path(output_dir) / f"{name}_labeled.jpg"
        _save_labeled_color(labels, out_path)


