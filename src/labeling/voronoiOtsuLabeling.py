from pathlib import Path
from typing import Optional
import cv2
import numpy as np
from concurrent.futures import ProcessPoolExecutor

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
    # Convertir etiquetas a colores usando OpenCV
    label_hue = np.uint8(179 * label_image / np.max(label_image)) if np.max(label_image) > 0 else label_image
    blank_ch = 255 * np.ones_like(label_hue)
    hsv = cv2.merge([label_hue, blank_ch, blank_ch])
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cv2.imwrite(str(out_path), rgb)


def _voronoi_otsu_from_border_mask(
    border_mask: np.ndarray,
    spot_sigma: float = 3.0,
    min_size: int = 300,
    closing_radius: int = 1,
) -> np.ndarray:
    # 255 = objeto, 127 = borde, 0 = fondo
    is_border = (border_mask == 127).astype(np.uint8)
    is_foreground = (border_mask == 255).astype(np.uint8)

    # Suavizado Gaussian
    blurred = cv2.GaussianBlur(is_foreground, (0, 0), spot_sigma)

    # Otsu threshold
    _, binary = cv2.threshold(blurred, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Excluir bordes
    binary[is_border == 1] = 0

    # Cierre morfológico opcional
    if closing_radius > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (closing_radius*2+1, closing_radius*2+1))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # Remover objetos pequeños usando connectedComponentsWithStats
    if min_size > 0:
        nlabels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        sizes = stats[1:, -1]  # excluir fondo
        mask = np.zeros_like(binary, dtype=np.uint8)
        for i, size in enumerate(sizes, start=1):
            if size >= min_size:
                mask[labels == i] = 1
        binary = mask

    # Distance transform
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)

    # Encontrar picos con dilatación (equivalente rápido a peak_local_max)
    dilated = cv2.dilate(distance, None)
    local_max = (distance == dilated) & (distance > 0)

    coords = np.column_stack(np.where(local_max))
    markers = np.zeros(distance.shape, dtype=np.int32)
    if len(coords) > 0:
        markers[coords[:, 0], coords[:, 1]] = np.arange(1, len(coords) + 1)

    # Watershed necesita 3 canales
    dist_8u = (binary * 255).astype(np.uint8)
    dist_rgb = cv2.cvtColor(dist_8u, cv2.COLOR_GRAY2BGR)

    labels = cv2.watershed(dist_rgb, markers)

    # Bordes vuelven a 0
    labels[is_border == 1] = 0

    return labels.astype(np.int32)


def _process_single_image(image_path: Path, output_dir: Path, spot_sigma: float, min_size: int, closing_radius: int):
    image = _read_grayscale(image_path)
    if image is None:
        return

    labels = _voronoi_otsu_from_border_mask(
        image,
        spot_sigma=spot_sigma,
        min_size=min_size,
        closing_radius=closing_radius,
    )

    name = image_path.stem
    out_path = Path(output_dir) / f"{name}_labeled.jpg"
    _save_labeled_color(labels, out_path)


def process_border_masks_folder(
    spot_sigma: float = 3.0,
    min_size: int = 300,
    closing_radius: int = 1,
    max_workers: int = None,
) -> None:
    input_dir = BORDER_MASKS_DIR
    output_dir = ensure_directory_exists(LABELING_DIR)

    image_paths = sorted(Path(input_dir).glob("*.jpg"))

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                _process_single_image, img_path, output_dir, spot_sigma, min_size, closing_radius
            )
            for img_path in image_paths
        ]
        # Forzar ejecución y capturar excepciones si ocurre
        for f in futures:
            f.result()
