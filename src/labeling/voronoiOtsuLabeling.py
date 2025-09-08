from pathlib import Path
from typing import Optional
import cv2
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from skimage import img_as_float
import pandas as pd

from src.config import (
    BORDER_MASKS_DIR,
    LABELING_DIR,
    ensure_directory_exists,
)
from src.measurementes.measurements import compute_measurements, save_measurement_outputs


def _read_grayscale(image_path: Path) -> Optional[np.ndarray]:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    return image


def _save_labeled_color(label_image: np.ndarray, out_path: Path) -> None:
    # Fondo (label 0) será negro
    mask = (label_image > 0).astype(np.uint8)

    if np.max(label_image) > 0:
        label_hue = np.uint8(179 * label_image / np.max(label_image))
    else:
        label_hue = label_image.astype(np.uint8)

    blank_ch = 255 * np.ones_like(label_hue)
    hsv = cv2.merge([label_hue, blank_ch, blank_ch])
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # Asignar negro al fondo
    rgb[mask == 0] = (0, 0, 0)

    cv2.imwrite(str(out_path), rgb)


def _voronoi_otsu_from_border_mask(
    border_mask: np.ndarray,
    spot_sigma: float = 3.0,
    min_size: int = 300,
    closing_radius: int = 1,
    max_size: Optional[int] = None,
) -> np.ndarray:
    # 255 = objeto, 127 = borde, 0 = fondo
    is_border = (border_mask == 127).astype(np.uint8)

    # Invertir: ahora foreground serán las áreas oscuras (0)
    is_foreground = (border_mask == 0).astype(np.uint8)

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

    # Encontrar picos con dilatación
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

    # Opcional: remover regiones demasiado grandes considerándolas fondo
    if max_size is not None and max_size > 0:
        positive_labels_mask = labels > 0
        if np.any(positive_labels_mask):
            unique_ids, counts = np.unique(labels[positive_labels_mask], return_counts=True)
            for region_id, area in zip(unique_ids, counts):
                if area > max_size:
                    labels[labels == region_id] = 0

    return labels.astype(np.int32)


def _process_single_image(image_path: Path, output_dir: Path, spot_sigma: float, min_size: int, closing_radius: int, max_size: Optional[int]) -> Optional[pd.DataFrame]:
    image = _read_grayscale(image_path)
    if image is None:
        return None

    labels = _voronoi_otsu_from_border_mask(
        image,
        spot_sigma=spot_sigma,
        min_size=min_size,
        closing_radius=closing_radius,
        max_size=max_size,
    )

    name = image_path.stem
    out_path = Path(output_dir) / f"{name}_labeled.jpg"
    _save_labeled_color(labels, out_path)

    # Calcular estadísticas por imagen y devolver DataFrame
    gray_float = img_as_float(image)
    stats_df = compute_measurements(labels, gray_float, pixels_to_um=1.0, image_name=name)
    return stats_df


def process_border_masks_folder(
    spot_sigma: float = 3.0,
    min_size: int = 300,
    closing_radius: int = 1,
    max_workers: int = None,
    max_size: Optional[int] = None,
) -> None:
    input_dir = BORDER_MASKS_DIR
    output_dir = ensure_directory_exists(LABELING_DIR)

    image_paths = sorted(Path(input_dir).glob("*.jpg"))

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                _process_single_image, img_path, output_dir, spot_sigma, min_size, closing_radius, max_size
            )
            for img_path in image_paths
        ]
        results = [f.result() for f in futures]

    # Agregar resultados de todas las imágenes y guardar salidas
    per_image_dfs = [df for df in results if df is not None and not df.empty]
    if per_image_dfs:
        combined_df = pd.concat(per_image_dfs, ignore_index=True)
        save_measurement_outputs(combined_df)
