"""
Optimized voronoi otsu labeling for image segmentation and coloring
Uses OpenCV for speed with multi-threading
Takes images from borderMasks folder, segments them with colored labels, and saves them back
"""

import os
from pathlib import Path
import numpy as np
import cv2
import time

cv2.setUseOptimized(True)
cv2.setNumThreads(1)
print(f"[INFO] OpenCV threads: {cv2.getNumThreads()}")
print(f"[INFO] Optimizaciones activas: {cv2.useOptimized()}")

def voronoi_otsu_labeling_optimized(image: np.ndarray, spot_sigma: float = 5,
                                   outline_sigma: float = 1, min_size: int = 50,
                                   closing_radius: int = 3) -> np.ndarray:
    """
    Segmenta la imagen usando voronoi otsu labeling optimizado con OpenCV.
    """
    start = time.time()
    if image.dtype != np.uint8:
        image = cv2.convertScaleAbs(image)

    unique_vals = np.unique(image)
    is_binary = np.all(np.isin(unique_vals, [0, 255]))

    if is_binary:
        binary_spots = (image > 0).astype(np.uint8)
        binary_outline = binary_spots.copy()
    else:
        # Paso 1: Detección de spots
        spot_sigma_int = max(1, int(spot_sigma))
        spot_detection = cv2.GaussianBlur(image, (spot_sigma_int*2+1, spot_sigma_int*2+1), spot_sigma)

        # Paso 2: Umbralización Otsu
        _, binary_spots = cv2.threshold(spot_detection, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary_spots = (binary_spots > 0).astype(np.uint8)

        # Paso 4: Detección de contornos
        outline_sigma_int = max(1, int(outline_sigma))
        outline_detection = cv2.GaussianBlur(image, (outline_sigma_int*2+1, outline_sigma_int*2+1), outline_sigma)
        _, binary_outline = cv2.threshold(outline_detection, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary_outline = (binary_outline > 0).astype(np.uint8)

    # Paso 3: Limpieza morfológica (cerrado configurable)
    closing_radius_int = int(max(0, closing_radius))
    if closing_radius_int > 0:
        closing_kernel_size = 2 * closing_radius_int + 1
        closing_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (closing_kernel_size, closing_kernel_size)
        )
        binary_spots = cv2.morphologyEx(binary_spots, cv2.MORPH_CLOSE, closing_kernel)

    num_labels, labels = cv2.connectedComponents(binary_spots)
    for i in range(1, num_labels):
        if np.sum(labels == i) < min_size:
            binary_spots[labels == i] = 0

    # Paso 5: Combinar
    combined = binary_spots & binary_outline

    # Paso 6: Etiquetado
    num_labels, labeled = cv2.connectedComponents(combined)

    if num_labels > 1:
        dist_transform = cv2.distanceTransform(combined, cv2.DIST_L2, 5)

        kernel_size = max(3, int(spot_sigma))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        local_max = cv2.dilate(dist_transform, kernel)
        local_max_mask = (dist_transform == local_max) & (dist_transform > 0.1 * dist_transform.max())

        _, markers = cv2.connectedComponents(local_max_mask.astype(np.uint8))
        markers = markers.astype(np.int32)

        # Use inverted distance for better watershed
        inv_dist = cv2.bitwise_not(cv2.normalize(dist_transform, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8))
        watershed_input = cv2.cvtColor(inv_dist, cv2.COLOR_GRAY2BGR)
        cv2.watershed(watershed_input, markers)
        labeled = np.where(markers == -1, 0, markers)
    else:
        labeled = np.zeros_like(combined, dtype=np.int32)

    print(f"Segmentation time: {time.time() - start:.2f}s")
    return labeled

def exclude_labels_on_edges_optimized(labeled_image: np.ndarray) -> np.ndarray:
    start = time.time()
    border_labels = np.unique(np.concatenate([
        labeled_image[0, :], labeled_image[-1, :],
        labeled_image[:, 0], labeled_image[:, -1]
    ]))
    border_labels = border_labels[border_labels != 0]

    mask = np.isin(labeled_image, border_labels, invert=True)

    result = labeled_image.copy()
    result[~mask] = 0

    _, result = cv2.connectedComponents((result > 0).astype(np.uint8))
    print(f"Edge exclusion time: {time.time() - start:.2f}s")
    return result

def create_colored_labels_optimized(labeled_image: np.ndarray) -> np.ndarray:
    start = time.time()
    max_label = labeled_image.max()
    if max_label == 0:
        return np.zeros((*labeled_image.shape, 3), dtype=np.uint8)

    # Predefined colors
    colors = np.array([
        [255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], [255, 0, 255],
        [0, 255, 255], [128, 0, 0], [0, 128, 0], [0, 0, 128], [128, 128, 0],
        [128, 0, 128], [0, 128, 128], [64, 0, 0], [0, 64, 0], [0, 0, 64],
        [64, 64, 0], [64, 0, 64], [0, 64, 64], [192, 0, 0], [0, 192, 0]
    ], dtype=np.uint8)

    num_predef = len(colors)
    if max_label > num_predef:
        extra_hues = np.arange(num_predef, max_label) * 137.5 % 360
        hsv_extra = np.column_stack((extra_hues, np.full_like(extra_hues, 255), np.full_like(extra_hues, 255))).astype(np.uint8)
        extra_colors = cv2.cvtColor(hsv_extra.reshape(1, -1, 3), cv2.COLOR_HSV2BGR).reshape(-1, 3)
        colors = np.vstack((colors, extra_colors))

    # Lookup table for colors
    color_lut = np.zeros((max_label + 1, 3), dtype=np.uint8)
    color_lut[1:] = colors[(np.arange(max_label) % len(colors))]

    colored_image = color_lut[labeled_image]
    print(f"Coloring time: {time.time() - start:.2f}s")
    return colored_image

def process_single_image(input_image_path: str, output_image_path: str,
                        spot_sigma: float = 5, outline_sigma: float = 1,
                        min_size: int = 50, closing_radius: int = 3) -> bool:
    try:
        start = time.time()
        print(f"Procesando: {Path(input_image_path).name}")

        img = cv2.imread(input_image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"Error: No se pudo cargar la imagen {input_image_path}")
            return False

        unique_vals = np.unique(img)
        if not np.all(np.isin(unique_vals, [0, 255])):
            print("  Convirtiendo a binaria...")
            _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        print("  Aplicando segmentación voronoi otsu...")
        segmented = voronoi_otsu_labeling_optimized(
            img, spot_sigma=spot_sigma,
            outline_sigma=outline_sigma,
            min_size=min_size, closing_radius=closing_radius
        )

        segmented_clean = exclude_labels_on_edges_optimized(segmented)
        num_objects = segmented_clean.max()
        print(f"  Objetos detectados: {num_objects}")

        print("  Coloreando etiquetas...")
        colored_image = create_colored_labels_optimized(segmented_clean)

        success = cv2.imwrite(output_image_path, colored_image)
        if success:
            print(f"  Guardado en: {Path(output_image_path).name}")
            print(f"Total time for image: {time.time() - start:.2f}s")
            return True
        else:
            print(f"  Error al guardar: {output_image_path}")
            return False

    except Exception as e:
        print(f"  Error procesando {Path(input_image_path).name}: {str(e)}")
        return False

def process_border_masks_folder(border_masks_path: str = None,
                               output_path: str = None,
                               spot_sigma: float = 5, outline_sigma: float = 1,
                               min_size: int = 50, closing_radius: int = 3):
    from src.config import BORDER_MASKS_DIR, LABELING_DIR

    if border_masks_path is None:
        border_masks_path = str(BORDER_MASKS_DIR)
    if output_path is None:
        output_path = str(LABELING_DIR)
    border_path = Path(border_masks_path)
    output_dir = Path(output_path)

    if not border_path.exists():
        print(f"Error: La carpeta {border_masks_path} no existe")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.tif', '*.tiff']
    image_files = []
    for ext in image_extensions:
        image_files.extend(border_path.glob(ext))
        image_files.extend(border_path.glob(ext.upper()))

    if not image_files:
        print(f"No se encontraron imágenes en: {border_masks_path}")
        return

    print(f"Se encontraron {len(image_files)} imágenes para procesar")
    print(f"Guardando resultados en: {output_path}")
    print("=" * 50)

    start_time = time.time()
    successful, failed = 0, 0

    for i, image_file in enumerate(image_files, 1):
        stem = image_file.stem
        suffix = image_file.suffix
        output_filename = f"{stem}_labeled{suffix}"
        output_file_path = output_dir / output_filename

        print(f"[{i}/{len(image_files)}] ", end="")
        if process_single_image(str(image_file), str(output_file_path),
                               spot_sigma, outline_sigma, min_size, closing_radius):
            successful += 1
        else:
            failed += 1

    end_time = time.time()
    print("=" * 50)
    print(f"Procesamiento completado en {end_time - start_time:.2f} segundos:")
    print(f"  Exitosos: {successful}")
    print(f"  Fallidos: {failed}")
    print(f"  Total: {len(image_files)}")
    print(f"  Velocidad: {len(image_files)/(end_time - start_time):.2f} imágenes/segundo")

if __name__ == "__main__":
    process_border_masks_folder()