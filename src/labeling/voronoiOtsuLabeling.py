"""
Optimized voronoi otsu labeling for image segmentation and coloring
Uses OpenCV for speed without multiprocessing
Takes images from borderMasks folder, segments them with colored labels, and saves them back
"""

import os
from pathlib import Path
import numpy as np
import cv2
import time

def voronoi_otsu_labeling_optimized(image: np.ndarray, spot_sigma: float = 5, 
                                   outline_sigma: float = 1, min_size: int = 50,
                                   closing_radius: int = 3) -> np.ndarray:
    """
    Segmenta la imagen usando voronoi otsu labeling optimizado con OpenCV.
    """
    # Asegurar que la imagen esté en el formato correcto
    if image.dtype != np.uint8:
        image = cv2.convertScaleAbs(image)
    
    # Paso 1: Detección de spots usando filtro gaussiano (OpenCV es más rápido)
    spot_sigma_int = max(1, int(spot_sigma))
    spot_detection = cv2.GaussianBlur(image, (spot_sigma_int*2+1, spot_sigma_int*2+1), spot_sigma)
    
    # Paso 2: Umbralización Otsu (OpenCV es más rápido)
    _, binary_spots = cv2.threshold(spot_detection, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary_spots = binary_spots > 0
    
    # Paso 3: Limpieza morfológica optimizada
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary_spots = cv2.morphologyEx(binary_spots.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    
    # Remover objetos pequeños manualmente (más rápido que scikit-image)
    num_labels, labels = cv2.connectedComponents(binary_spots)
    for i in range(1, num_labels):
        if np.sum(labels == i) < min_size:
            binary_spots[labels == i] = 0
    
    # Paso 4: Detección de contornos (OpenCV)
    outline_sigma_int = max(1, int(outline_sigma))
    outline_detection = cv2.GaussianBlur(image, (outline_sigma_int*2+1, outline_sigma_int*2+1), outline_sigma)
    _, binary_outline = cv2.threshold(outline_detection, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary_outline = binary_outline > 0
    
    # Paso 5: Combinar spots y contornos
    combined = binary_spots & binary_outline
    
    # Paso 6: Etiquetado de componentes conectados (OpenCV es más rápido)
    num_labels, labeled = cv2.connectedComponents(combined.astype(np.uint8))
    
    # Watershed simplificado y optimizado
    if num_labels > 1:
        # Calcular transformada de distancia
        dist_transform = cv2.distanceTransform(combined.astype(np.uint8), cv2.DIST_L2, 5)
        
        # Encontrar máximos locales de manera más eficiente
        kernel_size = max(3, int(spot_sigma))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        local_max = cv2.dilate(dist_transform, kernel)
        local_max_mask = (dist_transform == local_max) & (dist_transform > 0.1 * dist_transform.max())
        
        # Crear marcadores para watershed
        _, markers = cv2.connectedComponents(local_max_mask.astype(np.uint8))
        
        # Watershed optimizado
        markers = markers.astype(np.int32)
        cv2.watershed(cv2.cvtColor(combined.astype(np.uint8), cv2.COLOR_GRAY2BGR), markers)
        
        # Limpiar marcadores de watershed
        labeled = np.where(markers == -1, 0, markers)
    else:
        labeled = np.zeros_like(combined, dtype=np.int32)
    
    return labeled

def exclude_labels_on_edges_optimized(labeled_image: np.ndarray) -> np.ndarray:
    """
    Elimina objetos que tocan los bordes de la imagen (optimizado).
    """
    # Vectorizar la detección de bordes (más rápido)
    border_labels = np.unique(np.concatenate([
        labeled_image[0, :], labeled_image[-1, :],
        labeled_image[:, 0], labeled_image[:, -1]
    ]))
    
    # Remover el fondo (etiqueta 0)
    border_labels = border_labels[border_labels != 0]
    
    # Crear máscara usando vectorización
    mask = np.ones_like(labeled_image, dtype=bool)
    for label in border_labels:
        mask &= (labeled_image != label)
    
    # Aplicar máscara y re-etiquetar
    result = labeled_image.copy()
    result[~mask] = 0
    
    # Re-etiquetar usando OpenCV
    num_labels, result = cv2.connectedComponents((result > 0).astype(np.uint8))
    
    return result

def create_colored_labels_optimized(labeled_image: np.ndarray) -> np.ndarray:
    """
    Crea una imagen coloreada a partir de la imagen etiquetada (optimizado).
    """
    max_label = labeled_image.max()
    
    if max_label == 0:
        return np.zeros((*labeled_image.shape, 3), dtype=np.uint8)
    
    # Crear paleta de colores pre-calculada
    colors = np.array([
        [255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], [255, 0, 255],
        [0, 255, 255], [128, 0, 0], [0, 128, 0], [0, 0, 128], [128, 128, 0],
        [128, 0, 128], [0, 128, 128], [64, 0, 0], [0, 64, 0], [0, 0, 64],
        [64, 64, 0], [64, 0, 64], [0, 64, 64], [192, 0, 0], [0, 192, 0]
    ], dtype=np.uint8)
    
    # Crear imagen coloreada usando LUT (Look-Up Table)
    colored_image = np.zeros((*labeled_image.shape, 3), dtype=np.uint8)
    
    # Usar vectorización para colorear
    for label in range(1, min(max_label + 1, len(colors) + 1)):
        mask = labeled_image == label
        color_idx = (label - 1) % len(colors)
        colored_image[mask] = colors[color_idx]
    
    # Para etiquetas adicionales, generar colores dinámicamente
    if max_label > len(colors):
        for label in range(len(colors) + 1, max_label + 1):
            mask = labeled_image == label
            # Generar color pseudo-aleatorio pero consistente
            hue = (label * 137.5) % 360  # Número áureo para distribución uniforme
            hsv = np.array([[[hue, 255, 255]]], dtype=np.uint8)
            rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
            colored_image[mask] = rgb
    
    return colored_image

def process_single_image(input_image_path: str, output_image_path: str,
                        spot_sigma: float = 5, outline_sigma: float = 1,
                        min_size: int = 50, closing_radius: int = 3) -> bool:
    """
    Procesa una sola imagen: segmenta, colorea y guarda (optimizado).
    """
    try:
        print(f"Procesando: {Path(input_image_path).name}")
        
        # Leer la imagen
        img = cv2.imread(input_image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"Error: No se pudo cargar la imagen {input_image_path}")
            return False
        
        # Manejar imágenes con valores 127 y 255 (de borderMasks)
        if img.max() == 255 and 127 in np.unique(img):
            print("  Convirtiendo imagen con bordes a binaria...")
            binary_mask = (img == 255).astype(np.uint8) * 255
            img = binary_mask
        
        # Asegurar formato correcto
        if img.dtype != np.uint8:
            img = cv2.convertScaleAbs(img)
        
        # Aplicar segmentación optimizada
        print("  Aplicando segmentación voronoi otsu...")
        segmented = voronoi_otsu_labeling_optimized(
            img, spot_sigma=spot_sigma, 
            outline_sigma=outline_sigma,
            min_size=min_size, closing_radius=closing_radius
        )
        
        # Remover objetos en bordes
        segmented_clean = exclude_labels_on_edges_optimized(segmented)
        
        # Contar objetos
        num_objects = segmented_clean.max()
        print(f"  Objetos detectados: {num_objects}")
        
        # Crear imagen coloreada
        print("  Coloreando etiquetas...")
        colored_image = create_colored_labels_optimized(segmented_clean)
        
        # Guardar imagen coloreada
        success = cv2.imwrite(output_image_path, colored_image)
        if success:
            print(f"  Guardado en: {Path(output_image_path).name}")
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
    """
    Procesa todas las imágenes en la carpeta borderMasks (optimizado sin paralelización).
    """
    # Importar config aquí para evitar dependencias circulares
    from src.config import BORDER_MASKS_DIR, LABELING_DIR
    
    # Usar rutas por defecto del config si no se proporcionan
    if border_masks_path is None:
        border_masks_path = str(BORDER_MASKS_DIR)
    if output_path is None:
        output_path = str(LABELING_DIR)
    border_path = Path(border_masks_path)
    output_dir = Path(output_path)
    
    if not border_path.exists():
        print(f"Error: La carpeta {border_masks_path} no existe")
        return
    
    # Crear carpeta de salida si no existe
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Buscar archivos de imagen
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
    
    # Procesar imágenes secuencialmente pero optimizado
    start_time = time.time()
    successful = 0
    failed = 0
    
    for i, image_file in enumerate(image_files, 1):
        # Crear nombre de salida: agregar "_labeled" antes de la extensión
        stem = image_file.stem
        suffix = image_file.suffix
        output_filename = f"{stem}_labeled{suffix}"
        output_file_path = output_dir / output_filename
        
        print(f"[{i}/{len(image_files)}] ", end="")
        
        # Procesar imagen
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
    # Procesar todas las imágenes en borderMasks usando rutas por defecto del config
    process_border_masks_folder()