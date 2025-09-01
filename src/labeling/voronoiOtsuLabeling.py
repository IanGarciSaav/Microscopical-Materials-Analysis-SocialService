"""
Object segmentation and analysis using voronoi otsu labeling 
implemented with scikit-image, opencv, numpy and scipy

This module provides equivalent functionality to pyclesperanto's voronoi_otsu_labeling
using standard Python libraries for image processing and analysis.
"""

import sys
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import warnings

import numpy as np
import cv2
from skimage import (
    io, exposure, img_as_ubyte, color, filters, morphology, 
    measure, segmentation, feature, transform, util
)
from skimage.color import rgb2gray
from scipy import ndimage, spatial
from scipy.spatial import Voronoi
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing_extensions import TypedDict

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

class ObjectStatistics(TypedDict):
    """Type definition for object statistics."""
    label: int
    area: int
    bbox_min_x: int
    bbox_min_y: int
    bbox_max_x: int
    bbox_max_y: int
    centroid_x: float
    centroid_y: float
    mean_intensity: float
    min_intensity: float
    max_intensity: float
    std_intensity: float
    pixel_count: int
    extension_ratio: float

def voronoi_otsu_labeling(image: np.ndarray, spot_sigma: float = 5, 
                         outline_sigma: float = 1) -> np.ndarray:
    """
    Implementación de voronoi otsu labeling usando scikit-image.
    
    Args:
        image: Imagen de entrada (grayscale)
        spot_sigma: Parámetro para detectar objetos cercanos
        outline_sigma: Parámetro para precisión del contorno
        
    Returns:
        Imagen etiquetada con objetos segmentados
    """
    # Paso 1: Detección de spots usando filtro gaussiano
    spot_detection = filters.gaussian(image, sigma=spot_sigma)
    
    # Paso 2: Umbralización Otsu para detectar objetos
    otsu_threshold = filters.threshold_otsu(spot_detection)
    binary_spots = spot_detection > otsu_threshold
    
    # Paso 3: Limpieza morfológica
    binary_spots = morphology.remove_small_objects(binary_spots, min_size=50)
    binary_spots = morphology.binary_closing(binary_spots, morphology.disk(3))
    
    # Paso 4: Detección de contornos usando outline_sigma
    outline_detection = filters.gaussian(image, sigma=outline_sigma)
    outline_threshold = filters.threshold_otsu(outline_detection)
    binary_outline = outline_detection > outline_threshold
    
    # Paso 5: Combinar spots y contornos
    combined = binary_spots & binary_outline
    
    # Paso 6: Etiquetado de componentes conectados
    labeled = measure.label(combined)
    
    # Paso 7: Watershed para separar objetos cercanos
    distance = ndimage.distance_transform_edt(combined)
    local_max = feature.peak_local_max(distance, min_distance=spot_sigma)
    local_max_mask = np.zeros_like(combined, dtype=bool)
    local_max_mask[tuple(local_max.T)] = True
    
    markers = measure.label(local_max_mask)
    watershed_labels = segmentation.watershed(-distance, markers, mask=combined)
    
    return watershed_labels

def exclude_labels_on_edges(labeled_image: np.ndarray) -> np.ndarray:
    """
    Elimina objetos que tocan los bordes de la imagen.
    
    Args:
        labeled_image: Imagen etiquetada
        
    Returns:
        Imagen etiquetada sin objetos en los bordes
    """
    # Encontrar etiquetas que tocan los bordes
    border_labels = set()
    
    # Bordes superior e inferior
    border_labels.update(np.unique(labeled_image[0, :]))
    border_labels.update(np.unique(labeled_image[-1, :]))
    
    # Bordes izquierdo y derecho
    border_labels.update(np.unique(labeled_image[:, 0]))
    border_labels.update(np.unique(labeled_image[:, -1]))
    
    # Remover el fondo (etiqueta 0)
    border_labels.discard(0)
    
    # Crear máscara para objetos en bordes
    mask = np.ones_like(labeled_image, dtype=bool)
    for label in border_labels:
        mask[labeled_image == label] = False
    
    # Aplicar máscara y re-etiquetar
    result = labeled_image.copy()
    result[~mask] = 0
    
    # Re-etiquetar para tener etiquetas consecutivas
    result = measure.label(result > 0)
    
    return result

def label_mean_intensity_map(image: np.ndarray, labeled_image: np.ndarray) -> np.ndarray:
    """Calcula el mapa de intensidad media por etiqueta."""
    return ndimage.mean(image, labeled_image, index=np.arange(1, labeled_image.max() + 1))

def minimum_intensity_map(image: np.ndarray, labeled_image: np.ndarray) -> np.ndarray:
    """Calcula el mapa de intensidad mínima por etiqueta."""
    return ndimage.minimum(image, labeled_image, index=np.arange(1, labeled_image.max() + 1))

def maximum_intensity_map(image: np.ndarray, labeled_image: np.ndarray) -> np.ndarray:
    """Calcula el mapa de intensidad máxima por etiqueta."""
    return ndimage.maximum(image, labeled_image, index=np.arange(1, labeled_image.max() + 1))

def standard_deviation_intensity_map(image: np.ndarray, labeled_image: np.ndarray) -> np.ndarray:
    """Calcula el mapa de desviación estándar de intensidad por etiqueta."""
    return ndimage.standard_deviation(image, labeled_image, index=np.arange(1, labeled_image.max() + 1))

def label_pixel_count_map(labeled_image: np.ndarray) -> np.ndarray:
    """Calcula el mapa de conteo de píxeles por etiqueta."""
    return ndimage.sum(np.ones_like(labeled_image), labeled_image, 
                      index=np.arange(1, labeled_image.max() + 1))

def extension_ratio_map(labeled_image: np.ndarray) -> np.ndarray:
    """Calcula el mapa de ratio de extensión por etiqueta."""
    regions = measure.regionprops(labeled_image)
    ratios = []
    
    for region in regions:
        if region.area > 0:
            # Ratio de extensión = área / (perímetro^2 / (4*pi))
            perimeter = region.perimeter
            if perimeter > 0:
                ratio = region.area / (perimeter**2 / (4 * np.pi))
            else:
                ratio = 1.0
        else:
            ratio = 0.0
        ratios.append(ratio)
    
    return np.array(ratios)

def touching_neighbor_count_map(labeled_image: np.ndarray) -> np.ndarray:
    """Calcula el mapa de conteo de vecinos tocándose por etiqueta."""
    regions = measure.regionprops(labeled_image)
    neighbor_counts = []
    
    for region in regions:
        # Encontrar vecinos tocándose
        neighbors = set()
        for coord in region.coords:
            y, x = coord
            for dy in [-1, 0, 1]:
                for dx in [-1, 0, 1]:
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = y + dy, x + dx
                    if (0 <= ny < labeled_image.shape[0] and 
                        0 <= nx < labeled_image.shape[1]):
                        neighbor_label = labeled_image[ny, nx]
                        if neighbor_label != 0 and neighbor_label != region.label:
                            neighbors.add(neighbor_label)
        neighbor_counts.append(len(neighbors))
    
    return np.array(neighbor_counts)

def proximal_neighbor_count_map(labeled_image: np.ndarray, max_distance: float = 70) -> np.ndarray:
    """Calcula el mapa de conteo de vecinos proximales por etiqueta."""
    regions = measure.regionprops(labeled_image)
    neighbor_counts = []
    
    # Obtener centroides de todas las regiones
    centroids = np.array([region.centroid for region in regions])
    
    if len(centroids) == 0:
        return np.array([])
    
    # Calcular matriz de distancias
    distances = spatial.distance_matrix(centroids, centroids)
    
    for i in range(len(regions)):
        # Contar vecinos dentro de max_distance
        count = np.sum((distances[i, :] <= max_distance) & (distances[i, :] > 0))
        neighbor_counts.append(count)
    
    return np.array(neighbor_counts)

def average_distance_of_n_closest_neighbors_map(labeled_image: np.ndarray, n: int = 3) -> np.ndarray:
    """Calcula el mapa de distancia promedio a los n vecinos más cercanos por etiqueta."""
    regions = measure.regionprops(labeled_image)
    avg_distances = []
    
    # Obtener centroides de todas las regiones
    centroids = np.array([region.centroid for region in regions])
    
    if len(centroids) == 0:
        return np.array([])
    
    # Calcular matriz de distancias
    distances = spatial.distance_matrix(centroids, centroids)
    
    for i in range(len(regions)):
        # Obtener las n distancias más pequeñas (excluyendo la distancia a sí mismo)
        row_distances = distances[i, :]
        row_distances = row_distances[row_distances > 0]  # Excluir distancia a sí mismo
        
        if len(row_distances) >= n:
            n_closest = np.partition(row_distances, n-1)[:n]
            avg_distance = np.mean(n_closest)
        else:
            avg_distance = np.mean(row_distances) if len(row_distances) > 0 else 0
        
        avg_distances.append(avg_distance)
    
    return np.array(avg_distances)

def extend_labeling_via_voronoi(labeled_image: np.ndarray) -> np.ndarray:
    """Extiende el etiquetado usando diagrama de Voronoi."""
    regions = measure.regionprops(labeled_image)
    
    if len(regions) == 0:
        return labeled_image
    
    # Obtener centroides
    centroids = np.array([region.centroid for region in regions])
    
    # Crear diagrama de Voronoi
    try:
        vor = Voronoi(centroids)
        
        # Crear imagen extendida
        extended = np.zeros_like(labeled_image)
        
        # Para cada punto en la imagen, encontrar la región de Voronoi más cercana
        y_coords, x_coords = np.meshgrid(np.arange(labeled_image.shape[0]), 
                                       np.arange(labeled_image.shape[1]), indexing='ij')
        
        for i, region in enumerate(regions):
            # Encontrar puntos más cercanos a este centroide
            distances = np.sqrt((y_coords - centroids[i][0])**2 + (x_coords - centroids[i][1])**2)
            extended[distances == np.min(distances)] = region.label
        
        return extended
        
    except Exception:
        # Si Voronoi falla, devolver la imagen original
        return labeled_image

def statistics_of_labelled_pixels(image: np.ndarray, labeled_image: np.ndarray) -> List[ObjectStatistics]:
    """Calcula estadísticas detalladas de los objetos etiquetados."""
    regions = measure.regionprops(labeled_image, intensity_image=image)
    statistics = []
    
    for region in regions:
        # Calcular intensidades
        intensities = image[region.coords[:, 0], region.coords[:, 1]]
        
        # Calcular ratio de extensión
        perimeter = region.perimeter
        if perimeter > 0:
            extension_ratio = region.area / (perimeter**2 / (4 * np.pi))
        else:
            extension_ratio = 1.0
        
        stat = ObjectStatistics(
            label=region.label,
            area=region.area,
            bbox_min_x=region.bbox[1],
            bbox_min_y=region.bbox[0],
            bbox_max_x=region.bbox[3],
            bbox_max_y=region.bbox[2],
            centroid_x=region.centroid[1],
            centroid_y=region.centroid[0],
            mean_intensity=float(np.mean(intensities)),
            min_intensity=float(np.min(intensities)),
            max_intensity=float(np.max(intensities)),
            std_intensity=float(np.std(intensities)),
            pixel_count=region.area,
            extension_ratio=extension_ratio
        )
        statistics.append(stat)
    
    return statistics

def process_voronoi_otsu_labeling(input_image_path: str, output_dir: str, 
                                 spot_sigma: float = 5, outline_sigma: float = 1,
                                 save_results: bool = True, show_plots: bool = False) -> Optional[Dict]:
    """
    Procesa una imagen usando voronoi otsu labeling para segmentación de objetos.
    
    Args:
        input_image_path (str): Ruta a la imagen de entrada
        output_dir (str): Directorio donde guardar los resultados
        spot_sigma (float): Parámetro para detectar objetos cercanos
        outline_sigma (float): Parámetro para precisión del contorno
        save_results (bool): Si guardar los resultados en disco
        show_plots (bool): Si mostrar las visualizaciones
        
    Returns:
        dict: Diccionario con estadísticas y resultados del procesamiento
    """
    
    print(f"Procesando imagen: {input_image_path}")
    
    # Crear directorio de salida si no existe
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Leer la imagen de entrada
    img = io.imread(input_image_path)
    print(f"Dimensiones de la imagen: {img.shape}")
    
    # Convertir a escala de grises si es RGB
    if len(img.shape) == 3 and img.shape[2] == 3:
        DAPI = rgb2gray(img)
    else:
        DAPI = img
    print(f"Tipo de datos: {DAPI.dtype}")
    
    # Normalizar y convertir a 8 bits
    DAPI_8bit = img_as_ubyte(exposure.rescale_intensity(DAPI))
    
    if show_plots:
        plt.figure(figsize=(10, 8))
        plt.imshow(DAPI_8bit, cmap='gray')
        plt.title('Imagen original (8-bit)')
        plt.show()
    
    # Aplicar voronoi otsu labeling
    print("Aplicando voronoi otsu labeling...")
    segmented = voronoi_otsu_labeling(DAPI_8bit, spot_sigma=spot_sigma, 
                                     outline_sigma=outline_sigma)
    
    if show_plots:
        plt.figure(figsize=(10, 8))
        plt.imshow(segmented, cmap='nipy_spectral')
        plt.title('Imagen segmentada')
        plt.colorbar()
        plt.show()
    
    # Remover objetos que tocan los bordes
    segmented_excl_edges = exclude_labels_on_edges(segmented)
    
    if show_plots:
        plt.figure(figsize=(10, 8))
        plt.imshow(segmented_excl_edges, cmap='nipy_spectral')
        plt.title('Imagen segmentada sin objetos en bordes')
        plt.colorbar()
        plt.show()
    
    # Contar objetos detectados
    num_objects = segmented_excl_edges.max()
    print(f"Total de objetos detectados: {num_objects}")
    
    # Guardar imagen segmentada
    if save_results:
        output_filename = Path(input_image_path).stem + "_labeled.tif"
        output_filepath = output_path / output_filename
        io.imsave(str(output_filepath), segmented_excl_edges.astype(np.uint16))
        print(f"Imagen segmentada guardada en: {output_filepath}")
    
    # Generar mapas de características
    print("Generando mapas de características...")
    
    # Mapa de conteo de píxeles
    pixel_count_map = label_pixel_count_map(segmented_excl_edges)
    
    # Mapa de ratio de extensión
    extension_ratio_map_result = extension_ratio_map(segmented_excl_edges)
    
    # Mapas de intensidad
    mean_intensity_map = label_mean_intensity_map(DAPI_8bit, segmented_excl_edges)
    minimum_intensity_map = minimum_intensity_map(DAPI_8bit, segmented_excl_edges)
    maximum_intensity_map = maximum_intensity_map(DAPI_8bit, segmented_excl_edges)
    stddev_intensity_map = standard_deviation_intensity_map(DAPI_8bit, segmented_excl_edges)
    
    # Mapas de vecinos
    enlarged_labels = extend_labeling_via_voronoi(segmented_excl_edges)
    touching_neighbor_count_map = touching_neighbor_count_map(enlarged_labels)
    proximal_neighbor_count_map = proximal_neighbor_count_map(segmented_excl_edges, max_distance=70)
    
    # Mapa de distancia a vecinos
    n_nearest_neighbor_distance_map = average_distance_of_n_closest_neighbors_map(segmented_excl_edges, n=3)
    
    # Extraer estadísticas
    print("Extrayendo estadísticas...")
    statistics = statistics_of_labelled_pixels(DAPI_8bit, segmented_excl_edges)
    stats_table = pd.DataFrame(statistics)
    
    # Guardar estadísticas
    if save_results:
        stats_filename = Path(input_image_path).stem + "_statistics.csv"
        stats_filepath = output_path / stats_filename
        stats_table.to_csv(str(stats_filepath), index=False)
        print(f"Estadísticas guardadas en: {stats_filepath}")
    
    # Crear imagen con bounding boxes
    my_image = np.uint8(DAPI_8bit)
    if len(img.shape) == 3:
        my_image = cv2.cvtColor(my_image, cv2.COLOR_GRAY2BGR)
    
    for _, row in stats_table.iterrows():
        x_min, y_min = int(row['bbox_min_x']), int(row['bbox_min_y'])
        x_max, y_max = int(row['bbox_max_x']), int(row['bbox_max_y'])
        cv2.rectangle(my_image, (x_min, y_min), (x_max, y_max), (255, 255, 255), 2)
    
    # Guardar imagen con bounding boxes
    if save_results:
        bbox_filename = Path(input_image_path).stem + "_bounding_boxes.jpg"
        bbox_filepath = output_path / bbox_filename
        cv2.imwrite(str(bbox_filepath), my_image)
        print(f"Imagen con bounding boxes guardada en: {bbox_filepath}")
    
    # Preparar resultados
    results = {
        'num_objects': num_objects,
        'statistics': stats_table,
        'segmented_image': segmented_excl_edges,
        'original_image': DAPI_8bit,
        'output_directory': str(output_path)
    }
    
    print(f"Procesamiento completado para: {Path(input_image_path).name}")
    return results

def process_batch_labeling(input_directory: str, output_directory: str, 
                          spot_sigma: float = 5, outline_sigma: float = 1,
                          save_results: bool = True, show_plots: bool = False) -> List[Optional[Dict]]:
    """
    Procesa un lote de imágenes usando voronoi otsu labeling.
    
    Args:
        input_directory (str): Directorio con las imágenes de entrada
        output_directory (str): Directorio donde guardar los resultados
        spot_sigma (float): Parámetro para detectar objetos cercanos
        outline_sigma (float): Parámetro para precisión del contorno
        save_results (bool): Si guardar los resultados en disco
        show_plots (bool): Si mostrar las visualizaciones
        
    Returns:
        list: Lista de resultados para cada imagen procesada
    """
    
    input_path = Path(input_directory)
    output_path = Path(output_directory)
    
    # Crear directorio de salida
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Buscar archivos de imagen
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.tif', '*.tiff']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(input_path.glob(ext))
        image_files.extend(input_path.glob(ext.upper()))
    
    if not image_files:
        print(f"No se encontraron imágenes en: {input_directory}")
        return []
    
    print(f"Se encontraron {len(image_files)} imágenes para procesar")
    
    results = []
    
    for image_file in image_files:
        try:
            result = process_voronoi_otsu_labeling(
                str(image_file), 
                str(output_path),
                spot_sigma=spot_sigma,
                outline_sigma=outline_sigma,
                save_results=save_results,
                show_plots=show_plots
            )
            results.append(result)
        except Exception as e:
            print(f"Error procesando {image_file}: {str(e)}")
            results.append(None)
    
    return results

# Código de ejemplo para ejecutar directamente
if __name__ == "__main__":
    print("python version is: ", sys.version)
    
    # Ejemplo de uso individual
    # result = process_voronoi_otsu_labeling('results/borderMasks/FT_500X_A_3_border.jpg', 'outputs/labeling')
    
    # Ejemplo de procesamiento por lotes
    # results = process_batch_labeling('data/processed/borderMasks', 'data/processed/labeling')
