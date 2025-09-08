import itertools
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage import io, measure, color

from src.config import (
    LABELING_DIR,
    IMAGE_MEASUREMENTS_DIR,
    HISTOGRAMS_DIR,
    SCATTERS_DIR,
    ensure_directory_exists,
)


def _compute_region_properties(label_like_image: np.ndarray, pixels_to_um: float) -> pd.DataFrame:
    # Convertimos imagen RGB (etiquetas coloreadas) a escala de grises y luego a enteros
    grayscale = color.rgb2gray(label_like_image)
    labels_int = (grayscale * 255).astype(np.uint16)

    intensity_reference = grayscale

    properties_to_compute = [
        'Area',
        'equivalent_diameter',
        'orientation',
        'MajorAxisLength',
        'MinorAxisLength',
        'Perimeter',
        'MinIntensity',
        'MeanIntensity',
        'MaxIntensity',
    ]

    regions = measure.regionprops(labels_int, intensity_image=intensity_reference)

    rows: List[dict] = []
    for region in regions:
        row = {'Label': region.label}
        for prop in properties_to_compute:
            if prop == 'Area':
                value = region[prop] * (pixels_to_um ** 2)
            elif prop == 'orientation':
                value = region[prop] * 57.2958  # rad -> deg
            elif 'Intensity' not in prop:
                value = region[prop] * pixels_to_um
            else:
                value = region[prop]
            row[prop] = value
        rows.append(row)

    return pd.DataFrame(rows)


def _save_statistics_and_plots(image_name: str, stats_df: pd.DataFrame) -> None:
    ensure_directory_exists(IMAGE_MEASUREMENTS_DIR)
    ensure_directory_exists(HISTOGRAMS_DIR)
    ensure_directory_exists(SCATTERS_DIR)

    # CSV por imagen
    csv_path = Path(IMAGE_MEASUREMENTS_DIR) / f"{image_name}_measurements.csv"
    stats_df.to_csv(str(csv_path), index=False)

    # Subcarpetas por imagen para evitar sobreescritura
    hist_dir = Path(HISTOGRAMS_DIR) / image_name
    scat_dir = Path(SCATTERS_DIR) / image_name
    ensure_directory_exists(hist_dir)
    ensure_directory_exists(scat_dir)

    properties = [
        'Area',
        'equivalent_diameter',
        'orientation',
        'MajorAxisLength',
        'MinorAxisLength',
        'Perimeter',
        'MinIntensity',
        'MeanIntensity',
        'MaxIntensity',
    ]

    # Histogramas
    for prop in properties:
        if prop not in stats_df.columns:
            continue
        plt.figure(figsize=(10, 6))
        plt.hist(stats_df[prop], bins=25, color='skyblue', edgecolor='black')
        plt.title(f'{image_name} - Histograma de {prop}')
        plt.xlabel(f'{prop} (µm o intensidad)')
        plt.ylabel('Frecuencia')
        plt.grid(axis='y', alpha=0.75)
        out_path = hist_dir / f'{image_name}_histogram_{prop}.jpg'
        plt.savefig(str(out_path))
        plt.close()

    # Dispersión
    for prop1, prop2 in itertools.combinations(properties, 2):
        if prop1 not in stats_df.columns or prop2 not in stats_df.columns:
            continue
        plt.figure(figsize=(10, 6))
        plt.scatter(stats_df[prop1], stats_df[prop2], alpha=0.6, color='blue')
        plt.title(f'{image_name}: {prop1} vs {prop2}')
        plt.xlabel(f'{prop1} (µm o intensidad)')
        plt.ylabel(f'{prop2} (µm o intensidad)')
        plt.grid(True)
        out_path = scat_dir / f'{image_name}_scatter_{prop1}_vs_{prop2}.jpg'
        plt.savefig(str(out_path))
        plt.close()


def process_labeled_images_folder(pixels_to_um: float = 1.0, pattern: str = "*_labeled.jpg") -> None:
    """
    Procesa todas las imágenes etiquetadas en LABELING_DIR generando:
    - CSV de medidas por imagen en outputs/image_measurements
    - Histogramas por imagen en outputs/histograms/<nombre>
    - Gráficos de dispersión por imagen en outputs/scatters/<nombre>
    """
    input_dir = Path(LABELING_DIR)
    image_paths = sorted(input_dir.glob(pattern))

    if not image_paths:
        print(f"✗ No se encontraron imágenes en {input_dir} con patrón {pattern}")
        return

    print(f"\n=== Procesando {len(image_paths)} imágenes etiquetadas para estadísticas ===")
    for img_path in image_paths:
        try:
            img = io.imread(str(img_path))
            name = img_path.stem
            stats_df = _compute_region_properties(img, pixels_to_um)
            _save_statistics_and_plots(name, stats_df)
            print(f"✓ Estadísticas generadas para {name}")
        except Exception as e:
            print(f"✗ Error procesando {img_path.name}: {e}")

