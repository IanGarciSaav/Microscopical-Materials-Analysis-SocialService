from pathlib import Path
from typing import Optional, List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import itertools
from skimage import measure, io, img_as_float

from src.config import (
    IMAGE_MEASUREMENTS_DIR,
    HISTOGRAMS_DIR,
    SCATTERS_DIR,
    ensure_directory_exists,
)


def compute_measurements(labels: np.ndarray, original_gray: np.ndarray, pixels_to_um: float = 1.0, image_name: Optional[str] = None) -> pd.DataFrame:
    """
    Calcula estadísticas de las regiones segmentadas y retorna un DataFrame.
    Si se provee image_name, agrega la columna 'Image'.
    """
    propList = [
        'Area',
        'equivalent_diameter',
        'orientation',
        'MajorAxisLength',
        'MinorAxisLength',
        'Perimeter',
        'MinIntensity',
        'MeanIntensity',
        'MaxIntensity'
    ]

    regions = measure.regionprops(labels, intensity_image=original_gray)

    data: List[dict] = []
    for region_props in regions:
        row = {'Label': region_props.label}
        for prop in propList:
            if prop == 'Area':
                to_print = region_props[prop] * pixels_to_um**2
            elif prop == 'orientation':
                to_print = region_props[prop] * 57.2958
            elif 'Intensity' not in prop:
                to_print = region_props[prop] * pixels_to_um
            else:
                to_print = region_props[prop]
            row[prop] = to_print
        if image_name is not None:
            row['Image'] = image_name
        data.append(row)

    stats_df = pd.DataFrame(data)
    return stats_df


def save_measurement_outputs(stats_df: pd.DataFrame) -> None:
    """
    Guarda CSV combinado y genera histogramas y gráficos de dispersión
    para todas las mediciones en stats_df.
    """
    # No guardar CSV combinado; solo plots globales

    propList = [
        'Area',
        'equivalent_diameter',
        'orientation',
        'MajorAxisLength',
        'MinorAxisLength',
        'Perimeter',
        'MinIntensity',
        'MeanIntensity',
        'MaxIntensity'
    ]

    ensure_directory_exists(HISTOGRAMS_DIR)
    print("\nGenerando histogramas...")
    for prop in propList:
        if prop not in stats_df.columns:
            continue
        plt.figure(figsize=(10, 6))
        plt.hist(stats_df[prop].dropna(), bins=25, color='skyblue', edgecolor='black')
        plt.title(f'Histograma de {prop}')
        plt.xlabel(f'{prop} (µm o intensidad)')
        plt.ylabel('Frecuencia')
        plt.grid(axis='y', alpha=0.75)
        plt.savefig(HISTOGRAMS_DIR / f"histogram_{prop}.jpg")
        plt.close()

    ensure_directory_exists(SCATTERS_DIR)
    print("\nGenerando gráficos de dispersión...")
    for prop1, prop2 in itertools.combinations(propList, 2):
        if prop1 not in stats_df.columns or prop2 not in stats_df.columns:
            continue
        plt.figure(figsize=(10, 6))
        plt.scatter(stats_df[prop1], stats_df[prop2], alpha=0.6, color='blue')
        plt.title(f'{prop1} vs {prop2}')
        plt.xlabel(f'{prop1} (µm o intensidad)')
        plt.ylabel(f'{prop2} (µm o intensidad)')
        plt.grid(True)
        plt.savefig(SCATTERS_DIR / f"scatter_{prop1}_vs_{prop2}.jpg")
        plt.close()


def process_labeled_images_folder(pixels_to_um: float = 1.0, pattern: str = "*_labeled.jpg") -> pd.DataFrame:
    """
    Procesa imágenes etiquetadas (color) desde LABELING_DIR, calcula mediciones por imagen
    y guarda un CSV por imagen en IMAGE_MEASUREMENTS_DIR. También genera histogramas y
    dispersión globales combinando en memoria, sin generar CSV/XLSX combinados.
    """
    from src.config import LABELING_DIR, BORDER_MASKS_DIR  # import diferido

    labeling_dir = Path(LABELING_DIR)
    label_vis_paths = sorted(labeling_dir.glob(pattern))

    ensure_directory_exists(IMAGE_MEASUREMENTS_DIR)

    all_dfs: List[pd.DataFrame] = []
    for vis_path in label_vis_paths:
        name = vis_path.stem  # e.g., FT_..._canny_border_labeled
        base = name.replace("_labeled", "")

        # Cargar imagen de etiquetas visual (color o gris)
        vis_img = io.imread(str(vis_path))
        if vis_img is None:
            continue

        # Mask: cualquier pixel no negro (o >0 si es gris)
        if vis_img.ndim == 3:
            mask = np.any(vis_img > 0, axis=-1)
        else:
            mask = vis_img > 0

        # Etiquetado binario en 2D
        labels = measure.label(mask.astype(np.uint8), connectivity=2)

        # Cargar imagen de intensidades
        gray_path = Path(BORDER_MASKS_DIR) / f"{base}.jpg"
        if gray_path.exists():
            gray_img = io.imread(str(gray_path), as_gray=True)
            gray_float = img_as_float(gray_img)
        else:
            # Fallback: usar la máscara binaria como intensidades
            gray_float = mask.astype(float)

        df = compute_measurements(labels, gray_float, pixels_to_um=pixels_to_um, image_name=base)
        # Guardar CSV por imagen
        per_image_csv = IMAGE_MEASUREMENTS_DIR / f"{base}_measurements.csv"
        df.to_csv(per_image_csv, index=False)
        print(f"[OK] CSV guardado: {per_image_csv}")

        if not df.empty:
            all_dfs.append(df)

    if not all_dfs:
        print("[WARN] No se encontraron mediciones para las imágenes etiquetadas en labeling/.")
        return pd.DataFrame()

    combined_df = pd.concat(all_dfs, ignore_index=True)
    save_measurement_outputs(combined_df)
    return combined_df
