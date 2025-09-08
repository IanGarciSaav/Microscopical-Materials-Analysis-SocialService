# Microscopical Materials Analysis

Análisis de imágenes microscópicas para segmentación, etiquetado y mediciones de objetos. El flujo procesa imágenes de entrada, detecta bordes, genera máscaras de borde, etiqueta regiones y calcula métricas morfológicas; luego exporta mediciones y figuras de apoyo.

## Estructura del proyecto

```
data/
  raw/                  # Imágenes originales de entrada
  processed/
    borderMasks/        # Máscaras de borde (derivadas del Canny/segmentación)
    canny_edges/        # Bordes detectados (imágenes binarias/visualizaciones)
    labeling/           # Etiquetados/segmentaciones intermedias

src/
  edges/                # Detección de bordes (Canny) → cannyEdge.py
  labeling/             # Etiquetado y análisis (Voronoi + Otsu) → voronoiOtsuLabeling.py
  segmentation/         # Segmentación semántica → semanticSegmentation.py
  measurementes/        # Cálculo de mediciones → measurements.py
  config.py             # Rutas y parámetros del pipeline
  main.py               # Punto de entrada del pipeline

outputs/
  image_measurements/   # CSVs con mediciones por imagen
  histograms/           # Histogramas (jpg) de variables medidas
  scatters/             # Gráficos de dispersión (jpg)
```

## Componentes principales (`src/`)

- `main.py`: Orquesta el pipeline completo. Llama a:
  - `edges/cannyEdge.py` (Canny) para detección de bordes.
  - `segmentation/semanticSegmentation.py` para derivar máscaras de borde utilizables.
  - `labeling/voronoiOtsuLabeling.py` para etiquetar y preparar regiones de interés.
  - `measurementes/measurements.py` para computar y exportar mediciones.
- `config.py`: Define rutas base (carpetas de `data/processed`, `outputs/`, etc.) y ciertos parámetros. Es el archivo a editar para ajustar entradas/salidas por defecto.
- `edges/cannyEdge.py`: Implementa Canny y pre/postprocesado (p. ej. filtros gaussianos, dilatación binaria) para obtener bordes robustos.
- `segmentation/semanticSegmentation.py`: Usa los bordes para construir máscaras de borde consistentes que alimentan el etiquetado.
- `labeling/voronoiOtsuLabeling.py`: Etiquetado de objetos con estrategias tipo Voronoi + Otsu. Puede paralelizar con `ProcessPoolExecutor`.
- `measurementes/measurements.py`: Extrae features morfológicas e intensidad con `skimage.measure.regionprops_table` y exporta CSVs; también genera histogramas y dispersogramas.

## Entradas y salidas

### Entradas (`data/`)
- `data/raw/`: Coloca aquí tus imágenes originales (por ejemplo, `*.jpg`, `*.png`, `*.tif`).
- `data/processed/`: El pipeline genera artefactos intermedios (p. ej., `canny_edges/`, `borderMasks/`, `labeling/`). Puedes borrar y regenerar cuando cambies parámetros.

### Salidas (`outputs/`)
- `outputs/image_measurements/`: CSV por imagen con columnas como `Area`, `Perimeter`, `MajorAxisLength`, `MinorAxisLength`, `orientation`, `equivalent_diameter`, `MeanIntensity`, etc.
- `outputs/histograms/`: Histogramas `.jpg` por variable medida (nombres como `histogram_Area.jpg`, `histogram_Perimeter.jpg`, ...).
- `outputs/scatters/`: Dispersogramas `.jpg` de combinaciones relevantes (por ejemplo, `equivalent_diameter` vs `MajorAxisLength`, `orientation` vs `MajorAxisLength`).

## Requisitos

- Python 3.10.10 (recomendado)
- Dependencias en `requirements.txt`. Instalar con:

```
pip install -r requirements.txt
```

Paquetes clave utilizados: `numpy`, `pandas`, `matplotlib`, `scikit-image`, `opencv-python`, `Pillow`, `scipy`.

## Configuración

Edita `src/config.py` para ajustar:

- Rutas de entrada/salida: carpetas dentro de `data/processed/` y `outputs/`.
- Parámetros de procesamiento (cuando estén expuestos): umbrales, tamaños de kernel, opciones de guardado.

El proyecto asume las rutas relativas mostradas arriba. Si mueves carpetas, actualiza las constantes exportadas en `config.py`.

## Ejecución

1. Coloca tus imágenes en `data/raw/`.
2. Ajusta rutas y parámetros en `src/config.py` si es necesario.
3. Ejecuta el pipeline:

```
python src/main.py
```

Según la configuración, se generarán artefactos intermedios en `data/processed/` y resultados finales en `outputs/`.

## Flujo de procesamiento (alto nivel)

```
config.py (configuración de rutas y parámetros)
    ↓
main.py (punto de entrada y orquestación)
    ↓
edges/cannyEdge.py (detección de bordes)
    ↓
segmentation/semanticSegmentation.py (máscaras de borde)
    ↓
labeling/voronoiOtsuLabeling.py (etiquetado de regiones)
    ↓
measurementes/measurements.py (mediciones + figuras)
    ↓
outputs/ (CSVs + histogramas + scatters)
```

## Notas

- Si necesitas descriptores adicionales (p. ej., SIFT/SURF) instala `opencv-contrib-python` y adapta la etapa de bordes/segmentación.
- Los gráficos e histogramas se vuelven a generar al recalcular mediciones; elimina archivos antiguos si cambias los parámetros para evitar confusiones.