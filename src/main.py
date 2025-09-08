import glob
from pathlib import Path
import cv2
import sys
import time

# Añadir el directorio raíz del proyecto al path de Python
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# Importar las funciones de los otros módulos
from src.edges.cannyEdge import process_image_with_canny
from src.segmentation.semanticSegmentation import process_canny_for_border_mask
from src.segmentation.objectSegmentationVoronoiOtsu import process_labeled_images_folder
from src.labeling.voronoiOtsuLabeling import process_border_masks_folder
from src.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    CANNY_EDGES_DIR,
    BORDER_MASKS_DIR,
    LABELING_DIR,
    IMAGE_MEASUREMENTS_DIR,
    SCATTERS_DIR,
    HISTOGRAMS_DIR,
    ensure_directory_exists,
    verify_path,
    get_files_in_directory,
    RAW_DATA_PATHS
)

def main():

    """Función principal del procesamiento de imágenes."""
    print("\n=== Iniciando proceso de segmentación de imágenes ===")
    start_time = time.time()
    
    # Rutas de entrada y salida usando config.py
    ruta_imagenes_originales = RAW_DATA_PATHS['high_res']  # Usar la ruta correcta del diccionario
    ruta_canny_salida = CANNY_EDGES_DIR
    ruta_border_salida = BORDER_MASKS_DIR
    ruta_labeling_salida = LABELING_DIR

    # Verificar que las rutas existen
    print("\nVerificando rutas de entrada y salida...")
    if not verify_path(ruta_imagenes_originales):
        print(f"❌ Error: No se encontró el directorio de imágenes originales: {ruta_imagenes_originales}")
        print("Por favor, asegúrate de que las imágenes estén en el directorio correcto.")
        return False

    # Crear y limpiar directorios de salida
    print("\nPreparando directorios de salida...")
    for path in [ruta_canny_salida, ruta_border_salida, ruta_labeling_salida]:
        ensure_directory_exists(path)

    # Verificar que hay imágenes para procesar
    print("\nBuscando imágenes para procesar...")
    image_files = get_files_in_directory(ruta_imagenes_originales, "*.jpg")
    if not image_files:
        print("❌ Error: No se encontraron imágenes .jpg en el directorio de entrada")
        print(f"Directorio buscado: {ruta_imagenes_originales}")
        return False
    
    print(f"\nSe encontraron {len(image_files)} imágenes para procesar")

    # PASO 1: Procesar todas las imágenes con Canny Edge Detection
    print(f"\n=== PASO 1: Procesando todas las imágenes con Canny Edge Detection ===")
    canny_files = []
    
    for i, file_path in enumerate(image_files, 1):

        
        # name = Path(file_path).stem
        # print(f"\n--- Procesando imagen {i}/{len(image_files)}: {name} ---")
        
        # # Generar bordes Canny
        # canny_output_path = process_image_with_canny(file_path, ruta_canny_salida)
        
        # if canny_output_path is None:
        #     print(f"  🚫 No se pudo generar bordes Canny para {name}. Saltando...")
        #     continue
        
        # canny_files.append(canny_output_path)
        print("✅ Procesamiento de canny completado")
    
    print(f"\n✅ PASO 1 completado: {len(canny_files)} imágenes procesadas con Canny")

    # PASO 2: Procesar todas las imágenes Canny para generar máscaras de borde
    print(f"\n=== PASO 2: Procesando todas las imágenes Canny para generar máscaras de borde ===")
    border_files = []
    
    for i, canny_file_path in enumerate(canny_files, 1):
        # name = Path(canny_file_path).stem
        # print(f"\n--- Procesando imagen Canny {i}/{len(canny_files)}: {name} ---")
        
        # # Generar máscara con borde
        # border_output_path = process_canny_for_border_mask(canny_file_path, ruta_border_salida)
        
        # if border_output_path is None:
        #     print(f"  🚫 No se pudo generar máscara de borde para {name}. Saltando...")
        #     continue
        
        # border_files.append(border_output_path)
        print("✅ Procesamiento de máscara de borde completado")
    
    print(f"\n✅ PASO 2 completado: {len(border_files)} máscaras de borde generadas")

    # PASO 3: Procesar todas las máscaras de borde con Voronoi Otsu Labeling
    print(f"\n=== PASO 3: Procesando todas las máscaras de borde con Voronoi Otsu Labeling ===")
    
    try:
        # Procesar todas las imágenes de borderMasks
        process_border_masks_folder(
            spot_sigma=4,           # Separación de marcadores (granos medianos/grandes)
            min_size=500,           # Filtra ruido y objetos muy pequeños
            closing_radius=2,        # Une fragmentos internos en granos
            max_size=10000  # px; delimita el tamaño máximo de los granos
        )
        
        print("✅ Procesamiento de labeling completado")
        
        # PASO 4: Medición y gráficos sobre todas las imágenes etiquetadas en labeling/
        print(f"\n=== PASO 4: Generando estadísticas e informes para todas las imágenes etiquetadas ===")
        process_labeled_images_folder(pixels_to_um=1.0, pattern="*_labeled.jpg")
        print("✅ Estadísticas e informes generados")
        
    except Exception as e:
        print(f"❌ Error durante el proceso de labeling: {str(e)}")
        print("El proceso de labeling no se pudo completar.")
        return False

    # Resumen final
    end_time = time.time()
    processing_time = end_time - start_time
    
    print("\n" + "="*60)
    print("RESUMEN FINAL DEL PROCESAMIENTO")
    print("="*60)
    print(f"⏱️  Tiempo total de procesamiento: {processing_time:.2f} segundos")
    print(f"📁 Imágenes encontradas: {len(image_files)}")
    
    print("\n=== Proceso principal completado ===")
    
    return True

if __name__ == "__main__":
    try:
        success = main()
        if success:
            print("\n🎉 ¡Procesamiento completado exitosamente!")
            sys.exit(0)
        else:
            print("\n❌ El procesamiento no se completó correctamente.")
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n⚠️  Procesamiento interrumpido por el usuario.")
        sys.exit(1)
    except Exception as e:
        print(f"\n💥 Error inesperado: {str(e)}")
        sys.exit(1)
