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
from src.segmentation.semanticSegmentation import generate_border
from src.labeling.voronoiOtsuLabeling import process_batch_labeling
from src.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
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
    ruta_canny_salida = PROCESSED_DATA_DIR / 'canny_edges'
    ruta_border_salida = PROCESSED_DATA_DIR / 'borderMasks'
    ruta_labeling_salida = PROCESSED_DATA_DIR / 'labeling'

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

    # Contadores para estadísticas
    processed_images = 0
    successful_canny = 0
    successful_border = 0
    successful_labeling = 0

    # Procesar cada imagen
    for i, file_path in enumerate(image_files, 1):
        name = Path(file_path).stem
        print(f"\n--- Procesando imagen {i}/{len(image_files)}: {name} ---")

        # Paso 1: Generar bordes Canny
        print("  Generando bordes Canny...")
        canny_output_path = process_image_with_canny(file_path, ruta_canny_salida)
        
        if canny_output_path is None:
            print(f"  🚫 No se pudo generar bordes Canny para {name}. Saltando máscara de borde.")
            continue
        
        successful_canny += 1
        
        # Cargar la imagen Canny generada para pasarla a generate_border
        print("  Cargando imagen Canny para procesamiento...")
        img_canny = cv2.imread(str(canny_output_path), cv2.IMREAD_GRAYSCALE)
        if img_canny is None:
            print(f"  🚫 Error al cargar la imagen Canny guardada: {canny_output_path}. Saltando máscara de borde.")
            continue

        # Asegurarse de que la imagen Canny sea binaria para generate_border
        print("  Aplicando umbral binario...")
        _, binary_canny_for_border = cv2.threshold(img_canny, 127, 255, cv2.THRESH_BINARY) 

        # Paso 2: Generar máscara con borde a partir de los bordes Canny
        print("  Generando máscara con borde...")
        try:
            border_mask = generate_border(binary_canny_for_border, border_size=5, n_erosions=1)

            # Guardar la máscara con borde
            border_output_file_path = ruta_border_salida / f"{name}_border.jpg"
            cv2.imwrite(str(border_output_file_path), border_mask)
            print(f"    ✅ Máscara con borde guardada en: {border_output_file_path}")
            successful_border += 1
            
        except Exception as e:
            print(f"  🚫 Error generando máscara de borde: {str(e)}")
            continue

        processed_images += 1

    # Paso 3: Labeling - Procesar todas las imágenes de borderMasks
    print(f"\n=== Iniciando Paso 3: Labeling ===")
    print("Procesando todas las imágenes de borderMasks con voronoi otsu labeling...")
    
    try:
        # Procesar todas las imágenes de borderMasks
        labeling_results = process_batch_labeling(
            input_directory=str(ruta_border_salida),
            output_directory=str(ruta_labeling_salida),
            spot_sigma=5,
            outline_sigma=1,
            save_results=True,
            show_plots=False
        )
        
        # Contar resultados exitosos
        successful_results = [r for r in labeling_results if r is not None]
        failed_results = len(labeling_results) - len(successful_results)
        successful_labeling = len(successful_results)
        
        if successful_results:
            total_objects = sum(r['num_objects'] for r in successful_results if r and 'num_objects' in r)
            print(f"🔍 Total de objetos detectados en todas las imágenes: {total_objects}")
        
        print(f"✅ Procesamiento de labeling completado: {successful_labeling} exitosos, {failed_results} fallidos")
        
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
    print(f"🔄 Imágenes procesadas: {processed_images}")
    print(f"✅ Bordes Canny exitosos: {successful_canny}")
    print(f"✅ Máscaras de borde exitosas: {successful_border}")
    print(f"✅ Labeling exitosos: {successful_labeling}")
    print(f"📊 Tasa de éxito general: {(successful_labeling/len(image_files)*100):.1f}%")
    
    if successful_labeling > 0:
        print(f"🎯 Objetos totales detectados: {total_objects}")
        print(f"📈 Promedio de objetos por imagen: {total_objects/successful_labeling:.1f}")
    
    print("\n=== Proceso principal completado ===")
    print("Revisa los resultados en las carpetas de processed_data.")
    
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
