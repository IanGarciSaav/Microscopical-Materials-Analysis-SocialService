"""
Módulo de labeling para análisis de materiales microscópicos.

Este módulo contiene funciones para la segmentación y etiquetado de objetos
en imágenes microscópicas usando técnicas avanzadas como voronoi otsu labeling.
"""

from .voronoiOtsuLabeling import process_border_masks_folder

__all__ = ['process_border_masks_folder']
