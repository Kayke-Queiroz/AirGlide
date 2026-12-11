"""Subsistema de aprendizado dinâmico de gestos (`src.learning`).

Exporta `DynamicGestureManager` para coleta em tempo real, persistência CSV e
classificação incremental via `KNeighborsClassifier`.
"""

from src.learning.gesture_trainer import CSV_HEADER, DynamicGestureManager

__all__ = ["CSV_HEADER", "DynamicGestureManager"]
