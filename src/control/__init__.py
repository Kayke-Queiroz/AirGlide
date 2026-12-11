"""Subsistema de controle do sistema operacional (`src.control`).

Exporta o motor completo do cursor `CursorEngine`, seus tipos de estado e
telemetria (`CursorState`, `CursorFeedback`, `ROIConfig`) e o executor de
atalhos `ShortcutExecutor`.
"""

from src.control.cursor_engine import (
    CursorEngine,
    CursorFeedback,
    CursorState,
    ROIConfig,
    get_windows_screen_resolution,
)
from src.control.shortcut_executor import ShortcutExecutor

__all__ = [
    "CursorEngine",
    "CursorFeedback",
    "CursorState",
    "ROIConfig",
    "ShortcutExecutor",
    "get_windows_screen_resolution",
]
