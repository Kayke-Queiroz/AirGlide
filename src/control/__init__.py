"""Subsistema de controle do sistema operacional (`src.control`).

Exporta o motor de cursor `CursorEngine`, seus tipos de estado e telemetria, e
o executor de atalhos/comandos customizáveis `ActionRunner`.
"""

from src.control.action_runner import ActionRunner, TriggeredAction
from src.control.cursor_engine import (
    CursorEngine,
    CursorFeedback,
    CursorState,
    ROIConfig,
    get_windows_screen_resolution,
)

__all__ = [
    "ActionRunner",
    "CursorEngine",
    "CursorFeedback",
    "CursorState",
    "ROIConfig",
    "TriggeredAction",
    "get_windows_screen_resolution",
]
