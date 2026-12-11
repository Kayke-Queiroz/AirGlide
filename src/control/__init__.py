"""Subsistema de controle do sistema operacional (`src.control`).

Contém o motor de movimentação suavizada do cursor (com filtro OneEuro e
mapeamento de região ativa) e o executor desacoplado de atalhos e comandos
customizáveis do Windows definidos em `config/bindings.json`.
"""

from src.control.cursor_engine import CursorEngine
from src.control.shortcut_executor import ShortcutExecutor

__all__ = ["CursorEngine", "ShortcutExecutor"]
