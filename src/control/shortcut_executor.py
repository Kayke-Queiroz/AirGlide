"""Executor de atalhos de teclado e comandos customizáveis do sistema.

Interpreta eventos de gestos estáticos e dinâmicos com debounce temporal,
traduzindo-os em combinações de teclas (`pynput`) ou ações internas conforme
configurado em `config/bindings.json`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class ShortcutExecutor:
    """Despachante de comandos e atalhos vinculados a gestos reconhecidos."""

    def __init__(self, bindings_path: str | Path = "config/bindings.json") -> None:
        """Inicializa o executor carregando o perfil de mapeamento de gestos.

        Args:
            bindings_path: Caminho para o arquivo JSON de vínculo gesto -> ação.
        """
        self.bindings_path = Path(bindings_path)
        self.bindings: dict[str, Any] = {}

    def reload_bindings(self) -> None:
        """Recarrega dinamicamente as definições de `config/bindings.json`."""
        raise NotImplementedError("Carregamento dinâmico de bindings será implementado na etapa de controle.")

    def dispatch(self, gesture_label: str, is_dynamic: bool = False) -> bool:
        """Executa a ação associada ao rótulo do gesto reconhecido.

        Args:
            gesture_label: Nome do gesto classificado (ex.: 'OK', 'Clockwise').
            is_dynamic: Indica se o evento provém do classificador de trajetória.

        Returns:
            `True` se uma ação válida foi disparada, `False` caso contrário.
        """
        raise NotImplementedError("Despacho de atalhos do Windows será implementado na etapa de controle.")
