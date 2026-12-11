"""Subsistema do teclado virtual swipe-to-type (`src.keyboard`).

Fornece a interface gráfica translúcida always-on-top em `PyQt6` (sem roubar o
foco da janela ativa do Windows) e o motor de decodificação de trajetórias
contínuas sobre o layout QWERTY apoiado nos dicionários em `data/dictionaries/`.
"""

from src.keyboard.overlay_ui import KeyboardOverlayWindow
from src.keyboard.swipe_decoder import SwipeDecoder

__all__ = ["KeyboardOverlayWindow", "SwipeDecoder"]
