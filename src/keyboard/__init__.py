"""Subsistema do teclado virtual Swipe-to-Type (`src.keyboard`).

Exporta o overlay gráfico sem roubo de foco `VirtualKeyboardOverlay`, o
decodificador DTW `SwipeDecoder` e utilitários geométricos do layout QWERTY.
"""

from src.keyboard.overlay_ui import VirtualKeyboardOverlay
from src.keyboard.swipe_decoder import (
    QWERTY_LAYOUT,
    QWERTY_ROWS,
    SwipeDecoder,
    normalize_word_to_keys,
    resample_path,
)

__all__ = [
    "QWERTY_LAYOUT",
    "QWERTY_ROWS",
    "SwipeDecoder",
    "VirtualKeyboardOverlay",
    "normalize_word_to_keys",
    "resample_path",
]
