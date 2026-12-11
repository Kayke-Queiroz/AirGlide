"""Captura de vídeo OpenCV e rastreamento de mão única via MediaPipe Hands.

Encapsula o ciclo de leitura da webcam (com espelhamento horizontal para
interação natural), execução do modelo `mp.solutions.hands.Hands` e conversão
em objetos estruturados `HandFrameData`.
"""

from __future__ import annotations

import ctypes
import os
import sys
from types import TracebackType

import cv2
import mediapipe as mp
import numpy as np

from src.vision.normalizer import HandFrameData, LandmarkNormalizer


def _ensure_ascii_mediapipe_path() -> None:
    """Converte o caminho base do MediaPipe para formato curto 8.3 ASCII no Windows.

    O carregador C++ nativo do MediaPipe (`ValidatedGraphConfig::Initialize`) falha
    com `FileNotFoundError` no Windows quando o `.venv` reside em diretórios com
    acentuação (como `Área de Trabalho`). Converter `solution_base.__file__` via
    `GetShortPathNameW` resolve o problema de forma transparente e portável.
    """
    if sys.platform != "win32":
        return

    from mediapipe.python import solution_base

    module_file = os.path.abspath(solution_base.__file__)
    if module_file.isascii():
        return

    buffer_len = max(len(module_file) + 64, 512)
    short_buf = ctypes.create_unicode_buffer(buffer_len)
    result = ctypes.windll.kernel32.GetShortPathNameW(module_file, short_buf, buffer_len)
    if result > 0 and short_buf.value.isascii():
        solution_base.__file__ = short_buf.value


class HandTracker:
    """Gerencia a captura espelhada da webcam e extração de landmarks da mão."""

    def __init__(
        self,
        camera_index: int = 0,
        frame_width: int = 960,
        frame_height: int = 540,
        *,
        static_image_mode: bool = False,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.7,
        draw_landmarks: bool = True,
    ) -> None:
        """Inicializa o pipeline MediaPipe Hands e parâmetros de captura.

        Args:
            camera_index: Índice do dispositivo de vídeo no OpenCV.
            frame_width: Largura solicitada à captura da webcam em pixels.
            frame_height: Altura solicitada à captura da webcam em pixels.
            static_image_mode: Modo de imagem estática do MediaPipe.
            max_num_hands: Número máximo de mãos rastreadas (padrão `1`).
            min_detection_confidence: Confiança mínima de detecção (padrão `0.7`).
            min_tracking_confidence: Confiança mínima de rastreamento (padrão `0.7`).
            draw_landmarks: Se `True`, desenha o esqueleto da mão no quadro de saída.
        """
        self.camera_index = camera_index
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.draw_landmarks = draw_landmarks

        self._cap: cv2.VideoCapture | None = None
        _ensure_ascii_mediapipe_path()
        self._mp_hands = mp.solutions.hands
        self._mp_drawing = mp.solutions.drawing_utils
        self._mp_styles = mp.solutions.drawing_styles
        self._hands = self._mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def start(self) -> None:
        """Abre o dispositivo de captura de vídeo caso ainda não esteja ativo.

        Raises:
            RuntimeError: Se a webcam não puder ser inicializada pelo OpenCV.
        """
        if self._cap is not None and self._cap.isOpened():
            return

        cap = cv2.VideoCapture(self.camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)

        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Não foi possível abrir a webcam de índice {self.camera_index}."
            )

        self._cap = cap

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        flip_horizontal: bool = False,
        annotate: bool | None = None,
    ) -> tuple[np.ndarray, HandFrameData | None]:
        """Processa um quadro BGR arbitrário e extrai `HandFrameData` se houver mão.

        Args:
            frame_bgr: Quadro de entrada no formato BGR (`uint8`).
            flip_horizontal: Se `True`, aplica `cv2.flip(frame_bgr, 1)` antes da inferência.
            annotate: Sobrescreve `self.draw_landmarks` para desenhar conexões no quadro.

        Returns:
            Tupla `(output_frame_bgr, hand_frame_data_or_none)`.
        """
        working_frame = cv2.flip(frame_bgr, 1) if flip_horizontal else frame_bgr
        height, width = working_frame.shape[:2]

        frame_rgb = cv2.cvtColor(working_frame, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        results = self._hands.process(frame_rgb)

        if not results.multi_hand_landmarks:
            return working_frame, None

        hand_landmarks = results.multi_hand_landmarks[0]
        handedness_label = "Right"
        if results.multi_handedness:
            handedness_label = results.multi_handedness[0].classification[0].label

        should_draw = self.draw_landmarks if annotate is None else annotate
        if should_draw:
            self._mp_drawing.draw_landmarks(
                working_frame,
                hand_landmarks,
                self._mp_hands.HAND_CONNECTIONS,
                self._mp_styles.get_default_hand_landmarks_style(),
                self._mp_styles.get_default_hand_connections_style(),
            )

        hand_data = LandmarkNormalizer.from_mediapipe(
            hand_landmarks=hand_landmarks,
            frame_width=width,
            frame_height=height,
            handedness=handedness_label,
        )
        return working_frame, hand_data

    def read(self) -> tuple[bool, np.ndarray | None, HandFrameData | None]:
        """Captura um quadro da webcam, aplica flip horizontal e executa o rastreamento.

        Returns:
            Tupla `(sucesso, quadro_espelhado_bgr, hand_frame_data_ou_none)`.
        """
        if self._cap is None:
            self.start()

        assert self._cap is not None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None, None

        processed_frame, hand_data = self.process_frame(
            frame,
            flip_horizontal=True,
            annotate=self.draw_landmarks,
        )
        return True, processed_frame, hand_data

    def release(self) -> None:
        """Libera a webcam e encerra os recursos nativos do MediaPipe Hands."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._hands is not None:
            self._hands.close()
            self._hands = None  # type: ignore[assignment]

    def __enter__(self) -> HandTracker:
        """Suporte a gerenciador de contexto (`with HandTracker(...) as tracker:`)."""
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Garante liberação segura da câmera e do MediaPipe ao sair do bloco `with`."""
        self.release()
