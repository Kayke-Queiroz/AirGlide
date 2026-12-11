#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Ponto de entrada da Etapa 2 do TCC: Controle Total do Mouse no Windows por Gestos.

Integra `HandTracker` (`src.vision`) e `CursorEngine` (`src.control`), exibindo
uma janela de depuração em tempo real com:
- Retângulo da Região Ativa (ROI) definida em `config/calibration.json`;
- Estado operacional atual (`ATIVO`, `REPOUSO` ou `ARRASTANDO`) e ação disparada;
- Barra de progresso visual de 1.0 s para alternância Ativo/Repouso (punho fechado);
- Taxa de quadros por segundo (FPS);
- Encerramento limpo pelas teclas `q` ou `ESC`.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from src.control.cursor_engine import CursorEngine, CursorFeedback, CursorState, ROIConfig
from src.vision.tracker import HandTracker
from utils import CvFpsCalc

WINDOW_TITLE = "TCC Gesture OS - Controle do Cursor"

# Cores BGR para cada estado operacional
STATE_COLORS: dict[CursorState, tuple[int, int, int]] = {
    CursorState.ACTIVE: (80, 220, 100),     # Verde
    CursorState.IDLE: (90, 165, 235),       # Âmbar
    CursorState.DRAGGING: (255, 190, 50),   # Ciano/Azul claro
}


def parse_args() -> argparse.Namespace:
    """Analisa argumentos de linha de comando para execução e testes."""
    parser = argparse.ArgumentParser(
        description="Controle total do cursor no Windows por visão computacional."
    )
    parser.add_argument("--device", type=int, default=0, help="Índice da webcam (padrão: 0)")
    parser.add_argument("--width", type=int, default=960, help="Largura da captura (padrão: 960)")
    parser.add_argument("--height", type=int, default=540, help="Altura da captura (padrão: 540)")
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("config/calibration.json"),
        help="Caminho para o arquivo de calibração JSON",
    )
    return parser.parse_args()


def draw_debug_hud(
    frame: np.ndarray,
    roi: ROIConfig,
    feedback: CursorFeedback,
    fps: float,
) -> np.ndarray:
    """Desenha a ROI, âncora da palma, estado atual, barra de punho e FPS no quadro.

    Args:
        frame: Quadro BGR espelhado onde o HUD será renderizado.
        roi: Configuração normalizada da região ativa da câmera.
        feedback: Estado e telemetria retornados pelo `CursorEngine`.
        fps: Taxa atual de quadros por segundo.

    Returns:
        Quadro BGR anotado.
    """
    height, width = frame.shape[:2]
    theme_color = STATE_COLORS.get(feedback.state, (200, 200, 200))

    # 1. Retângulo da zona ativa (ROI)
    x1 = int(round(roi.x_min * width))
    y1 = int(round(roi.y_min * height))
    x2 = int(round(roi.x_max * width))
    y2 = int(round(roi.y_max * height))

    cv2.rectangle(frame, (x1, y1), (x2, y2), theme_color, 2)
    cv2.putText(
        frame,
        "ZONA ATIVA (ROI)",
        (x1 + 8, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        theme_color,
        2,
        cv2.LINE_AA,
    )

    # 2. Destaque visual no landmark 9 (centro/base da palma mapeado para o cursor)
    if feedback.anchor_px is not None:
        cv2.circle(frame, feedback.anchor_px, 9, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(frame, feedback.anchor_px, 7, theme_color, -1, cv2.LINE_AA)

    # 3. Painel superior com Estado Atual, Ação e FPS
    overlay = frame.copy()
    cv2.rectangle(overlay, (12, 12), (370, 102), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    cv2.putText(
        frame,
        f"ESTADO: {feedback.state.value}",
        (24, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        theme_color,
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (24, 76),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )

    if feedback.action_label:
        cv2.putText(
            frame,
            feedback.action_label,
            (155, 76),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (120, 240, 255),
            2,
            cv2.LINE_AA,
        )

    # 4. Feedback visual de progresso do punho fechado (1.0 s para alternar modo)
    if feedback.is_fist_detected and feedback.fist_hold_progress > 0.0:
        bar_x, bar_y, bar_w, bar_h = 12, 114, 358, 18
        filled_w = int(round(bar_w * min(max(feedback.fist_hold_progress, 0.0), 1.0)))

        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (30, 30, 30), -1)
        cv2.rectangle(
            frame,
            (bar_x, bar_y),
            (bar_x + filled_w, bar_y + bar_h),
            (0, 215, 255),
            -1,
        )
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (220, 220, 220), 1)

    # Rodapé de instrução rápida
    cv2.putText(
        frame,
        "Punho 1s: Ativo/Repouso | Pinca Ind: Clique/Arraste | Med: Dir | Anelar: Scroll | [Q/ESC]: Sair",
        (14, height - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )

    return frame


def main() -> None:
    """Executa o loop principal de captura, inferência e controle do cursor."""
    args = parse_args()

    tracker = HandTracker(
        camera_index=args.device,
        frame_width=args.width,
        frame_height=args.height,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
        draw_landmarks=True,
    )
    cursor_engine = CursorEngine(calibration_path=args.calibration)
    fps_calc = CvFpsCalc(buffer_len=10)

    try:
        tracker.start()
        while True:
            fps = fps_calc.get()
            ok, frame, hand_data = tracker.read()
            if not ok or frame is None:
                break

            feedback = cursor_engine.update(hand_data, timestamp=time.perf_counter())
            debug_frame = draw_debug_hud(frame, cursor_engine.roi, feedback, fps)

            cv2.imshow(WINDOW_TITLE, debug_frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
    finally:
        cursor_engine.release_all()
        tracker.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
