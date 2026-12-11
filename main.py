#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Ponto de entrada das Etapas 2 e 3 do TCC: Controle do Cursor + Comandos Customizáveis.

Integra:
- `HandTracker` e `LandmarkNormalizer` (`src.vision`);
- `CursorEngine` (`src.control`) com `OneEuroFilter` e máquina de estados;
- `DynamicGestureManager` (`src.learning`) com classificação KNN em tempo real;
- `ActionRunner` (`src.control`) com confirmação de 6 frames e `cooldown`;
- Modo interativo de gravação (`tecla N`): pausa o cursor, coleta nome e atalho
  no terminal, exibe contagem regressiva de 3 s na câmera, grava 60 frames da
  mão em `data/gestures.csv`, retreina o KNN (`data/knn_model.joblib`) e
  atualiza `config/bindings.json` automaticamente.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.control.action_runner import ActionRunner
from src.control.cursor_engine import CursorEngine, CursorFeedback, CursorState, ROIConfig
from src.learning.gesture_trainer import DynamicGestureManager
from src.vision.tracker import HandTracker
from utils import CvFpsCalc

WINDOW_TITLE = "TCC Gesture OS - Cursor & Gestos Customizaveis"
RECORD_FRAMES_TARGET = 60
COUNTDOWN_SECONDS = 3.0

# Cores BGR para cada estado operacional do cursor
STATE_COLORS: dict[CursorState, tuple[int, int, int]] = {
    CursorState.ACTIVE: (80, 220, 100),     # Verde
    CursorState.IDLE: (90, 165, 235),       # Âmbar
    CursorState.DRAGGING: (255, 190, 50),   # Ciano/Azul claro
}


def parse_args() -> argparse.Namespace:
    """Analisa argumentos de linha de comando para execução e testes."""
    parser = argparse.ArgumentParser(
        description="Controle do cursor e aprendizado dinâmico de gestos no Windows."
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
    parser.add_argument(
        "--bindings",
        type=Path,
        default=Path("config/bindings.json"),
        help="Caminho para o arquivo de comandos/atalhos JSON",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/gestures.csv"),
        help="Caminho para o dataset CSV de gestos customizados",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("data/knn_model.joblib"),
        help="Caminho para o modelo KNN persistido",
    )
    return parser.parse_args()


def draw_debug_hud(
    frame: np.ndarray,
    roi: ROIConfig,
    feedback: CursorFeedback,
    fps: float,
    *,
    active_mode: str = "CURSOR",
    predicted_gesture: Optional[str] = None,
    streak_count: int = 0,
    required_streak: int = 6,
    last_command_banner: str = "",
) -> np.ndarray:
    """Renderiza ROI, estado, FPS, predição KNN e feedback visual na câmera."""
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

    # 2. Destaque visual no landmark 9 (âncora espacial da palma)
    if feedback.anchor_px is not None:
        cv2.circle(frame, feedback.anchor_px, 9, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(frame, feedback.anchor_px, 7, theme_color, -1, cv2.LINE_AA)

    # 3. Painel superior com Estado, Modo, FPS e Gestos KNN
    overlay = frame.copy()
    cv2.rectangle(overlay, (12, 12), (430, 136), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.68, frame, 0.32, 0, frame)

    cv2.putText(
        frame,
        f"ESTADO: {feedback.state.value} [{active_mode}]",
        (24, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        theme_color,
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (24, 74),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )

    status_right = last_command_banner or feedback.action_label
    if status_right:
        cv2.putText(
            frame,
            status_right,
            (145, 74),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (100, 240, 255),
            2,
            cv2.LINE_AA,
        )

    gesture_display = (
        f"GESTO KNN: {predicted_gesture} ({min(streak_count, required_streak)}/{required_streak})"
        if predicted_gesture
        else "GESTO KNN: ---"
    )
    cv2.putText(
        frame,
        gesture_display,
        (24, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (180, 255, 180) if predicted_gesture else (175, 175, 175),
        2 if predicted_gesture else 1,
        cv2.LINE_AA,
    )

    # 4. Barra de progresso do punho fechado (1.0 s para alternar Ativo/Repouso)
    if feedback.is_fist_detected and feedback.fist_hold_progress > 0.0:
        bar_x, bar_y, bar_w, bar_h = 12, 148, 418, 18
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

    # Rodapé de comandos
    cv2.putText(
        frame,
        "[N]: Novo Comando (60 frames) | Punho 1s: Ativo/Repouso | Pincas: Mouse | [Q/ESC]: Sair",
        (14, height - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )

    return frame


def _draw_centered_banner(
    frame: np.ndarray,
    title: str,
    subtitle: str,
    *,
    progress: Optional[float] = None,
    accent_bgr: tuple[int, int, int] = (0, 215, 255),
) -> np.ndarray:
    """Desenha um painel centralizado para contagem regressiva e gravação."""
    height, width = frame.shape[:2]
    overlay = frame.copy()
    box_x1, box_y1 = int(width * 0.12), int(height * 0.32)
    box_x2, box_y2 = int(width * 0.88), int(height * 0.68)

    cv2.rectangle(overlay, (box_x1, box_y1), (box_x2, box_y2), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.rectangle(frame, (box_x1, box_y1), (box_x2, box_y2), accent_bgr, 2)

    cv2.putText(
        frame,
        title,
        (box_x1 + 26, box_y1 + 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        accent_bgr,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        subtitle,
        (box_x1 + 26, box_y1 + 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (235, 235, 235),
        2,
        cv2.LINE_AA,
    )

    if progress is not None:
        bar_x1, bar_y1 = box_x1 + 26, box_y2 - 44
        bar_x2, bar_y2 = box_x2 - 26, box_y2 - 20
        clamped = min(max(progress, 0.0), 1.0)
        fill_x2 = bar_x1 + int(round((bar_x2 - bar_x1) * clamped))

        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (45, 45, 45), -1)
        cv2.rectangle(frame, (bar_x1, bar_y1), (fill_x2, bar_y2), accent_bgr, -1)
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (220, 220, 220), 1)

    return frame


def run_interactive_recording(
    last_frame: np.ndarray,
    tracker: HandTracker,
    cursor_engine: CursorEngine,
    gesture_manager: DynamicGestureManager,
    action_runner: ActionRunner,
) -> Optional[str]:
    """Executa o fluxo completo de cadastro de novo gesto e atalho (`tecla N`).

    1. Pausa o cursor com segurança e notifica na janela da câmera;
    2. Solicita no terminal o nome do gesto e o atalho desejado (ex.: `ctrl+c`);
    3. Exibe contagem regressiva visual de 3 segundos na janela do OpenCV;
    4. Captura 60 frames válidos da mão;
    5. Persiste no `data/gestures.csv`, retreina o KNN e atualiza `config/bindings.json`.

    Returns:
        Mensagem resumo do comando gravado, ou `None` se cancelado pelo usuário.
    """
    cursor_engine.release_all()
    action_runner.reset_streak()

    waiting_frame = _draw_centered_banner(
        last_frame.copy(),
        "MODO GRAVACAO - CURSOR PAUSADO",
        "Informe o nome do gesto e o atalho no terminal...",
    )
    cv2.imshow(WINDOW_TITLE, waiting_frame)
    cv2.waitKey(15)

    print("\n" + "=" * 62)
    print(" [NOVO COMANDO] Cadastro de Gesto Customizado (60 amostras)")
    print("=" * 62)

    try:
        raw_name = input("Nome do gesto (ex.: copiar_texto) [ENTER p/ cancelar]: ").strip()
    except EOFError:
        return None

    if not raw_name:
        print("[Cancelado] Retornando ao controle normal.")
        cursor_engine.reset_filters()
        return None

    gesture_label = "_".join(raw_name.split())

    while True:
        try:
            raw_shortcut = input(
                "Atalho desejado (ex.: ctrl+c, win+shift+s, volume_up, mode:KEYBOARD) "
                "[ENTER p/ cancelar]: "
            ).strip()
        except EOFError:
            return None

        if not raw_shortcut:
            print("[Cancelado] Retornando ao controle normal.")
            cursor_engine.reset_filters()
            return None

        try:
            ActionRunner.parse_shortcut_expression(raw_shortcut)
            break
        except ValueError as exc:
            print(f"[Atalho inválido] {exc}. Tente novamente.")

    print(
        f"Prepare o gesto '{gesture_label}' em frente à webcam! "
        f"Iniciando contagem regressiva de {int(COUNTDOWN_SECONDS)} segundos..."
    )

    # Contagem regressiva visual de 3 segundos na janela da câmera
    countdown_end = time.perf_counter() + COUNTDOWN_SECONDS
    while True:
        remaining = countdown_end - time.perf_counter()
        if remaining <= 0.0:
            break

        ok, frame, _ = tracker.read()
        if not ok or frame is None:
            cursor_engine.reset_filters()
            return None

        sec_display = max(int(math.ceil(remaining)), 1)
        countdown_frame = _draw_centered_banner(
            frame,
            f"PREPARE O GESTO '{gesture_label}': {sec_display}s",
            "Posicione a mao na camera (ESC para cancelar)",
            progress=1.0 - (remaining / COUNTDOWN_SECONDS),
            accent_bgr=(0, 200, 255),
        )
        cv2.imshow(WINDOW_TITLE, countdown_frame)
        if (cv2.waitKey(1) & 0xFF) == 27:
            print("[Cancelado] Contagem interrompida pelo usuário.")
            cursor_engine.reset_filters()
            return None

    # Captura de 60 frames válidos com mão detectada
    captured_vectors: list[np.ndarray] = []
    while len(captured_vectors) < RECORD_FRAMES_TARGET:
        ok, frame, hand_data = tracker.read()
        if not ok or frame is None:
            break

        if hand_data is not None:
            captured_vectors.append(hand_data.feature_vector.copy())
            subtitle = f"Capturando amostras: {len(captured_vectors)}/{RECORD_FRAMES_TARGET}"
            accent = (80, 230, 100)
        else:
            subtitle = (
                f"Mao nao detectada! Mantendo {len(captured_vectors)}/{RECORD_FRAMES_TARGET}..."
            )
            accent = (70, 130, 255)

        rec_frame = _draw_centered_banner(
            frame,
            f"GRAVANDO '{gesture_label}'",
            subtitle,
            progress=len(captured_vectors) / RECORD_FRAMES_TARGET,
            accent_bgr=accent,
        )
        cv2.imshow(WINDOW_TITLE, rec_frame)
        if (cv2.waitKey(1) & 0xFF) == 27:
            print("[Cancelado] Gravação abortada pelo usuário.")
            cursor_engine.reset_filters()
            return None

    if len(captured_vectors) < RECORD_FRAMES_TARGET:
        print("[Erro] Captura incompleta; nenhuma alteração foi salva.")
        cursor_engine.reset_filters()
        return None

    is_trained = gesture_manager.record_batch(gesture_label, captured_vectors)
    saved_spec = action_runner.register_shortcut(gesture_label, raw_shortcut)
    cursor_engine.reset_filters()

    print(
        f"[Sucesso] {RECORD_FRAMES_TARGET} frames salvos para '{gesture_label}' em "
        f"'{gesture_manager.csv_path}'."
    )
    if is_trained:
        print(
            f"[KNN] Modelo atualizado em '{gesture_manager.model_path}' "
            f"(classes ativas: {', '.join(gesture_manager.classes)})."
        )
    else:
        print(
            "[KNN] 1ª classe registrada! Grave ao menos uma 2ª classe para ativar a predição KNN."
        )
    print(f"[Bindings] '{gesture_label}' -> {saved_spec} salvo em '{action_runner.bindings_path}'.\n")

    return f"SALVO: {gesture_label}"


def main() -> None:
    """Executa o loop principal integrando cursor, KNN e comandos customizáveis."""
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
    gesture_manager = DynamicGestureManager(csv_path=args.dataset, model_path=args.model)
    action_runner = ActionRunner(bindings_path=args.bindings)
    fps_calc = CvFpsCalc(buffer_len=10)

    command_banner_text = ""
    command_banner_until = 0.0

    try:
        tracker.start()
        while True:
            fps = fps_calc.get()
            ok, frame, hand_data = tracker.read()
            if not ok or frame is None:
                break

            now = time.perf_counter()
            feedback = cursor_engine.update(hand_data, timestamp=now)

            # Predição KNN e disparo de comandos quando ativo e sem arraste/punho
            predicted_gesture: Optional[str] = None
            if (
                hand_data is not None
                and feedback.state == CursorState.ACTIVE
                and not feedback.is_fist_detected
                and not feedback.action_label.startswith("PINCA")
                and feedback.action_label != "SCROLL VERTICAL"
            ):
                predicted_gesture = gesture_manager.predict(
                    hand_data.feature_vector,
                    confidence_threshold=0.85,
                )
                triggered = action_runner.update(predicted_gesture, timestamp=now)
                if triggered is not None:
                    command_banner_text = triggered.summary
                    command_banner_until = now + 1.2
            else:
                action_runner.reset_streak()

            _, streak_count = action_runner.streak_info
            active_banner = command_banner_text if now < command_banner_until else ""

            debug_frame = draw_debug_hud(
                frame,
                cursor_engine.roi,
                feedback,
                fps,
                active_mode=action_runner.current_mode,
                predicted_gesture=predicted_gesture,
                streak_count=streak_count,
                required_streak=action_runner.required_consecutive_frames,
                last_command_banner=active_banner,
            )

            cv2.imshow(WINDOW_TITLE, debug_frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("n"), ord("N")):
                rec_msg = run_interactive_recording(
                    debug_frame,
                    tracker,
                    cursor_engine,
                    gesture_manager,
                    action_runner,
                )
                if rec_msg:
                    command_banner_text = rec_msg
                    command_banner_until = time.perf_counter() + 2.0
    finally:
        cursor_engine.release_all()
        tracker.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
