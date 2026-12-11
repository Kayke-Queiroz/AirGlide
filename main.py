#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Ponto de entrada completo do TCC Gesture OS (Etapas 2, 3 e 4).

Integra em arquitetura multithread (`QApplication` + `VisionWorker(QThread)`):
- Rastreamento MediaPipe Hands (`HandTracker` e `LandmarkNormalizer`);
- Controle total do mouse no Windows com `OneEuroFilter` (`CursorEngine`);
- Aprendizado dinâmico KNN e comandos customizáveis (`DynamicGestureManager` + `ActionRunner`);
- Teclado virtual translúcido sem roubo de foco (`VirtualKeyboardOverlay` em PyQt6)
  e decodificador Swipe-to-Type por DTW + frequência lexical (`SwipeDecoder`).

Atalhos na janela de debug do OpenCV:
- `T`: Alterna manualmente entre os modos `CURSOR` e `KEYBOARD` (fallback de teste);
- `N`: Inicia gravação interativa de novo gesto (contagem de 3 s + 60 frames);
- `Q` ou `ESC`: Encerra toda a aplicação de forma limpa.
"""

from __future__ import annotations

import argparse
import math
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from OneEuroFilter import OneEuroFilter
from pynput.keyboard import Controller as KeyboardController
from PyQt6.QtCore import QThread, QTimer
from PyQt6.QtWidgets import QApplication

from src.control.action_runner import ActionRunner
from src.control.cursor_engine import CursorEngine, CursorFeedback, CursorState, ROIConfig
from src.keyboard.overlay_ui import VirtualKeyboardOverlay
from src.keyboard.swipe_decoder import SwipeDecoder, find_nearest_key
from src.learning.gesture_trainer import DynamicGestureManager
from src.vision.normalizer import HandFrameData, INDEX_TIP, THUMB_TIP
from src.vision.tracker import HandTracker
from utils import CvFpsCalc

WINDOW_TITLE = "TCC Gesture OS - Cursor, Gestos & Teclado Swipe"
RECORD_FRAMES_TARGET = 60
COUNTDOWN_SECONDS = 3.0

# Cores BGR para cada estado operacional
STATE_COLORS: dict[CursorState, tuple[int, int, int]] = {
    CursorState.ACTIVE: (80, 220, 100),     # Verde
    CursorState.IDLE: (90, 165, 235),       # Âmbar
    CursorState.DRAGGING: (255, 190, 50),   # Ciano/Azul claro
}


def parse_args() -> argparse.Namespace:
    """Analisa argumentos de linha de comando para configuração dos subsistemas."""
    parser = argparse.ArgumentParser(
        description="Controle gestual do Windows com comandos KNN e teclado virtual Swipe-to-Type."
    )
    parser.add_argument("--device", type=int, default=0, help="Índice da webcam (padrão: 0)")
    parser.add_argument("--width", type=int, default=960, help="Largura da captura (padrão: 960)")
    parser.add_argument("--height", type=int, default=540, help="Altura da captura (padrão: 540)")
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("config/calibration.json"),
        help="Caminho para o arquivo JSON de calibração espacial",
    )
    parser.add_argument(
        "--bindings",
        type=Path,
        default=Path("config/bindings.json"),
        help="Caminho para o arquivo JSON de atalhos/comandos",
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
    parser.add_argument(
        "--dictionary",
        type=Path,
        default=Path("data/dictionary_pt.txt"),
        help="Caminho para o dicionário de palavras em português",
    )
    return parser.parse_args()


def _clamp01(value: float) -> float:
    """Limita um valor escalar ao intervalo fechado `[0.0, 1.0]`."""
    return min(max(value, 0.0), 1.0)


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
    """Renderiza ROI, estado, modo atual, FPS, predição KNN e instruções no frame."""
    height, width = frame.shape[:2]
    theme_color = (
        (255, 210, 80)
        if active_mode == "KEYBOARD"
        else STATE_COLORS.get(feedback.state, (200, 200, 200))
    )

    # 1. Retângulo da zona ativa (ROI)
    x1 = int(round(roi.x_min * width))
    y1 = int(round(roi.y_min * height))
    x2 = int(round(roi.x_max * width))
    y2 = int(round(roi.y_max * height))

    roi_title = "AREA DO TECLADO (ROI)" if active_mode == "KEYBOARD" else "ZONA ATIVA (ROI)"
    cv2.rectangle(frame, (x1, y1), (x2, y2), theme_color, 2)
    cv2.putText(
        frame,
        roi_title,
        (x1 + 8, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        theme_color,
        2,
        cv2.LINE_AA,
    )

    # 2. Destaque visual na âncora ativa (indicador no modo KEYBOARD, palma no modo CURSOR)
    if feedback.anchor_px is not None:
        cv2.circle(frame, feedback.anchor_px, 9, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(frame, feedback.anchor_px, 7, theme_color, -1, cv2.LINE_AA)

    # 3. Painel superior com Estado, Modo, FPS e Gestos KNN
    overlay = frame.copy()
    cv2.rectangle(overlay, (12, 12), (455, 136), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.68, frame, 0.32, 0, frame)

    cv2.putText(
        frame,
        f"ESTADO: {feedback.state.value} [{active_mode}]",
        (24, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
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
            0.55,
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
        bar_x, bar_y, bar_w, bar_h = 12, 148, 443, 18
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
        "[T]: Teclado Swipe | [N]: Novo Gesto (60f) | Punho 1s: Ativo/Repouso | [Q/ESC]: Sair",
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
    """Desenha um painel centralizado para contagem regressiva e gravação de gestos."""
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
        clamped = _clamp01(progress)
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
    keyboard_overlay: VirtualKeyboardOverlay,
) -> Optional[str]:
    """Executa o fluxo interativo de gravação de 60 frames para novo comando (`tecla N`)."""
    was_keyboard_mode = action_runner.current_mode == "KEYBOARD"
    if was_keyboard_mode:
        keyboard_overlay.hide_keyboard()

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
        try:
            raw_name = input("Nome do gesto (ex.: copiar_texto) [ENTER p/ cancelar]: ").strip()
        except EOFError:
            return None

        if not raw_name:
            print("[Cancelado] Retornando ao controle normal.")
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

        countdown_end = time.perf_counter() + COUNTDOWN_SECONDS
        while True:
            remaining = countdown_end - time.perf_counter()
            if remaining <= 0.0:
                break

            ok, frame, _ = tracker.read()
            if not ok or frame is None:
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
                return None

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
                return None

        if len(captured_vectors) < RECORD_FRAMES_TARGET:
            print("[Erro] Captura incompleta; nenhuma alteração foi salva.")
            return None

        is_trained = gesture_manager.record_batch(gesture_label, captured_vectors)
        saved_spec = action_runner.register_shortcut(gesture_label, raw_shortcut)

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
        print(
            f"[Bindings] '{gesture_label}' -> {saved_spec} salvo em '{action_runner.bindings_path}'.\n"
        )
        return f"SALVO: {gesture_label}"
    finally:
        cursor_engine.reset_filters()
        if was_keyboard_mode:
            keyboard_overlay.show_keyboard()


class VisionWorker(QThread):
    """Thread dedicada ao pipeline OpenCV/MediaPipe, CursorEngine, KNN e Swipe-to-Type."""

    def __init__(
        self,
        args: argparse.Namespace,
        keyboard_overlay: VirtualKeyboardOverlay,
    ) -> None:
        """Inicializa os controladores e conecta os callbacks thread-safe ao overlay."""
        super().__init__()
        self.args = args
        self.overlay = keyboard_overlay
        self._stop_event = threading.Event()

        self.tracker = HandTracker(
            camera_index=args.device,
            frame_width=args.width,
            frame_height=args.height,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
            draw_landmarks=True,
        )
        self.cursor_engine = CursorEngine(calibration_path=args.calibration)
        self.gesture_manager = DynamicGestureManager(
            csv_path=args.dataset,
            model_path=args.model,
        )
        self.swipe_decoder = SwipeDecoder(dictionary_path=args.dictionary)
        self._keyboard_typer = KeyboardController()

        self.action_runner = ActionRunner(
            bindings_path=args.bindings,
            on_mode_switch=self._on_mode_changed,
        )

        # Filtros OneEuro dedicados à ponta do indicador (landmark 8) no modo KEYBOARD
        self._kb_filter_x = OneEuroFilter(freq=30.0, mincutoff=1.2, beta=4.0, dcutoff=1.0)
        self._kb_filter_y = OneEuroFilter(freq=30.0, mincutoff=1.2, beta=4.0, dcutoff=1.0)
        self._is_swiping: bool = False
        self._swipe_points: list[tuple[float, float]] = []

        self._banner_text: str = ""
        self._banner_until: float = 0.0

    def stop(self) -> None:
        """Sinaliza encerramento seguro do loop de captura."""
        self._stop_event.set()

    def _set_banner(self, text: str, duration: float = 1.4) -> None:
        self._banner_text = text
        self._banner_until = time.perf_counter() + duration

    def _reset_swipe_state(self) -> None:
        self._is_swiping = False
        self._swipe_points.clear()
        self._kb_filter_x.reset()
        self._kb_filter_y.reset()
        self.overlay.clear_trace()
        self.overlay.update_finger_position(0.0, 0.0, False)

    def _on_mode_changed(self, new_mode: str) -> None:
        """Sincroniza estado do cursor e visibilidade do overlay ao trocar CURSOR <-> KEYBOARD."""
        self.cursor_engine.release_all()
        self.cursor_engine.reset_filters()
        self._reset_swipe_state()

        if new_mode == "KEYBOARD":
            self.overlay.show_keyboard()
            self._set_banner("TECLADO SWIPE ATIVO")
        else:
            self.overlay.hide_keyboard()
            self._set_banner("MODO CURSOR ATIVO")

    def toggle_keyboard_manual(self) -> None:
        """Alterna manualmente entre `CURSOR` e `KEYBOARD` (atalho `T` de fallback)."""
        target_mode = "CURSOR" if self.action_runner.current_mode == "KEYBOARD" else "KEYBOARD"
        self.action_runner.current_mode = target_mode
        self.action_runner.reset_streak()
        self._on_mode_changed(target_mode)

    def _map_index_finger_to_keyboard(
        self,
        hand: HandFrameData,
        timestamp: float,
    ) -> tuple[float, float, bool]:
        """Mapeia o indicador (landmark `8`) pela ROI para o plano `[0, 1]²` do teclado."""
        ix, iy, _ = hand.landmarks_norm[INDEX_TIP]
        roi = self.cursor_engine.roi

        raw_kx = (ix - roi.x_min) / roi.width
        raw_ky = (iy - roi.y_min) / roi.height

        smooth_kx = float(self._kb_filter_x(raw_kx, timestamp))
        smooth_ky = float(self._kb_filter_y(raw_ky, timestamp))

        # Margem leve de 6% nas bordas facilita alcançar teclas periféricas (Q, P, Z, M)
        inside_overlay = (-0.06 <= smooth_kx <= 1.06) and (-0.06 <= smooth_ky <= 1.06)
        return smooth_kx, smooth_ky, inside_overlay

    def _handle_keyboard_mode(
        self,
        hand_data: Optional[HandFrameData],
        now: float,
    ) -> tuple[CursorFeedback, Optional[str]]:
        """Processa hover, captura do traço por pinça, decodificação DTW e digitação."""
        if hand_data is None:
            if self._is_swiping:
                self._is_swiping = False
                self._swipe_points.clear()
                self.overlay.clear_trace()
            self.overlay.update_finger_position(0.0, 0.0, False)
            self.action_runner.reset_streak()
            return (
                CursorFeedback(
                    state=CursorState.ACTIVE,
                    screen_position=None,
                    anchor_px=None,
                    fist_hold_progress=0.0,
                    is_fist_detected=False,
                    action_label="AGUARDANDO MAO",
                ),
                None,
            )

        anchor_px = hand_data.landmarks_px[INDEX_TIP]
        kx, ky, inside_keyboard = self._map_index_finger_to_keyboard(hand_data, now)
        clamped_x, clamped_y = _clamp01(kx), _clamp01(ky)

        self.overlay.update_finger_position(clamped_x, clamped_y, visible=inside_keyboard)

        pinch_dist = hand_data.distance(THUMB_TIP, INDEX_TIP)
        enter_th = self.cursor_engine.pinch_threshold
        release_th = enter_th * 1.25

        action_label = ""
        hovered_key = find_nearest_key(clamped_x, clamped_y) if inside_keyboard else None
        if hovered_key:
            action_label = f"TECLA: {hovered_key}"

        if not self._is_swiping:
            if inside_keyboard and pinch_dist < enter_th:
                self._is_swiping = True
                self._swipe_points = [(clamped_x, clamped_y)]
                self.overlay.clear_trace()
                self.overlay.add_trace_point(clamped_x, clamped_y)
                self.action_runner.reset_streak()
                action_label = f"SWIPE ({hovered_key or '...'})"
        else:
            if pinch_dist <= release_th:
                last_x, last_y = self._swipe_points[-1]
                if math.hypot(clamped_x - last_x, clamped_y - last_y) >= 0.006:
                    self._swipe_points.append((clamped_x, clamped_y))
                    self.overlay.add_trace_point(clamped_x, clamped_y)
                action_label = f"TRACANDO ({len(self._swipe_points)} pts)"
            else:
                # Pinça aberta -> decodifica palavra, exibe top-3 e digita top-1 + espaço
                finished_trace = list(self._swipe_points)
                self._is_swiping = False
                self._swipe_points.clear()
                self.overlay.clear_trace()

                suggestions = self.swipe_decoder.decode(finished_trace, top_k=3)
                self.overlay.set_suggestions(suggestions)
                if suggestions:
                    chosen_word = suggestions[0]
                    self._keyboard_typer.type(f"{chosen_word} ")
                    self._set_banner(f"DIGITADO: {chosen_word}", duration=1.8)
                else:
                    self._set_banner("SWIPE SEM CORRESPONDENCIA", duration=1.2)

        # Permite usar o gesto KNN configurado (ex.: alternar_teclado) enquanto não está traçando
        predicted_gesture: Optional[str] = None
        if not self._is_swiping:
            predicted_gesture = self.gesture_manager.predict(
                hand_data.feature_vector,
                confidence_threshold=0.85,
            )
            triggered = self.action_runner.update(predicted_gesture, timestamp=now)
            if triggered is not None:
                self._set_banner(triggered.summary, duration=1.4)
        else:
            self.action_runner.reset_streak()

        feedback = CursorFeedback(
            state=CursorState.DRAGGING if self._is_swiping else CursorState.ACTIVE,
            screen_position=None,
            anchor_px=anchor_px,
            fist_hold_progress=0.0,
            is_fist_detected=False,
            action_label=action_label,
        )
        return feedback, predicted_gesture

    def run(self) -> None:
        """Executa o loop principal de captura e visão computacional na `QThread`."""
        fps_calc = CvFpsCalc(buffer_len=10)

        try:
            self.tracker.start()
            while not self._stop_event.is_set():
                fps = fps_calc.get()
                ok, frame, hand_data = self.tracker.read()
                if not ok or frame is None:
                    break

                now = time.perf_counter()

                if self.action_runner.current_mode == "KEYBOARD":
                    feedback, predicted_gesture = self._handle_keyboard_mode(hand_data, now)
                else:
                    feedback = self.cursor_engine.update(hand_data, timestamp=now)
                    predicted_gesture = None
                    if (
                        hand_data is not None
                        and feedback.state == CursorState.ACTIVE
                        and not feedback.is_fist_detected
                        and not feedback.action_label.startswith("PINCA")
                        and feedback.action_label != "SCROLL VERTICAL"
                    ):
                        predicted_gesture = self.gesture_manager.predict(
                            hand_data.feature_vector,
                            confidence_threshold=0.85,
                        )
                        triggered = self.action_runner.update(predicted_gesture, timestamp=now)
                        if triggered is not None:
                            self._set_banner(triggered.summary, duration=1.4)
                    else:
                        self.action_runner.reset_streak()

                _, streak_count = self.action_runner.streak_info
                active_banner = self._banner_text if now < self._banner_until else ""

                debug_frame = draw_debug_hud(
                    frame,
                    self.cursor_engine.roi,
                    feedback,
                    fps,
                    active_mode=self.action_runner.current_mode,
                    predicted_gesture=predicted_gesture,
                    streak_count=streak_count,
                    required_streak=self.action_runner.required_consecutive_frames,
                    last_command_banner=active_banner,
                )

                cv2.imshow(WINDOW_TITLE, debug_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                if key in (ord("t"), ord("T")):
                    self.toggle_keyboard_manual()
                elif key in (ord("n"), ord("N")):
                    rec_msg = run_interactive_recording(
                        debug_frame,
                        self.tracker,
                        self.cursor_engine,
                        self.gesture_manager,
                        self.action_runner,
                        self.overlay,
                    )
                    if rec_msg:
                        self._set_banner(rec_msg, duration=2.0)
        finally:
            self.overlay.hide_keyboard()
            self.cursor_engine.release_all()
            self.tracker.release()
            cv2.destroyAllWindows()


def main() -> None:
    """Inicializa `QApplication`, `VirtualKeyboardOverlay` e `VisionWorker(QThread)`."""
    args = parse_args()

    qt_app = QApplication(sys.argv)
    # Impede que ocultar o overlay do teclado encerre o QApplication
    qt_app.setQuitOnLastWindowClosed(False)

    overlay = VirtualKeyboardOverlay()
    worker = VisionWorker(args=args, keyboard_overlay=overlay)
    worker.finished.connect(qt_app.quit)

    # Suporte a encerramento limpo por Ctrl+C no terminal
    def _handle_sigint(*_sig_args: object) -> None:
        worker.stop()
        qt_app.quit()

    signal.signal(signal.SIGINT, _handle_sigint)
    sigint_poll_timer = QTimer()
    sigint_poll_timer.start(200)
    sigint_poll_timer.timeout.connect(lambda: None)

    worker.start()
    exit_code = qt_app.exec()
    worker.stop()
    worker.wait(3000)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
