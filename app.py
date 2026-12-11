#!/usr/bin/env python
# -*- coding: utf-8 -*-
import argparse
from collections import Counter, deque
import copy
import csv
from pathlib import Path
import time

import cv2 as cv
import numpy as np

from model import KeyPointClassifier, PointHistoryClassifier
from src.control import CursorEngine
from src.vision import (
    HandTracker,
    LandmarkProcessor,
    ensure_mediapipe_windows_short_path,
)
from utils import CvFpsCalc


PROJECT_ROOT = Path(__file__).resolve().parent


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", help="cap width", type=int, default=960)
    parser.add_argument("--height", help="cap height", type=int, default=540)

    parser.add_argument("--use_static_image_mode", action="store_true")
    parser.add_argument(
        "--min_detection_confidence",
        help="min_detection_confidence",
        type=float,
        default=0.7,
    )
    parser.add_argument(
        "--min_tracking_confidence",
        help="min_tracking_confidence",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--no-mouse",
        help="Inicia com o controle do mouse pausado (pressione 'm' para alternar)",
        action="store_true",
    )

    return parser.parse_args()


def main():
    ensure_mediapipe_windows_short_path()
    args = get_args()

    cap_device = args.device
    cap_width = args.width
    cap_height = args.height

    use_brect = True

    # Inicializa motor de cursor antes da janela OpenCV (ativa DPI Awareness real)
    cursor_engine = CursorEngine(PROJECT_ROOT / "config" / "calibration.json")
    if args.no_mouse:
        cursor_engine.enabled = False

    # Preparação da câmera ###############################################################
    cap = cv.VideoCapture(cap_device)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, cap_width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, cap_height)

    # Carregamento dos modelos ###########################################################
    hand_tracker = HandTracker(
        static_image_mode=args.use_static_image_mode,
        max_num_hands=1,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )

    keypoint_model_path = str(
        PROJECT_ROOT / "model" / "keypoint_classifier" / "keypoint_classifier.tflite"
    )
    point_history_model_path = str(
        PROJECT_ROOT
        / "model"
        / "point_history_classifier"
        / "point_history_classifier.tflite"
    )

    keypoint_classifier = KeyPointClassifier(model_path=keypoint_model_path)
    point_history_classifier = PointHistoryClassifier(
        model_path=point_history_model_path
    )

    # Leitura dos rótulos ################################################################
    kp_label_path = (
        PROJECT_ROOT / "model" / "keypoint_classifier" / "keypoint_classifier_label.csv"
    )
    ph_label_path = (
        PROJECT_ROOT
        / "model"
        / "point_history_classifier"
        / "point_history_classifier_label.csv"
    )

    with open(kp_label_path, encoding="utf-8-sig") as f:
        keypoint_classifier_labels = [row[0] for row in csv.reader(f)]
    with open(ph_label_path, encoding="utf-8-sig") as f:
        point_history_classifier_labels = [row[0] for row in csv.reader(f)]

    cvFpsCalc = CvFpsCalc(buffer_len=10)

    history_length = 16
    point_history = deque(maxlen=history_length)
    finger_gesture_history = deque(maxlen=history_length)

    mode = 0
    mouse_state = "PAUSED" if not cursor_engine.enabled else "IDLE"

    try:
        while True:
            fps = cvFpsCalc.get()

            # Teclas: ESC encerra | m pausa/retoma mouse | n, k, h modos de coleta
            key = cv.waitKey(1)
            if key == 27:  # ESC
                break
            if key in (ord("m"), ord("M")):
                is_on = cursor_engine.toggle_enabled()
                mouse_state = "IDLE" if is_on else "PAUSED"
            number, mode = select_mode(key, mode)

            ret, image = cap.read()
            if not ret:
                break
            image = cv.flip(image, 1)  # Espelhamento horizontal
            debug_image = copy.deepcopy(image)
            img_h, img_w = debug_image.shape[0], debug_image.shape[1]

            detections = hand_tracker.process_frame(image)

            if detections:
                for detection in detections:
                    brect = detection.bounding_box
                    landmark_list = detection.pixel_landmarks
                    norm_landmarks = detection.normalized_landmarks

                    pre_processed_landmark_list = LandmarkProcessor.normalize_keypoints(
                        landmark_list
                    )
                    pre_processed_point_history_list = (
                        LandmarkProcessor.normalize_point_history(
                            point_history, img_w, img_h
                        )
                    )

                    logging_csv(
                        number,
                        mode,
                        pre_processed_landmark_list,
                        pre_processed_point_history_list,
                    )

                    # Classificação do gesto estático
                    hand_sign_id = keypoint_classifier(pre_processed_landmark_list)
                    hand_sign_label = keypoint_classifier_labels[hand_sign_id]

                    if hand_sign_id == 2:  # Pointer
                        point_history.append(landmark_list[8])
                    else:
                        point_history.append([0, 0])

                    # Controle do cursor do Windows (ativo apenas no modo normal = 0)
                    if mode == 0:
                        mouse_state = cursor_engine.process_gesture(
                            gesture_label=hand_sign_label,
                            index_tip_norm=norm_landmarks[8],
                            palm_anchor_norm=norm_landmarks[5],
                            timestamp=time.perf_counter(),
                        )
                    else:
                        cursor_engine.release_all()
                        mouse_state = "LOGGING"

                    # Classificação do gesto dinâmico do indicador
                    finger_gesture_id = 0
                    if len(pre_processed_point_history_list) == (history_length * 2):
                        finger_gesture_id = point_history_classifier(
                            pre_processed_point_history_list
                        )

                    finger_gesture_history.append(finger_gesture_id)
                    most_common_fg_id = Counter(finger_gesture_history).most_common()

                    debug_image = draw_bounding_rect(use_brect, debug_image, brect)
                    debug_image = draw_landmarks(debug_image, landmark_list)
                    debug_image = draw_info_text(
                        debug_image,
                        brect,
                        detection.handedness,
                        hand_sign_label,
                        point_history_classifier_labels[most_common_fg_id[0][0]],
                    )
            else:
                point_history.append([0, 0])
                cursor_engine.release_all()
                mouse_state = "PAUSED" if not cursor_engine.enabled else "NO HAND"

            debug_image = draw_active_roi(debug_image, cursor_engine)
            debug_image = draw_point_history(debug_image, point_history)
            debug_image = draw_info(debug_image, fps, mode, number, mouse_state)

            cv.imshow("AirGlide - Hand Gesture Control", debug_image)
    finally:
        cursor_engine.release_all()
        hand_tracker.close()
        cap.release()
        cv.destroyAllWindows()


def select_mode(key, mode):
    number = -1
    if 48 <= key <= 57:  # 0 ~ 9
        number = key - 48
    if key == 110:  # n
        mode = 0
    if key == 107:  # k
        mode = 1
    if key == 104:  # h
        mode = 2
    return number, mode


def pre_process_landmark(landmark_list):
    return LandmarkProcessor.normalize_keypoints(landmark_list)


def pre_process_point_history(image, point_history):
    return LandmarkProcessor.normalize_point_history(
        point_history, image.shape[1], image.shape[0]
    )


def logging_csv(number, mode, landmark_list, point_history_list):
    if mode == 0:
        return
    if mode == 1 and (0 <= number <= 9):
        csv_path = PROJECT_ROOT / "model" / "keypoint_classifier" / "keypoint.csv"
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([number, *landmark_list])
    if mode == 2 and (0 <= number <= 9):
        csv_path = (
            PROJECT_ROOT / "model" / "point_history_classifier" / "point_history.csv"
        )
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([number, *point_history_list])


def draw_active_roi(image, cursor_engine: CursorEngine):
    img_h, img_w = image.shape[0], image.shape[1]
    x1 = int(cursor_engine.roi_x_min * img_w)
    y1 = int(cursor_engine.roi_y_min * img_h)
    x2 = int(cursor_engine.roi_x_max * img_w)
    y2 = int(cursor_engine.roi_y_max * img_h)

    color = (100, 220, 100) if cursor_engine.enabled else (120, 120, 120)
    cv.rectangle(image, (x1, y1), (x2, y2), color, 1)
    cv.putText(
        image,
        "Active Screen Area (M: Pause/Resume)",
        (x1 + 6, max(y1 - 6, 16)),
        cv.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        1,
        cv.LINE_AA,
    )
    return image


def draw_landmarks(image, landmark_point):
    if len(landmark_point) > 0:
        # Thumb
        cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[3]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[3]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[3]), tuple(landmark_point[4]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[3]), tuple(landmark_point[4]),
                (255, 255, 255), 2)

        # Index finger
        cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[6]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[6]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[6]), tuple(landmark_point[7]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[6]), tuple(landmark_point[7]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[7]), tuple(landmark_point[8]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[7]), tuple(landmark_point[8]),
                (255, 255, 255), 2)

        # Middle finger
        cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[10]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[10]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[10]), tuple(landmark_point[11]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[10]), tuple(landmark_point[11]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[11]), tuple(landmark_point[12]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[11]), tuple(landmark_point[12]),
                (255, 255, 255), 2)

        # Ring finger
        cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[14]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[14]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[14]), tuple(landmark_point[15]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[14]), tuple(landmark_point[15]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[15]), tuple(landmark_point[16]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[15]), tuple(landmark_point[16]),
                (255, 255, 255), 2)

        # Little finger
        cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[18]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[18]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[18]), tuple(landmark_point[19]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[18]), tuple(landmark_point[19]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[19]), tuple(landmark_point[20]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[19]), tuple(landmark_point[20]),
                (255, 255, 255), 2)

        # Palm
        cv.line(image, tuple(landmark_point[0]), tuple(landmark_point[1]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[0]), tuple(landmark_point[1]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[1]), tuple(landmark_point[2]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[1]), tuple(landmark_point[2]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[5]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[5]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[9]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[9]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[13]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[13]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[17]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[17]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[0]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[0]),
                (255, 255, 255), 2)

    for index, landmark in enumerate(landmark_point):
        radius = 8 if index in (4, 8, 12, 16, 20) else 5
        color = (0, 255, 0) if index == 8 else (255, 255, 255)
        cv.circle(image, (landmark[0], landmark[1]), radius, color, -1)
        cv.circle(image, (landmark[0], landmark[1]), radius, (0, 0, 0), 1)

    return image


def draw_bounding_rect(use_brect, image, brect):
    if use_brect:
        cv.rectangle(image, (brect[0], brect[1]), (brect[2], brect[3]),
                     (0, 0, 0), 1)
    return image


def draw_info_text(image, brect, handedness, hand_sign_text, finger_gesture_text):
    cv.rectangle(image, (brect[0], brect[1]), (brect[2], brect[1] - 22),
                 (0, 0, 0), -1)

    if isinstance(handedness, str):
        info_text = handedness
    else:
        info_text = handedness.classification[0].label[0:]

    if hand_sign_text != "":
        info_text = info_text + ":" + hand_sign_text
    cv.putText(image, info_text, (brect[0] + 5, brect[1] - 4),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv.LINE_AA)

    if finger_gesture_text != "":
        cv.putText(image, "Finger Gesture:" + finger_gesture_text, (10, 60),
                   cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(image, "Finger Gesture:" + finger_gesture_text, (10, 60),
                   cv.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
                   cv.LINE_AA)

    return image


def draw_point_history(image, point_history):
    for index, point in enumerate(point_history):
        if point[0] != 0 and point[1] != 0:
            cv.circle(image, (point[0], point[1]), 1 + int(index / 2),
                      (152, 251, 152), 2)
    return image


def draw_info(image, fps, mode, number, mouse_state="IDLE"):
    cv.putText(image, "FPS:" + str(fps), (10, 30), cv.FONT_HERSHEY_SIMPLEX,
               0.9, (0, 0, 0), 4, cv.LINE_AA)
    cv.putText(image, "FPS:" + str(fps), (10, 30), cv.FONT_HERSHEY_SIMPLEX,
               0.9, (255, 255, 255), 2, cv.LINE_AA)

    cv.putText(image, f"Mouse: {mouse_state}", (10, 90), cv.FONT_HERSHEY_SIMPLEX,
               0.7, (0, 0, 0), 4, cv.LINE_AA)
    state_color = (100, 255, 100) if mouse_state not in ("PAUSED", "NO HAND") else (180, 180, 180)
    cv.putText(image, f"Mouse: {mouse_state}", (10, 90), cv.FONT_HERSHEY_SIMPLEX,
               0.7, state_color, 2, cv.LINE_AA)

    mode_string = ["Logging Key Point", "Logging Point History"]
    if 1 <= mode <= 2:
        cv.putText(image, "MODE:" + mode_string[mode - 1], (10, 120),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                   cv.LINE_AA)
        if 0 <= number <= 9:
            cv.putText(image, "NUM:" + str(number), (10, 140),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                       cv.LINE_AA)
    return image


if __name__ == "__main__":
    main()
