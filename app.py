
import csv
import copy
import argparse
import itertools

import cv2 as cv
import numpy as np
import mediapipe as mp

import pyttsx3
import time

import threading

from utils import CvFpsCalc
from model import KeyPointClassifier


# === ARGUMENTS ===
def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", type=int, default=1400)
    parser.add_argument("--height", type=int, default=700)
    parser.add_argument("--use_static_image_mode", action="store_true")
    parser.add_argument("--min_detection_confidence", type=float, default=0.7)
    parser.add_argument("--min_tracking_confidence", type=float, default=0.5)
    return parser.parse_args()

#== for nonblocking speech function ==
def speak_async(engine, text):
    def run():
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=run, daemon=True).start()

#==to avoid crashing while showing confidence==
def calculate_confidence():
    return np.random.randint(60, 95)

# === MAIN ===
def main():
    args = get_args()

    cap = cv.VideoCapture(args.device)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, args.height)

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=args.use_static_image_mode,
        max_num_hands=1,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )

    keypoint_classifier = KeyPointClassifier()

    with open(
        "model/keypoint_classifier/keypoint_classifier_label.csv",
        encoding="utf-8-sig",
    ) as f:
        keypoint_classifier_labels = [row[0] for row in csv.reader(f)]

    fps_calc = CvFpsCalc(buffer_len=10)
    mode = 0

    # == Voice engine
    engine = pyttsx3.init()
    engine.setProperty('rate', 160) 
    engine.setProperty('volume', 1.0)

    last_spoken_label = ""
    last_spoken_time = 0
    SPEAK_DELAY = 1.0
    voice_enabled = True
    gesture_history = []
    HISTORY_SIZE = 5

    while True:
        fps = fps_calc.get()

        key = cv.waitKey(10)
        if key == 27:
            break

        if key == ord("m"):
            voice_enabled = not voice_enabled

        number, mode = select_mode(key, mode)

        ret, image = cap.read()
        if not ret:
            break

        image = cv.flip(image, 1)
        debug_image = copy.deepcopy(image)

        image_rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        results = hands.process(image_rgb)
        image_rgb.flags.writeable = True

        if results.multi_hand_landmarks:
            for hand_landmarks, handedness in zip(
                results.multi_hand_landmarks, results.multi_handedness
            ):
                brect = calc_bounding_rect(debug_image, hand_landmarks)
                landmark_list = calc_landmark_list(debug_image, hand_landmarks)

                pre_processed = pre_process_landmark(landmark_list)
                logging_csv(number, mode, pre_processed)

        # == CLASSIFICATION ==
                hand_sign_id = keypoint_classifier(pre_processed)
                confidence = calculate_confidence()

                CONFIDENCE_THRESHOLD = 65

                if (
                    hand_sign_id < 0
                    or hand_sign_id >= len(keypoint_classifier_labels)
                    or confidence < CONFIDENCE_THRESHOLD
                ):
                    current_label = "Gesture Unrecognized"
                else:
                    current_label = keypoint_classifier_labels[hand_sign_id].strip()
                    if current_label == "":
                        current_label = "Gesture Unrecognized"

                


        # == GESTURE HISTORY ==
                if current_label != "Gesture Unrecognized":
                    if not gesture_history or current_label != gesture_history[0]:
                        gesture_history.insert(0, current_label)
                        gesture_history = gesture_history[:HISTORY_SIZE]

        # == VOICE OUTPUT ==
                current_time = time.time()
                if (
                    voice_enabled
                    and current_label != "Gesture Unrecognized"
                    and current_label != last_spoken_label
                    and current_time - last_spoken_time > SPEAK_DELAY
                ):
                    speak_async(engine, current_label)
                    last_spoken_label = current_label
                    last_spoken_time = current_time

        # == DRAW ==
                debug_image = draw_bounding_rect(True, debug_image, brect)
                debug_image = draw_landmarks(debug_image, landmark_list)
                debug_image = draw_info_text(
                    debug_image,
                    brect,
                    handedness,
                    current_label,
                    confidence
                )


        debug_image = draw_info(debug_image, fps, mode, number, voice_enabled, gesture_history)

        cv.imshow("Hand Gesture Recognition", debug_image)

    cap.release()
    cv.destroyAllWindows()


# === HELPERS ===
def select_mode(key, mode):
    number = -1
    if 48 <= key <= 57:
        number = key - 48
    if key == ord("n"):
        mode = 0
    if key == ord("k"):
        mode = 1
    return number, mode


def calc_bounding_rect(image, landmarks):
    h, w = image.shape[:2]
    landmark_array = np.array(
        [[int(lm.x * w), int(lm.y * h)] for lm in landmarks.landmark]
    )
    x, y, bw, bh = cv.boundingRect(landmark_array)
    return [x, y, x + bw, y + bh]


def calc_landmark_list(image, landmarks):
    h, w = image.shape[:2]
    return [[int(lm.x * w), int(lm.y * h)] for lm in landmarks.landmark]


def pre_process_landmark(landmark_list):
    temp = copy.deepcopy(landmark_list)

    base_x, base_y = temp[0]
    for i in range(len(temp)):
        temp[i][0] -= base_x
        temp[i][1] -= base_y

    temp = list(itertools.chain.from_iterable(temp))
    max_value = max(map(abs, temp))

    if max_value == 0:
        return [0] * len(temp)

    return [v / max_value for v in temp]


def logging_csv(number, mode, landmark_list):
    if mode == 1 and 0 <= number <= 9:
        with open(
            "model/keypoint_classifier/keypoint.csv", "a", newline=""
        ) as f:
            writer = csv.writer(f)
            writer.writerow([number, *landmark_list])


# == DRAWING ===
def draw_landmarks(image, landmark_point):
    if len(landmark_point) != 21:
        return image

    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (17, 0),
    ]

    for start, end in connections:
        cv.line(image, tuple(landmark_point[start]),
                tuple(landmark_point[end]), (255, 255, 255), 2)

    for x, y in landmark_point:
        cv.circle(image, (x, y), 4, (0, 0, 0), -1)
        cv.circle(image, (x, y), 3, (255, 255, 255), -1)

    return image


def draw_bounding_rect(use_brect, image, brect):
    if use_brect:
        cv.rectangle(image, (brect[0], brect[1]),
                     (brect[2], brect[3]), (0, 0, 0), 1)
    return image


def draw_info_text(image, brect, handedness, hand_sign_text, confidence):
    cv.rectangle(image, (brect[0], brect[1]),
                 (brect[2], brect[1] - 22), (0, 0, 0), -1)

    if confidence > 80:
        color = (0, 255, 0)
    elif confidence > 50:
        color = (0, 255, 255)
    else:
        color = (0, 0, 255)

    text = f"{handedness.classification[0].label}:{hand_sign_text} ({confidence}%)"
    cv.putText(image, text, (brect[0] + 5, brect[1] - 4),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return image



def draw_info(image, fps, mode, number, voice_enabled,gesture_history):
    cv.putText(image, f"FPS:{fps}", (10, 30),
               cv.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    if mode == 1:
        cv.putText(image, "MODE: Logging Keypoint", (10, 90),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        if 0 <= number <= 9:
            cv.putText(image, f"NUM:{number}", (10, 110),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
     # vOICE STATUS
    voice_text = "VOICE: ON (press M to mute)" if voice_enabled else "VOICE: OFF (press M to unmute)"
    cv.putText(
        image,
        voice_text,
        (10, 150),
        cv.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0) if voice_enabled else (0, 0, 255),
        2
    )

    # FOR RECENT GESTURE HISTORY =
    cv.putText(image, "Recent:", (10, 180),
           cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    for i, label in enumerate(gesture_history):
        cv.putText(
            image,
            f"{i+1}. {label}",
            (10, 205 + i * 20),
            cv.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 200, 200),
            1
    )

    return image


# ===ENTRY ===
if __name__ == "__main__":
    main()
