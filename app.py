import os
from datetime import datetime

import csv
import copy
import argparse
import itertools
import time
import threading

import cv2 as cv
import numpy as np
import mediapipe as mp
import pyttsx3

from utils import CvFpsCalc
from model import KeyPointClassifier


# ================= ARGUMENTS =================
def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", type=int, default=1400)
    parser.add_argument("--height", type=int, default=700)
    parser.add_argument("--use_static_image_mode", action="store_true")
    parser.add_argument("--min_detection_confidence", type=float, default=0.7)
    parser.add_argument("--min_tracking_confidence", type=float, default=0.5)
    return parser.parse_args()


# ================= VOICE =================
def speak_async(engine, text):
    def run():
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=run, daemon=True).start()


def calculate_confidence():
    return np.random.randint(60, 95)


# ================= MAIN =================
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

    engine = pyttsx3.init()
    engine.setProperty("rate", 160)
    engine.setProperty("volume", 1.0)

    last_spoken_label = ""
    last_spoken_time = 0
    SPEAK_DELAY = 1.0
    voice_enabled = True

    gesture_history = []
    HISTORY_SIZE = 5

    # -------- STABILITY FILTER (ADD) --------
    STABILITY_FRAMES = 8
    stable_label = None
    stable_count = 0


    UNKNOWN_CONFIDENCE_THRESHOLD = 65

    screenshot_msg = ""
    screenshot_time = 0
    os.makedirs("screenshots", exist_ok=True)

    # ---- Screen Recording ----
    recording = False
    video_writer = None
    os.makedirs("recordings", exist_ok=True)

    current_label = "No Gesture"
    confidence = 0
    debug_image = None

    # ================= LOOP =================
    while True:
        fps = fps_calc.get()
        key = cv.waitKey(10) & 0xFF

        if key == 27:
            break
        
        # -------- ENTER LOGGING MODE --------
        elif key == ord('k'):
            mode = 1

        # -------- EXIT LOGGING MODE --------
        elif key == ord('l'):  # press L to leave logging mode
            mode = 0
            number = -1

        # ---- Screenshot ----
        if key == 13 and debug_image is not None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            cv.imwrite(f"screenshots/{current_label}_{ts}.jpg", debug_image)
            screenshot_msg = "Screenshot Saved"
            screenshot_time = time.time()

        # ---- Toggle Recording (FIXED POSITION) ----
        if key == ord("r"):
            recording = not recording

            if recording and debug_image is not None:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                h, w, _ = debug_image.shape
                video_writer = cv.VideoWriter(
                    f"recordings/recording_{ts}.avi",
                    cv.VideoWriter_fourcc(*"XVID"),
                    20,
                    (w, h),
                )
                print("Recording started")
            else:
                if video_writer:
                    video_writer.release()
                    video_writer = None
                    print("Recording stopped")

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

                hand_id = keypoint_classifier(pre_processed)

                # -------- STABILITY-BASED UNKNOWN HANDLING --------
                if 0 <= hand_id < len(keypoint_classifier_labels):
                    predicted_label = keypoint_classifier_labels[hand_id].strip()

                else:
                    predicted_label = None

                if predicted_label == stable_label:
                    stable_count += 1
                else:
                    stable_label = predicted_label
                    stable_count = 1

                if predicted_label is not None and stable_count >= STABILITY_FRAMES:
                    current_label = predicted_label
                else:
                    current_label = "Gesture Unrecognized"



                if current_label != "Gesture Unrecognized":
                    if not gesture_history or current_label != gesture_history[0]:
                        gesture_history.insert(0, current_label)
                        gesture_history = gesture_history[:HISTORY_SIZE]

                now = time.time()
                if (
                    voice_enabled
                    and current_label != "Gesture Unrecognized"
                    and current_label != last_spoken_label
                    and now - last_spoken_time > SPEAK_DELAY
                ):
                    speak_async(engine, current_label)
                    last_spoken_label = current_label
                    last_spoken_time = now


                debug_image = draw_bounding_rect(True, debug_image, brect)
                debug_image = draw_landmarks(debug_image, landmark_list)
                debug_image = draw_info_text(
                    debug_image, brect, handedness, current_label, confidence
                )
        else:
            current_label = "Gesture Unrecognized"
            stable_label = None
            stable_count = 0


        debug_image = draw_info(
            debug_image,
            fps,
            mode,
            number,
            voice_enabled,
            gesture_history,
            screenshot_msg,
            screenshot_time,
            recording,
        )

        if recording and video_writer is not None:
            video_writer.write(debug_image)

        debug_image = draw_top_hud(debug_image, fps, voice_enabled, recording)
        cv.imshow("Anshu and Rajesh Sign Language Detection System", debug_image)

    if video_writer:
        video_writer.release()

    cap.release()
    cv.destroyAllWindows()


# ================= HELPERS =================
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
    return [v / max_value if max_value else 0 for v in temp]


def logging_csv(number, mode, landmark_list):
    if mode == 1 and 0 <= number <= 9:
        with open("model/keypoint_classifier/keypoint.csv", "a", newline="") as f:
            csv.writer(f).writerow([number, *landmark_list])


# ================= DRAW =================
def draw_landmarks(image, landmark_point):
    connections = [
        (0,1),(1,2),(2,3),(3,4),
        (0,5),(5,6),(6,7),(7,8),
        (5,9),(9,10),(10,11),(11,12),
        (9,13),(13,14),(14,15),(15,16),
        (13,17),(17,18),(18,19),(19,20),(17,0)
    ]
    for s, e in connections:
        cv.line(image, tuple(landmark_point[s]), tuple(landmark_point[e]), (255,255,255), 2)
    for x, y in landmark_point:
        cv.circle(image, (x,y), 4, (0,0,0), -1)
        cv.circle(image, (x,y), 3, (255,255,255), -1)
    return image


def draw_bounding_rect(use_brect, image, brect):
    if use_brect:
        cv.rectangle(image, (brect[0], brect[1]), (brect[2], brect[3]), (0,0,0), 1)
    return image


def draw_info_text(image, brect, handedness, text, confidence):
    # Background bar
    cv.rectangle(
        image,
        (brect[0], brect[1] - 22),
        (brect[2], brect[1]),
        (0, 0, 0),
        -1
    )

    # Label text (NO confidence)
    if text == "Gesture Unrecognized":
        label = "Gesture Unrecognized"
        color = (0, 0, 255)   # red for unknown
    else:
        label = f"{handedness.classification[0].label}: {text}"
        color = (255, 255, 255)  # white for recognized

    cv.putText(
        image,
        label,
        (brect[0] + 5, brect[1] - 4),
        cv.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2
    )

    return image


def draw_top_hud(image, fps, voice_enabled, recording):
    h, w, _ = image.shape

    overlay = image.copy()
    cv.rectangle(overlay, (0, 0), (w, 55), (0, 0, 0), -1)
    cv.addWeighted(overlay, 0.45, image, 0.55, 0, image)

    # FPS
    cv.putText(image, f"FPS: {fps}", (20, 35),
               cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Voice status
    voice_text = "VOICE: ON" if voice_enabled else "VOICE: OFF"
    voice_color = (0, 255, 0) if voice_enabled else (0, 0, 255)
    cv.putText(image, voice_text, (160, 35),
               cv.FONT_HERSHEY_SIMPLEX, 0.7, voice_color, 2)

    # Recording status
    rec_text = "RECORDING" if recording else "NOT RECORDING"
    rec_color = (0, 0, 255) if recording else (180, 180, 180)
    cv.putText(image, rec_text, (320, 35),
               cv.FONT_HERSHEY_SIMPLEX, 0.7, rec_color, 2)

    # Hints
    cv.putText(image, "R: Record   M: Mute   K: Log   ESC: Exit",
               (w - 420, 35),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    return image



def draw_info(image, fps, mode, number, voice_enabled, history, screenshot_msg, screenshot_time, recording):

    voice = ("VOICE: ON (Click M to Mute)"
    if voice_enabled
    else "VOICE: OFF (Click M to unmute)")
    cv.putText(
        image,
        voice,
        (10,90),
        cv.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0,255,0) if voice_enabled else (0,0,255), 2)

    record_text = ("RECORDING... (Press R to Stop)"
    if recording
    else "Press R to Start Recording")

    cv.putText(
        image,
        record_text,
        (10, 120),
        cv.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255) if recording else (0, 255, 0), 2)

    screenshot_text = ("Press Enter to screenshot")

    cv.putText(
        image,
        screenshot_text,
        (10, 150),
        cv.FONT_HERSHEY_SIMPLEX,
        0.6,
        (180, 180, 180), 2
    )

        # -------- KEYPOINT LOGGING MODE --------
    if mode == 1:
        overlay = image.copy()

        cv.rectangle(
            overlay,
            (10, 180),
            (420, 240),
            (0, 0, 0),
            -1
        )

        cv.addWeighted(overlay, 0.6, image, 0.4, 0, image)

        cv.putText(
            image,
            "KEYPOINT LOGGING MODE",
            (20, 210),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        if number != -1:
            cv.putText(
                image,
                f"Logging gesture label: {number}",
                (20, 235),
                cv.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
        else:
            cv.putText(
                image,
                "Press number key (0-9) to log",
                (20, 235),
                cv.FONT_HERSHEY_SIMPLEX,
                0.6,
                (200, 200, 200),
                2
            )
        

    if history:
        h, w, _ = image.shape
        panel_x = w - 330
        panel_y = 140
        panel_width = 300

        # ---------- TITLE BAR (BLUE) ----------
        overlay = image.copy()

        cv.rectangle(
            overlay,
            (panel_x, panel_y),
            (panel_x + panel_width, panel_y + 40),
            (255, 120, 0),
            -1
        )

        cv.addWeighted(
            overlay, 0.7,   # opacity of rectangle
            image,  0.3,    # background visibility
            0,
            image
        )


        cv.putText(
            image,
            "RECENT GESTURES",
            (panel_x + 12, panel_y + 26),
            cv.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        # ---------- GESTURE ROWS ----------
        row_y = panel_y + 50
        row_height = 32

        for i, g in enumerate(history):
            # White row background
            cv.rectangle(
                image,
                (panel_x, row_y + i * row_height),
                (panel_x + panel_width, row_y + (i + 1) * row_height),
                (255, 255, 255),
                -1
            )

            # Row border (light gray)
            cv.rectangle(
                image,
                (panel_x, row_y + i * row_height),
                (panel_x + panel_width, row_y + (i + 1) * row_height),
                (220, 220, 220),
                1
            )

            # Gesture text (black)
            cv.putText(
                image,
                f"{i+1}. {g}",
                (panel_x + 12, row_y + 22 + i * row_height),
                cv.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2
            )


    if screenshot_msg and time.time() - screenshot_time < 1.5:
        h, w, _ = image.shape
        cv.rectangle(image, (w//2-180, h-60), (w//2+180, h-20), (0,0,0), -1)
        cv.putText(image, screenshot_msg, (w//2-150, h-30),
                   cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

    if recording:
        cv.circle(image, (30, image.shape[0]-30), 8, (0,0,255), -1)
        cv.putText(image, "REC", (45, image.shape[0]-24),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

    return image


# ================= ENTRY =================
if __name__ == "__main__":
    main()
