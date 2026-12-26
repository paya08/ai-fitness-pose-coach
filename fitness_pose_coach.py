# fitness_pose_coach.py
# Fitness Pose Coach: Squats & Push-ups
# Uses MediaPipe Tasks PoseLandmarker + OpenCV.

import argparse
import math
import os
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
DEFAULT_MODEL_PATH = os.path.join("models", "pose_landmarker_lite.task")

# Pose landmark indices (33-point MediaPipe Pose topology)
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
]


def ensure_model(model_path: str) -> str:
    if os.path.exists(model_path):
        return model_path
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, model_path)
    return model_path


def angle_between(a, b, c):
    if a is None or b is None or c is None:
        return None
    ba = a - b
    bc = c - b
    cross = ba[0] * bc[1] - ba[1] * bc[0]
    dot = ba[0] * bc[0] + ba[1] * bc[1]
    ang = abs(math.degrees(math.atan2(abs(cross), dot)))
    if ang > 180:
        ang = 360 - ang
    return ang


def get_lm_xy(landmarks, idx, w, h, min_vis=0.5):
    lm = landmarks[idx]
    vis = getattr(lm, "visibility", None)
    if vis is not None and vis < min_vis:
        return None
    pres = getattr(lm, "presence", None)
    if pres is not None and pres < min_vis:
        return None
    return np.array([lm.x * w, lm.y * h], dtype=float)


def squat_metrics(landmarks, w, h):
    l_knee = angle_between(
        get_lm_xy(landmarks, L_HIP, w, h),
        get_lm_xy(landmarks, L_KNEE, w, h),
        get_lm_xy(landmarks, L_ANKLE, w, h),
    )
    r_knee = angle_between(
        get_lm_xy(landmarks, R_HIP, w, h),
        get_lm_xy(landmarks, R_KNEE, w, h),
        get_lm_xy(landmarks, R_ANKLE, w, h),
    )
    knees = [x for x in [l_knee, r_knee] if x is not None]
    return min(knees) if knees else None


def pushup_metrics(landmarks, w, h):
    l_elbow = angle_between(
        get_lm_xy(landmarks, L_SHOULDER, w, h),
        get_lm_xy(landmarks, L_ELBOW, w, h),
        get_lm_xy(landmarks, L_WRIST, w, h),
    )
    r_elbow = angle_between(
        get_lm_xy(landmarks, R_SHOULDER, w, h),
        get_lm_xy(landmarks, R_ELBOW, w, h),
        get_lm_xy(landmarks, R_WRIST, w, h),
    )
    elbows = [x for x in [l_elbow, r_elbow] if x is not None]
    elbow_angle = min(elbows) if elbows else None

    l_hip_ang = angle_between(
        get_lm_xy(landmarks, L_SHOULDER, w, h),
        get_lm_xy(landmarks, L_HIP, w, h),
        get_lm_xy(landmarks, L_ANKLE, w, h),
    )
    r_hip_ang = angle_between(
        get_lm_xy(landmarks, R_SHOULDER, w, h),
        get_lm_xy(landmarks, R_HIP, w, h),
        get_lm_xy(landmarks, R_ANKLE, w, h),
    )
    hips = [x for x in [l_hip_ang, r_hip_ang] if x is not None]
    hip_angle = max(hips) if hips else None
    return elbow_angle, hip_angle


def draw_landmarks_cv(frame, landmarks, w, h):
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for start_idx, end_idx in POSE_CONNECTIONS:
        if start_idx < len(pts) and end_idx < len(pts):
            cv2.line(frame, pts[start_idx], pts[end_idx], (0, 255, 255), 2)
    for x, y in pts:
        cv2.circle(frame, (x, y), 4, (0, 128, 255), -1)


def main():
    parser = argparse.ArgumentParser(description="Fitness Pose Coach (Squats & Push-ups)")
    parser.add_argument("--exercise", choices=["squat", "pushup"], default="squat")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    model_path = ensure_model(args.model)

    exercise = args.exercise
    count = 0
    stage = "up"
    last_switch_ts = 0.0

    SQUAT_DOWN, SQUAT_UP = 80, 160
    PUSH_DOWN, PUSH_UP = 70, 160
    HIP_STRAIGHT = 165

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    options = vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        fps_time = time.time()
        fps = 0.0
        start_ts = time.monotonic()

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Could not read from camera. Exiting.")
                break

            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.monotonic() - start_ts) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            landmarks = result.pose_landmarks[0] if result.pose_landmarks else None
            if landmarks:
                draw_landmarks_cv(frame, landmarks, w, h)

            panel_y = 40
            cv2.rectangle(frame, (10, 10), (360, 170), (0, 0, 0), thickness=-1)
            cv2.putText(
                frame,
                f"Mode: {exercise.upper()}  |  Reps: {count}",
                (20, panel_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )

            feedback = ""
            angle_display = None

            if landmarks:
                if exercise == "squat":
                    knee_ang = squat_metrics(landmarks, w, h)
                    angle_display = ("Knee", knee_ang)
                    if knee_ang is not None:
                        if stage == "up" and knee_ang < SQUAT_DOWN:
                            stage = "down"
                        elif stage == "down" and knee_ang > SQUAT_UP:
                            stage = "up"
                            count += 1

                        if knee_ang > SQUAT_UP - 5:
                            feedback = "Stand tall at top"
                        elif knee_ang < SQUAT_DOWN + 10:
                            feedback = "Depth OK"
                        else:
                            feedback = "Go lower"

                elif exercise == "pushup":
                    elbow_ang, hip_ang = pushup_metrics(landmarks, w, h)
                    angle_display = ("Elbow", elbow_ang)
                    if elbow_ang is not None:
                        if stage == "up" and elbow_ang < PUSH_DOWN:
                            stage = "down"
                        elif stage == "down" and elbow_ang > PUSH_UP:
                            stage = "up"
                            count += 1

                        if hip_ang is not None and hip_ang < HIP_STRAIGHT:
                            feedback = "Keep back straight"
                        elif elbow_ang < PUSH_DOWN + 10:
                            feedback = "Depth OK"
                        elif elbow_ang > PUSH_UP - 5:
                            feedback = "Lock out at top"
                        else:
                            feedback = "Go lower"

            y2 = panel_y + 35
            if angle_display is not None:
                name, ang = angle_display
                text = f"{name} angle: {ang:.0f}°" if ang is not None else f"{name} angle: --"
                color = (200, 255, 200) if ang is not None else (200, 200, 200)
                cv2.putText(frame, text, (20, y2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            y3 = y2 + 35
            color = (0, 255, 0)
            if feedback == "Keep back straight":
                color = (0, 200, 255)
            elif feedback in ("Go lower", "Lock out at top", "Stand tall at top"):
                color = (0, 255, 255)
            cv2.putText(
                frame,
                f"Feedback: {feedback if feedback else '--'}",
                (20, y3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )

            now = time.time()
            dt = now - fps_time
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
            fps_time = now
            cv2.putText(frame, f"FPS: {fps:.1f}", (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(
                frame,
                "Keys: [1]=Squat  [2]=Push-up  [r]=Reset  [q]=Quit",
                (20, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.imshow("Fitness Pose Coach (MediaPipe + OpenCV)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                count = 0
                stage = "up"
            elif key == ord("1") and time.time() - last_switch_ts > 0.3:
                exercise, count, stage = "squat", 0, "up"
                last_switch_ts = time.time()
            elif key == ord("2") and time.time() - last_switch_ts > 0.3:
                exercise, count, stage = "pushup", 0, "up"
                last_switch_ts = time.time()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
