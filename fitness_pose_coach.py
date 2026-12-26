# fitness_pose_coach.py
# Basic Fitness Pose Coach: Squats & Push-ups
# Uses MediaPipe Pose + OpenCV. Webcam-based rep counter with simple form feedback.

import argparse
import math
import time

import cv2
import numpy as np
import mediapipe as mp

# --- Utility math ---

def angle_between(a, b, c):
    """
    Returns the angle ABC (at point b) in degrees in [0, 180].
    a, b, c are (x, y) numpy arrays. Returns None if any is None.
    """
    if a is None or b is None or c is None:
        return None
    ba = a - b
    bc = c - b
    # Robust angle via atan2 of cross and dot
    cross = ba[0]*bc[1] - ba[1]*bc[0]
    dot = ba[0]*bc[0] + ba[1]*bc[1]
    ang = abs(math.degrees(math.atan2(abs(cross), dot)))
    # map to [0, 180]
    if ang > 180:
        ang = 360 - ang
    return ang

def get_lm_xy(landmarks, idx, w, h, min_vis=0.5):
    """
    Returns pixel (x, y) for a given pose landmark index if visible enough, else None.
    """
    lm = landmarks[idx]
    if lm.visibility is not None and lm.visibility < min_vis:
        return None
    return np.array([lm.x * w, lm.y * h], dtype=float)

# --- Pose landmark indices (MediaPipe) ---
# https://developers.google.com/mediapipe/solutions/vision/pose_landmarker (mapping consistent with mp.solutions.pose)
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW,    R_ELBOW    = 13, 14
L_WRIST,    R_WRIST    = 15, 16
L_HIP,      R_HIP      = 23, 24
L_KNEE,     R_KNEE     = 25, 26
L_ANKLE,    R_ANKLE    = 27, 28

# --- Exercise logic helpers ---

def squat_metrics(landmarks, w, h):
    """
    Returns knee_angle (min of left/right) for squat depth.
    """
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
    # Use whichever side is detected; prefer smaller (more flexed) angle
    knees = [x for x in [l_knee, r_knee] if x is not None]
    return min(knees) if knees else None

def pushup_metrics(landmarks, w, h):
    """
    Returns:
      elbow_angle (min of left/right) for rep counting,
      hip_line_angle (at hip) to check back straightness (approx).
    """
    # Elbow flexion for counting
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

    # Back straightness proxy: angle at hip (shoulder-hip-ankle). Near 180° is straighter.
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
    hip_angle = max(hips) if hips else None  # use the straighter side (larger angle)

    return elbow_angle, hip_angle

# --- Main app ---

def main():
    parser = argparse.ArgumentParser(description="Fitness Pose Coach (Squats & Push-ups)")
    parser.add_argument("--exercise", choices=["squat", "pushup"], default="squat",
                        help="Start mode (default: squat)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    args = parser.parse_args()

    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles
    mp_pose = mp.solutions.pose

    # Rep counting state
    exercise = args.exercise
    count = 0
    stage = "up"  # or "down"
    last_switch_ts = 0.0  # to debounce key mode switching

    # Thresholds (tweak to calibrate)
    SQUAT_DOWN = 80     # knee angle below => bottom
    SQUAT_UP = 160      # knee angle above => top/lockout
    PUSH_DOWN = 70      # elbow angle below => bottom
    PUSH_UP = 160       # elbow angle above => top/lockout
    HIP_STRAIGHT = 165  # hip angle ~ straight for push-ups

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:

        fps_time = time.time()
        fps = 0.0

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Could not read from camera. Exiting.")
                break

            h, w = frame.shape[:2]
            # MediaPipe expects RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = pose.process(rgb)
            rgb.flags.writeable = True
            frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            # Draw pose landmarks
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style())

            # Overlay panel
            panel_y = 40
            cv2.rectangle(frame, (10, 10), (360, 170), (0, 0, 0), thickness=-1)
            cv2.putText(frame, f"Mode: {exercise.upper()}  |  Reps: {count}",
                        (20, panel_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

            feedback = ""
            angle_display = None

            if results.pose_landmarks:
                lms = results.pose_landmarks.landmark

                if exercise == "squat":
                    knee_ang = squat_metrics(lms, w, h)
                    angle_display = ("Knee", knee_ang)

                    if knee_ang is not None:
                        # Simple feedback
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
                    elbow_ang, hip_ang = pushup_metrics(lms, w, h)
                    angle_display = ("Elbow", elbow_ang)

                    if elbow_ang is not None:
                        # Rep counting by elbow angle
                        if stage == "up" and elbow_ang < PUSH_DOWN:
                            stage = "down"
                        elif stage == "down" and elbow_ang > PUSH_UP:
                            stage = "up"
                            count += 1

                        # Feedback priorities
                        if hip_ang is not None and hip_ang < HIP_STRAIGHT:
                            feedback = "Keep back straight"
                        elif elbow_ang < PUSH_DOWN + 10:
                            feedback = "Depth OK"
                        elif elbow_ang > PUSH_UP - 5:
                            feedback = "Lock out at top"
                        else:
                            feedback = "Go lower"

            # Show angles & feedback
            y2 = panel_y + 35
            if angle_display is not None:
                name, ang = angle_display
                if ang is not None:
                    cv2.putText(frame, f"{name} angle: {ang:.0f}°",
                                (20, y2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,255,200), 2)
                else:
                    cv2.putText(frame, f"{name} angle: --",
                                (20, y2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)

            y3 = y2 + 35
            color = (0, 255, 0) if "OK" in feedback or "straight" not in feedback else (0, 255, 0)
            if feedback == "Keep back straight":
                color = (0, 200, 255)
            elif feedback in ("Go lower", "Lock out at top", "Stand tall at top"):
                color = (0, 255, 255)
            cv2.putText(frame, f"Feedback: {feedback if feedback else '--'}",
                        (20, y3), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            # FPS
            now = time.time()
            dt = now - fps_time
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
            fps_time = now
            cv2.putText(frame, f"FPS: {fps:.1f}", (20, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

            # Controls overlay
            cv2.putText(frame, "Keys: [1]=Squat  [2]=Push-up  [r]=Reset  [q]=Quit",
                        (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            cv2.imshow("Fitness Pose Coach (MediaPipe + OpenCV)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                count = 0
                stage = "up"
            elif key == ord('1'):
                # debounce switching to avoid accidental rapid flips
                if time.time() - last_switch_ts > 0.3:
                    exercise = "squat"
                    count = 0
                    stage = "up"
                    last_switch_ts = time.time()
            elif key == ord('2'):
                if time.time() - last_switch_ts > 0.3:
                    exercise = "pushup"
                    count = 0
                    stage = "up"
                    last_switch_ts = time.time()

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
