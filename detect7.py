import cv2
import dlib
import numpy as np
from scipy.spatial import distance
import pygame
import time
import os
import math
import json
import matplotlib.pyplot as plt

# --- Constants (Default values) ---
EAR_THRESHOLD = 0.21
EYE_CLOSED_FRAMES = 25
MAR_THRESHOLD = 0.75
MOUTH_AREA_MIN = 1500 # Adjust if needed for your camera/distance
MOUTH_AREA_MAX = 25000 # Adjust if needed for your camera/distance
MOUTH_RATIO_THRESHOLD = 0.35 # Ratio of mouth height to width for yawning
YAWN_DETECTION_TIME = 0.5 # Duration (seconds) for a yawn to be considered
HEAD_TILT_THRESHOLD = 15 # Degrees from neutral for head tilt
HEAD_TILT_FRAMES = 20 # Number of frames for head tilt to be considered an alert
PITCH_UP_THRESHOLD = 20 # Degrees up from neutral pitch
PITCH_DOWN_THRESHOLD = -20 # Degrees down from neutral pitch
PITCH_UP_ALLOW = 3 # Seconds allowed for head up
PITCH_DOWN_ALLOW = 2 # Seconds allowed for head down
YAW_THRESHOLD = 20 # Degrees left/right from neutral yaw
YAW_ALLOW = 6 # Seconds allowed for head turned left/right

# Calibration state variables
calibration_frames = 0
calibration_ear_max = 0
calibration_mar_max = 0
calibration_pitch_sum = 0
calibration_roll_sum = 0
calibration_phase = 0 # 0: None, 1: EAR, 2: MAR, 3: Pitch/Roll
CALIBRATION_TOTAL_FRAMES = 60 # Number of frames for each calibration step

# --- Post-Calibration Graphing Variables ---
is_monitoring_for_graph = False
graph_start_time = 0
ear_data = []
mar_data = []
time_data = []
graph_saved = True # Set to True initially, False after calibration

# --- Alarm ---
ALARM_FILE = "alarm.wav"

head_tilt_counter = 0
head_tilt_alarm_on = False
pitch_up_start = None
pitch_down_start = None
pitch_alarm_on = False
NEUTRAL_PITCH = None # Will be set by calibration
yaw_left_start = None
yaw_right_start = None
yaw_alarm_on = False
NEUTRAL_ROLL = None # Will be set by calibration

# 3D model points (standard face model)
model_points = np.array([
    (0.0, 0.0, 0.0),             # Nose tip
    (0.0, -330.0, -65.0),        # Chin
    (-225.0, 170.0, -135.0),     # Left eye left corner
    (225.0, 170.0, -135.0),      # Right eye right corner
    (-150.0, -150.0, -125.0),     # Left mouth corner
    (150.0, -150.0, -125.0)      # Right mouth corner
], dtype="double")

def isRotationMatrix(R):
    Rt = np.transpose(R)
    shouldBeIdentity = np.dot(Rt, R)
    I = np.identity(3, dtype=R.dtype)
    n = np.linalg.norm(I - shouldBeIdentity)
    return n < 1e-6

def rotationMatrixToEulerAngles(R):
    assert(isRotationMatrix(R))
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6
    if not singular:
        x = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(-R[2, 0], sy)
        z = math.atan2(R[1, 0], R[0, 0])
    else: # Gimbal lock
        x = math.atan2(-R[1, 2], R[1, 1])
        y = math.atan2(-R[2, 0], sy)
        z = 0
    return np.array([x, y, z]) # Returns in radians

def calculate_pitch_from_landmarks(landmarks):
    # Using nose tip, chin, and bridge to calculate a simplified pitch
    nose_tip = np.array(landmarks[30]) # Nose Tip
    chin = np.array(landmarks[8])      # Chin
    nose_bridge = np.array(landmarks[27]) # Nose bridge (between eyes)

    # Vector from nose bridge to chin
    face_vertical = chin - nose_bridge
    # Vector from nose bridge to nose tip
    nose_vector = nose_tip - nose_bridge

    dot_product = np.dot(face_vertical, nose_vector)
    magnitude_face = np.linalg.norm(face_vertical)
    magnitude_nose = np.linalg.norm(nose_vector)

    if magnitude_face > 0 and magnitude_nose > 0:
        cos_angle = dot_product / (magnitude_face * magnitude_nose)
        cos_angle = np.clip(cos_angle, -1.0, 1.0) # Clamp to avoid floating point errors
        angle = np.arccos(cos_angle) # Angle in radians between the two vectors

        # Convert to degrees and adjust to represent typical pitch (0 for straight, positive for up, negative for down)
        pitch_degrees = np.degrees(angle) - 90
        # Refine sign based on nose tip's y-coordinate relative to nose bridge
        # If nose tip's y is less than nose bridge's y, it means head is tilted up (in image coords)
        if nose_tip[1] < nose_bridge[1]: # Nose tip is above bridge (smaller Y), means head tilted up
            pitch_degrees = abs(pitch_degrees)
        else: # Nose tip is below bridge (larger Y), means head tilted down
            pitch_degrees = -abs(pitch_degrees)
        return pitch_degrees
    return 0

# --- NEW FUNCTION: Save EAR/MAR Graph ---
def save_ear_mar_graph(time_ax, ear_ax, mar_ax):
    """Generates and saves a plot of EAR and MAR over time."""
    plt.figure(figsize=(10, 5))
    plt.plot(time_ax, ear_ax, label='Eye Aspect Ratio (EAR)', color='blue')
    plt.plot(time_ax, mar_ax, label='Mouth Aspect Ratio (MAR)', color='red')
    plt.title('EAR and MAR Post-Calibration (First 10 Seconds)')
    plt.xlabel('Time (seconds)')
    plt.ylabel('Ratio')
    plt.grid(True)
    plt.legend()
    plt.ylim(0, 1.0) # Set a fixed y-axis for better comparison
    
    graph_filename = "EAR_MAR_Post_Calibration_Graph.png"
    plt.savefig(graph_filename)
    plt.close() # Close the plot to free memory
    print(f"Graph saved as {graph_filename}")


# Initialize Pygame mixer for alarm
pygame.mixer.init()
if os.path.exists(ALARM_FILE):
    pygame.mixer.music.load(ALARM_FILE)
else:
    print(f"Warning: Alarm file '{ALARM_FILE}' not found at {os.path.abspath(ALARM_FILE)}")

# Initialize Dlib face detector and landmark predictor
detector = dlib.get_frontal_face_detector()
try:
    predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
except Exception as e:
    print(f"Error loading shape predictor: {e}")
    print("Make sure 'shape_predictor_68_face_landmarks.dat' is in the same directory as main.py.")
    exit()

# Function to calculate Eye Aspect Ratio (EAR)
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# Function to calculate Mouth Aspect Ratio (MAR)
def mouth_aspect_ratio(mouth):
    A = distance.euclidean(mouth[2], mouth[10]) # 51-59 vertical
    B = distance.euclidean(mouth[4], mouth[8]) # 53-57 vertical
    C = distance.euclidean(mouth[0], mouth[6]) # 49-55 horizontal
    return (A + B) / (2.0 * C)

# Function to calculate mouth area using convex hull
def calculate_mouth_area(mouth_points):
    mouth_points_np = np.array(mouth_points, dtype=np.int32)
    # Ensure points are structured as (N, 1, 2) for contourArea
    hull = cv2.convexHull(mouth_points_np.reshape(-1, 1, 2))
    return cv2.contourArea(hull)

# Function to play alarm sound
def play_alarm(is_yawn=False):
    try:
        if not pygame.mixer.music.get_busy():
            pygame.mixer.music.set_volume(0.3 if is_yawn else 1.0) # Yawn alarm softer
            pygame.mixer.music.play()
    except Exception as e:
        print(f"Error playing alarm: {e}")

# Initialize video capture (0 for default webcam)
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open video device.")
    exit()

# Counters and flags for detection logic
eye_closed_counter = 0
eye_alarm_on = False
yawn_alarm_on = False
yawn_start_time = 0 # To track duration of yawn

# Debug info flag
show_debug_info = True

# Variables to store last calculated metrics
last_ear = 0.0
last_mar = 0.0
last_mouth_area = 0.0
last_mouth_ratio = 0.0
last_pitch = 0.0
last_yaw = 0.0
last_roll = 0.0

print("Driver Fatigue Detection System Started")
print("Controls:")
print("- Press 'c' to start calibration")
print("- Press 'd' to toggle debug info")
print("- Press 'q' to quit")

# --- Main loop ---
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame. Exiting...")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray, 0)

    calibration_message = ""
    # Default values for status update if no face
    current_ear = 0.0
    current_mar = 0.0
    current_mouth_area = 0.0
    current_mouth_ratio = 0.0
    current_pitch = 0.0
    current_yaw = 0.0
    current_roll = 0.0
    current_eye_alarm = False
    current_yawn_alarm = False
    current_pitch_alarm = False
    current_yaw_alarm = False
    current_head_tilt_alarm = False

    if faces:
        face = faces[0] # Assume only one face for simplicity
        landmarks = predictor(gray, face)
        landmarks = [(p.x, p.y) for p in landmarks.parts()]

        left_eye = landmarks[42:48]
        right_eye = landmarks[36:42]
        mouth = landmarks[48:68]

        current_ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0
        current_mar = mouth_aspect_ratio(mouth)
        current_mouth_area = calculate_mouth_area(mouth)
        mouth_width = distance.euclidean(mouth[0], mouth[6])
        mouth_height = (distance.euclidean(mouth[2], mouth[10]) + distance.euclidean(mouth[4], mouth[8])) / 2
        current_mouth_ratio = mouth_height / mouth_width if mouth_width > 0 else 0

        # Pose Estimation
        image_points = np.array([
            landmarks[30], # Nose tip
            landmarks[8],  # Chin
            landmarks[36], # Left eye left corner
            landmarks[45], # Right eye right corner
            landmarks[48], # Left mouth corner
            landmarks[54]  # Right mouth corner
        ], dtype="double")

        size = frame.shape
        focal_length = size[1]
        center = (size[1] / 2, size[0] / 2)
        camera_matrix = np.array([[focal_length, 0, center[0]], [0, focal_length, center[1]], [0, 0, 1]], dtype="double")
        dist_coeffs = np.zeros((4, 1))

        (success, rotation_vector, translation_vector) = cv2.solvePnP(model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        euler_angles = rotationMatrixToEulerAngles(rotation_matrix)

        # Combine landmark-based and PnP-based pitch for robustness
        pitch_landmark = calculate_pitch_from_landmarks(landmarks)
        pitch_pnp = np.degrees(euler_angles[0]) # Pitch from PnP
        current_pitch = (pitch_landmark + pitch_pnp) / 2.0 # Average them

        current_yaw = np.degrees(euler_angles[1]) # Yaw from PnP
        current_roll = np.degrees(euler_angles[2]) # Roll from PnP

        # Draw landmarks and bounding box
        for (x_l, y_l) in landmarks:
            cv2.circle(frame, (x_l, y_l), 1, (0, 255, 0), -1)
        (x, y, w, h) = (face.left(), face.top(), face.width(), face.height())
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

    # --- Calibration Phase ---
    if calibration_phase > 0:
        if not faces:
            calibration_message = "No face detected for calibration. Please ensure your face is visible."
        else:
            if calibration_phase == 1: # EAR Calibration
                calibration_ear_max = max(calibration_ear_max, current_ear)
                calibration_frames += 1
                calibration_message = f"Calibrating EAR: Keep eyes WIDE OPEN. Max EAR: {calibration_ear_max:.2f} ({calibration_frames}/{CALIBRATION_TOTAL_FRAMES})"
                if calibration_frames >= CALIBRATION_TOTAL_FRAMES:
                    # Set threshold slightly below max open to detect actual blinks/drowsiness
                    EAR_THRESHOLD = calibration_ear_max * 0.75
                    print(f"EAR Calibration complete. Personalized EAR_THRESHOLD: {EAR_THRESHOLD:.2f}")
                    calibration_phase = 2
                    calibration_frames = 0
                    calibration_mar_max = 0
            elif calibration_phase == 2: # MAR Calibration
                calibration_mar_max = max(calibration_mar_max, current_mar)
                calibration_frames += 1
                calibration_message = f"Calibrating MAR: Perform a few NATURAL YAWNS. Max MAR: {calibration_mar_max:.2f} ({calibration_frames}/{CALIBRATION_TOTAL_FRAMES})"
                if calibration_frames >= CALIBRATION_TOTAL_FRAMES:
                    # Set threshold slightly below max yawn to detect actual yawns
                    MAR_THRESHOLD = calibration_mar_max * 0.85
                    print(f"MAR Calibration complete. Personalized MAR_THRESHOLD: {MAR_THRESHOLD:.2f}")
                    calibration_phase = 3
                    calibration_frames = 0
                    calibration_pitch_sum = 0
                    calibration_roll_sum = 0
            elif calibration_phase == 3: # Pitch/Roll Calibration
                calibration_pitch_sum += current_pitch
                calibration_roll_sum += current_roll
                calibration_frames += 1
                calibration_message = f"Calibrating Head Pose: Sit straight, look ahead. {calibration_frames}/{CALIBRATION_TOTAL_FRAMES}"
                if calibration_frames >= CALIBRATION_TOTAL_FRAMES:
                    NEUTRAL_PITCH = calibration_pitch_sum / CALIBRATION_TOTAL_FRAMES
                    NEUTRAL_ROLL = calibration_roll_sum / CALIBRATION_TOTAL_FRAMES
                    print(f"Pitch/Roll Calibration complete. Neutral Pitch: {NEUTRAL_PITCH:.2f}, Neutral Roll: {NEUTRAL_ROLL:.2f}")
                    calibration_phase = 0 # Calibration finished!
                    
                    # --- TRIGGER GRAPHING ---
                    is_monitoring_for_graph = True
                    graph_saved = False
                    graph_start_time = time.time()
                    print("Calibration complete. Monitoring EAR/MAR for 10 seconds to generate graph.")


        cv2.putText(frame, calibration_message, (10, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Driver Fatigue Detection", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        continue # Skip normal detection if in calibration

    # --- Post-Calibration Graphing Logic ---
    if is_monitoring_for_graph:
        elapsed_time = time.time() - graph_start_time
        if elapsed_time <= 10.0:
            # Collect data for 10 seconds
            if faces: # Only collect data if a face is present
                ear_data.append(current_ear)
                mar_data.append(current_mar)
                time_data.append(elapsed_time)
            # Display monitoring status on screen
            cv2.putText(frame, f"Graphing in: {10 - elapsed_time:.1f}s", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        elif not graph_saved:
            # Time is up, generate and save the graph
            if ear_data: # Ensure there is data to plot
                save_ear_mar_graph(time_data, ear_data, mar_data)
            else:
                print("No face detected during the 10s monitoring period. Graph not generated.")
            is_monitoring_for_graph = False
            graph_saved = True


    # --- Detection Logic (only runs if calibration is complete) ---
    if calibration_phase != 0 or NEUTRAL_PITCH is None or NEUTRAL_ROLL is None:
        cv2.putText(frame, "Press 'c' to calibrate system before detection starts.", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Driver Fatigue Detection", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            # --- RESET GRAPHING AND CALIBRATION ---
            is_monitoring_for_graph = False
            graph_saved = True # Reset graph state
            ear_data.clear()
            mar_data.clear()
            time_data.clear()
            
            calibration_phase = 1 # Start calibration from EAR
            calibration_frames = 0
            calibration_ear_max = 0
            calibration_mar_max = 0
            calibration_pitch_sum = 0
            calibration_roll_sum = 0
            print("Starting calibration sequence...")
        continue

    if faces: # Re-check if face is still detected after initial check
        # Drowsiness detection
        if current_ear < EAR_THRESHOLD:
            eye_closed_counter += 1
        else:
            eye_closed_counter = max(0, eye_closed_counter - 2) # Reduce counter faster

        current_eye_alarm = False
        if eye_closed_counter > EYE_CLOSED_FRAMES:
            cv2.putText(frame, "DROWSINESS ALERT!", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            if not eye_alarm_on:
                play_alarm(is_yawn=False)
                eye_alarm_on = True
                print(f"DROWSINESS ALERT - EAR: {current_ear:.2f}")
            current_eye_alarm = True
        else:
            eye_alarm_on = False

        # Yawn detection
        is_yawning = (
            current_mar > MAR_THRESHOLD and
            MOUTH_AREA_MIN < current_mouth_area < MOUTH_AREA_MAX and
            current_mouth_ratio > MOUTH_RATIO_THRESHOLD and
            mouth_width > 50 # Ensure mouth is open wide enough
        )

        current_yawn_alarm = False
        if is_yawning:
            if yawn_start_time == 0:
                yawn_start_time = time.time()
            elif time.time() - yawn_start_time >= YAWN_DETECTION_TIME:
                cv2.putText(frame, "YAWN DETECTED!", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                if not yawn_alarm_on:
                    play_alarm(is_yawn=True)
                    yawn_alarm_on = True
                    print(f"YAWN DETECTED - MAR: {current_mar:.2f}")
                current_yawn_alarm = True
        else:
            yawn_start_time = 0
            yawn_alarm_on = False

        # Head Pose Alerts
        current_time = time.time()
        current_pitch_alarm = False
        current_yaw_alarm = False
        current_head_tilt_alarm = False

        # Pitch (Head Up/Down)
        if NEUTRAL_PITCH is not None:
            relative_pitch = current_pitch - NEUTRAL_PITCH
            if relative_pitch > PITCH_UP_THRESHOLD:
                if pitch_up_start is None: pitch_up_start = current_time
                if current_time - pitch_up_start > PITCH_UP_ALLOW:
                    cv2.putText(frame, "HEAD UP ALERT!", (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    if not pitch_alarm_on:
                        play_alarm(is_yawn=False)
                        pitch_alarm_on = True
                        print(f"HEAD UP ALERT - Pitch: {current_pitch:.2f}")
                    current_pitch_alarm = True
            else: pitch_up_start = None

            if relative_pitch < PITCH_DOWN_THRESHOLD:
                if pitch_down_start is None: pitch_down_start = current_time
                if current_time - pitch_down_start > PITCH_DOWN_ALLOW:
                    cv2.putText(frame, "HEAD DOWN ALERT!", (10, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    if not pitch_alarm_on:
                        play_alarm(is_yawn=False)
                        pitch_alarm_on = True
                        print(f"HEAD DOWN ALERT - Pitch: {current_pitch:.2f}")
                    current_pitch_alarm = True
            else: pitch_down_start = None

            if (pitch_up_start is None and pitch_down_start is None): pitch_alarm_on = False
        else: # If neutral pitch not calibrated
            cv2.putText(frame, "Pitch: Not Calibrated", (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 1)

        # Yaw (Looking Left/Right)
        if current_yaw > YAW_THRESHOLD: # Looking Right
            if yaw_right_start is None: yaw_right_start = current_time
            if current_time - yaw_right_start > YAW_ALLOW:
                cv2.putText(frame, "LOOKING RIGHT ALERT!", (10, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                if not yaw_alarm_on:
                    play_alarm(is_yawn=False)
                    yaw_alarm_on = True
                    print(f"LOOKING RIGHT ALERT - Yaw: {current_yaw:.2f}")
                current_yaw_alarm = True
        else: yaw_right_start = None

        if current_yaw < -YAW_THRESHOLD: # Looking Left
            if yaw_left_start is None: yaw_left_start = current_time
            if current_time - yaw_left_start > YAW_ALLOW:
                cv2.putText(frame, "LOOKING LEFT ALERT!", (10, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                if not yaw_alarm_on:
                    play_alarm(is_yawn=False)
                    yaw_alarm_on = True
                    print(f"LOOKING LEFT ALERT - Yaw: {current_yaw:.2f}")
                current_yaw_alarm = True
        else: yaw_left_start = None
        if (yaw_left_start is None and yaw_right_start is None): yaw_alarm_on = False

        # Roll (Head Tilt)
        if NEUTRAL_ROLL is not None:
            relative_roll = current_roll - NEUTRAL_ROLL
            if abs(relative_roll) > HEAD_TILT_THRESHOLD:
                head_tilt_counter += 1
            else:
                head_tilt_counter = max(0, head_tilt_counter - 2) # Reduce counter faster
            if head_tilt_counter > HEAD_TILT_FRAMES:
                cv2.putText(frame, "HEAD TILT ALERT!", (10, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                if not head_tilt_alarm_on:
                    play_alarm(is_yawn=False)
                    head_tilt_alarm_on = True
                    print(f"HEAD TILT ALERT - Roll: {current_roll:.2f}")
                current_head_tilt_alarm = True
            else: head_tilt_alarm_on = False
        else: # If neutral roll not calibrated
            cv2.putText(frame, "Roll: Not Calibrated", (10, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 1)

        # Visualize eye and mouth
        eye_color = (0, 255, 0) if current_ear >= EAR_THRESHOLD else (0, 0, 255)
        mouth_color = (0, 255, 0) if not is_yawning else (0, 0, 255) # Red if yawning

        for (x_l, y_l) in left_eye + right_eye: cv2.circle(frame, (int(x_l), int(y_l)), 2, eye_color, -1)
        for (x_l, y_l) in mouth: cv2.circle(frame, (int(x_l), int(y_l)), 2, mouth_color, -1)
        cv2.polylines(frame, [np.array(left_eye, dtype=np.int32)], True, eye_color, 1)
        cv2.polylines(frame, [np.array(right_eye, dtype=np.int32)], True, eye_color, 1)
        cv2.polylines(frame, [np.array(mouth, dtype=np.int32)], True, mouth_color, 1)

        # Display metrics on frame
        cv2.putText(frame, f"EAR: {current_ear:.2f}", (frame.shape[1] - 300, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, eye_color, 2)
        cv2.putText(frame, f"MAR: {current_mar:.2f}", (frame.shape[1] - 300, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, mouth_color, 2)
        cv2.putText(frame, f"Mouth Area: {current_mouth_area:.0f}", (frame.shape[1] - 300, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"Mouth Ratio: {current_mouth_ratio:.2f}", (frame.shape[1] - 300, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"Pitch: {current_pitch:.2f} deg", (frame.shape[1] - 300, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(frame, f"Yaw: {current_yaw:.2f} deg", (frame.shape[1] - 300, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(frame, f"Roll: {current_roll:.2f} deg", (frame.shape[1] - 300, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

        if show_debug_info:
            cv2.putText(frame, f"EAR Thresh: {EAR_THRESHOLD:.2f}", (10, frame.shape[0] - 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            cv2.putText(frame, f"MAR Thresh: {MAR_THRESHOLD:.2f}", (10, frame.shape[0] - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            cv2.putText(frame, f"Head Tilt Thresh: {HEAD_TILT_THRESHOLD:.2f}", (10, frame.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            if NEUTRAL_PITCH is not None:
                cv2.putText(frame, f"Neutral P: {NEUTRAL_PITCH:.2f}", (frame.shape[1] - 300, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            if NEUTRAL_ROLL is not None:
                cv2.putText(frame, f"Neutral R: {NEUTRAL_ROLL:.2f}", (frame.shape[1] - 300, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            cv2.putText(frame, f"Press 'd' for debug, 'c' to recalibrate", (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    cv2.imshow("Driver Fatigue Detection", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('d'):
        show_debug_info = not show_debug_info
    elif key == ord('c'):
        # --- RESET GRAPHING AND CALIBRATION ---
        is_monitoring_for_graph = False
        graph_saved = True # Reset graph state
        ear_data.clear()
        mar_data.clear()
        time_data.clear()
        
        # Trigger recalibration
        calibration_phase = 1 # Reset calibration state to restart from EAR
        calibration_frames = 0
        calibration_ear_max = 0
        calibration_mar_max = 0
        calibration_pitch_sum = 0
        calibration_roll_sum = 0
        print("Starting recalibration sequence...")

cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()
print("Driver Fatigue Detection System Stopped")
