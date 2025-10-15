#!/usr/bin/env python3
"""
Real-time emoji display using camera:
- Detects face expressions (smile, straight)
- Detects custom hand gestures using trained ML model
"""

import cv2
import mediapipe as mp
import numpy as np
import joblib

# =========================
# Load trained gesture model
# =========================
try:
    model = joblib.load('gesture_model.pkl')
    print("✅ Gesture model loaded successfully!")
except:
    print("⚠️ Warning: gesture_model.pkl not found. Only face detection will run.")
    model = None

# =========================
# Initialize MediaPipe
# =========================
mp_face_mesh = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# =========================
# Configuration
# =========================
SMILE_THRESHOLD = 0.35
WINDOW_WIDTH = 720
WINDOW_HEIGHT = 450
EMOJI_WINDOW_SIZE = (WINDOW_WIDTH, WINDOW_HEIGHT)

# =========================
# Load emoji images
# =========================
try:
    emojis = {
        "SMILING": cv2.imread("smile.jpg"),
        "STRAIGHT_FACE": cv2.imread("plain.png"),
        "CRY": cv2.imread("cry.jpg"),
        "DONE": cv2.imread("done.jpg"),
        "FU": cv2.imread("FU.jpg"),
        "HMM": cv2.imread("hmm.jpg"),
        "TO": cv2.imread("TO.jpg"),
        "YEAH": cv2.imread("yeah.jpg"),
    }

    # Check missing emojis
    for name, img in emojis.items():
        if img is None:
            raise FileNotFoundError(f"{name} image missing!")

    # Resize all emojis
    for key in emojis:
        emojis[key] = cv2.resize(emojis[key], EMOJI_WINDOW_SIZE)

except Exception as e:
    print("❌ Error loading emoji images!")
    print(f"Details: {e}")
    exit()

blank_emoji = np.zeros((EMOJI_WINDOW_SIZE[0], EMOJI_WINDOW_SIZE[1], 3), dtype=np.uint8)

# =========================
# Start webcam
# =========================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

cv2.namedWindow('Emoji Output', cv2.WINDOW_NORMAL)
cv2.namedWindow('Camera Feed', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Camera Feed', WINDOW_WIDTH, WINDOW_HEIGHT)
cv2.resizeWindow('Emoji Output', WINDOW_WIDTH, WINDOW_HEIGHT)
cv2.moveWindow('Camera Feed', 100, 100)
cv2.moveWindow('Emoji Output', WINDOW_WIDTH + 150, 100)

print("Controls:")
print("  Press 'q' to quit")
print("  Smile for smiling emoji")
print("  Use trained gestures for special emojis")

# =========================
# Initialize MediaPipe solutions
# =========================
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=0.5)
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)

# =========================
# Main loop
# =========================
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image_rgb.flags.writeable = False

    current_state = "STRAIGHT_FACE"

    # ---------- Hand gesture detection ----------
    results_hands = hands.process(image_rgb)
    if model is not None and results_hands.multi_hand_landmarks:
        for hand_landmarks in results_hands.multi_hand_landmarks:
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.append(lm.x)
                landmarks.append(lm.y)

            X = np.array(landmarks).reshape(1, -1)
            gesture_pred = model.predict(X)[0]

            current_state = gesture_pred.upper()
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # ---------- Face detection ----------
    if current_state == "STRAIGHT_FACE":
        results_face = face_mesh.process(image_rgb)
        if results_face.multi_face_landmarks:
            for face_landmarks in results_face.multi_face_landmarks:
                left_corner = face_landmarks.landmark[291]
                right_corner = face_landmarks.landmark[61]
                upper_lip = face_landmarks.landmark[13]
                lower_lip = face_landmarks.landmark[14]

                mouth_width = ((right_corner.x - left_corner.x) ** 2 + (right_corner.y - left_corner.y) ** 2) ** 0.5
                mouth_height = ((lower_lip.x - upper_lip.x) ** 2 + (lower_lip.y - upper_lip.y) ** 2) ** 0.5

                if mouth_width > 0:
                    ratio = mouth_height / mouth_width
                    if ratio > SMILE_THRESHOLD:
                        current_state = "SMILING"
                    else:
                        current_state = "STRAIGHT_FACE"

    # ---------- Select emoji ----------
    emoji_to_display = emojis.get(current_state, blank_emoji)
    emoji_name = current_state

    camera_frame_resized = cv2.resize(frame, (WINDOW_WIDTH, WINDOW_HEIGHT))
    cv2.putText(camera_frame_resized, f'STATE: {emoji_name}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(camera_frame_resized, 'Press "q" to quit', (10, WINDOW_HEIGHT - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.imshow('Camera Feed', camera_frame_resized)
    cv2.imshow('Emoji Output', emoji_to_display)

    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
