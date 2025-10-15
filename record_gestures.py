import cv2
import mediapipe as mp
import pandas as pd
import time

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Initialize MediaPipe Hands
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=1,
                       min_detection_confidence=0.5,
                       min_tracking_confidence=0.5)

# Initialize webcam
cap = cv2.VideoCapture(0)

# Columns for CSV (x, y of 21 landmarks)
columns = []
for i in range(21):
    columns += [f"x{i}", f"y{i}"]
columns.append("label")

# Create an empty DataFrame
data = pd.DataFrame(columns=columns)

print("✅ Press 's' to start saving frames for a gesture.")
print("✅ Press 'n' to move to the next gesture.")
print("✅ Press 'q' to quit and save data.")

gesture_label = input("Enter label for first gesture: ")
print(f"Recording gesture: {gesture_label}")

while cap.isOpened():
    success, image = cap.read()
    if not success:
        continue

    # Flip image for selfie view
    image = cv2.flip(image, 1)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.putText(image, f"Gesture: {gesture_label}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Gesture Recorder", image)

    key = cv2.waitKey(1)

    if key == ord('s') and results.multi_hand_landmarks:
        # Save current hand landmarks
        hand = results.multi_hand_landmarks[0]
        row = []
        for lm in hand.landmark:
            row.extend([lm.x, lm.y])
        row.append(gesture_label)
        data.loc[len(data)] = row
        print(f"Saved {len(data)} samples for {gesture_label}")

    elif key == ord('n'):
        # Move to next gesture
        gesture_label = input("Enter label for next gesture: ")
        print(f"Recording gesture: {gesture_label}")

    elif key == ord('q'):
        # Quit and save CSV
        break

# Save to CSV
data.to_csv("gesture_data.csv", index=False)
print("✅ Data saved to gesture_data.csv")

cap.release()
cv2.destroyAllWindows()
