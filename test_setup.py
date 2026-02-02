import sys
import cv2
import numpy as np

print("=" * 45)
print("  SIGN LANGUAGE PROJECT - SETUP DIAGNOSTIC")
print("=" * 45)

# 1. Version Check
print(f"\n[1] Python Version    : {sys.version.split()[0]}")
print(f"[2] NumPy Version     : {np.__version__}")
print(f"[3] OpenCV Version    : {cv2.__version__}")

# 2. MediaPipe Check
try:
    import mediapipe as mp
    print(f"[4] MediaPipe Version : {mp.__version__}")
    print("[✓] MediaPipe imported successfully\n")
except ImportError as e:
    print(f"[✗] MediaPipe import FAILED: {e}\n")
    sys.exit()

# 3. Hand Landmark Model Check
try:
    mp_hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    print("[✓] Hand Landmark Model loaded successfully")
    mp_hands.close()
except Exception as e:
    print(f"[✗] Hand Model FAILED: {e}")
    sys.exit()

# 4. Webcam Check
print("\n--- Webcam Detection ---")
found_camera = False
for i in range(3):  # checks index 0, 1, 2
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            h, w = frame.shape[:2]
            print(f"[✓] Camera found at index {i} — Resolution: {w}x{h}")
            found_camera = True
            cap.release()
            break
    cap.release()

if not found_camera:
    print("[✗] No camera found. Check your webcam connection.")
    sys.exit()

# 5. Full Pipeline Test (Camera → MediaPipe → Landmarks)
print("\n--- Full Pipeline Test ---")
print("Hold your hand in front of the camera...")
print("(Testing for 5 seconds, then auto-closing)\n")

import time

cap = cv2.VideoCapture(i)
mp_hands = mp.solutions.hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

start = time.time()
hand_detected = False

while time.time() - start < 20:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = mp_hands.process(rgb)

    if results.multi_hand_landmarks:
        hand_detected = True
        for hand_landmarks in results.multi_hand_landmarks:
            # Count landmarks detected
            landmark_count = len(hand_landmarks.landmark)
            print(f"[✓] Hand detected! Landmarks captured: {landmark_count}")

            # Print first 5 landmark coordinates as sample
            print("    Sample landmarks (x, y, z):")
            for idx in range(5):
                lm = hand_landmarks.landmark[idx]
                print(f"      Landmark {idx}: ({lm.x:.3f}, {lm.y:.3f}, {lm.z:.3f})")
        break  # stop after first successful detection

    # Show live feed
    cv2.imshow("Diagnostic - Hold your hand!", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
mp_hands.close()

# 6. Final Summary
print("\n" + "=" * 45)
if hand_detected:
    print("  ✅ ALL CHECKS PASSED — YOU'RE READY TO BUILD!")
else:
    print("  ⚠️  Setup OK but no hand detected in 5 sec.")
    print("      Try again with better lighting / closer hand.")
print("=" * 45)