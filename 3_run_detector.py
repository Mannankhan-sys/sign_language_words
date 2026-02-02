"""
PHASE 3: REAL-TIME DETECTION
==============================
Opens your webcam, tracks hand landmarks in real-time,
feeds them into the trained LSTM model, and displays
the detected sign + confidence on screen.

REQUIRES:
    - model.keras          (from 2_train_model.py)
    - label_encoder.json   (from 2_train_model.py)

HOW TO USE:
    python 3_run_detector.py

CONTROLS:
    q — Quit
    c — Clear the sentence
"""

import cv2
import mediapipe as mp
import numpy as np
import json
import time
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIGURATION (must match previous scripts)
# ─────────────────────────────────────────────
SEQUENCE_LENGTH = 30
MODEL_PATH = "C:\\MyWorks\\projects\\sign_language_words\\my_custom_model.keras"
LABEL_PATH = "C:\\MyWorks\\projects\\sign_language_words\\label_encoder.json"
CONFIDENCE_THRESHOLD = 0.7   # Only show prediction if confidence > 70%
COOLDOWN_TIME = 2.0          # Seconds between predictions (prevents spam)

# ─────────────────────────────────────────────
# LOAD MODEL AND LABELS
# ─────────────────────────────────────────────
def load_model_and_labels():
    import tensorflow as tf

    if not __import__('os').path.exists(MODEL_PATH):
        print(f"[✗] Model not found at '{MODEL_PATH}'")
        print("    Run '2_train_model.py' first to train the model.")
        exit()

    if not __import__('os').path.exists(LABEL_PATH):
        print(f"[✗] Labels not found at '{LABEL_PATH}'")
        print("    Run '2_train_model.py' first.")
        exit()

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(LABEL_PATH, "r") as f:
        label_map = json.load(f)

    # Reverse the map: {0: "hello", 1: "thank_you", ...}
    idx_to_label = {v: k for k, v in label_map.items()}

    print(f"[✓] Model loaded from '{MODEL_PATH}'")
    print(f"[✓] {len(idx_to_label)} signs loaded: {list(idx_to_label.values())}")

    return model, idx_to_label


# ─────────────────────────────────────────────
# MEDIAPIPE SETUP
# ─────────────────────────────────────────────
mp_hands = mp.solutions.hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

# Custom drawing styles
LANDMARK_STYLE = mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3)
CONNECTION_STYLE = mp_draw.DrawingSpec(color=(0, 100, 255), thickness=2)


def extract_both_hands(results):
    """Same extraction logic as in data collection."""
    left_hand = [0.0] * 63
    right_hand = [0.0] * 63

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            label = handedness.classification[0].label
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
            if label == "Left":
                left_hand = landmarks
            else:
                right_hand = landmarks

    return left_hand + right_hand


def predict_sign(model, idx_to_label, sequence):
    """
    Takes a sequence of 30 frames and returns (sign, confidence).
    Returns None if confidence is below threshold.
    """
    input_data = np.array([sequence])  # shape: (1, 30, 126)
    prediction = model.predict(input_data, verbose=0)[0]

    max_idx = np.argmax(prediction)
    confidence = prediction[max_idx]

    if confidence >= CONFIDENCE_THRESHOLD:
        sign = idx_to_label[max_idx]
        return sign, float(confidence)

    return None, float(confidence)


def draw_ui(frame, detected_sign, confidence, sentence, hand_detected, fps):
    """Draws the full UI overlay on the frame."""
    h, w = frame.shape[:2]

    # ── Background panel at bottom ──
    cv2.rectangle(frame, (0, h - 160), (w, h), (30, 30, 30), -1)
    cv2.rectangle(frame, (0, h - 160), (w, h - 159), (0, 200, 200), 2)  # top border

    # ── Current detection ──
    if detected_sign:
        color = (0, 255, 100)
        cv2.putText(frame, f"Detected: {detected_sign.upper().replace('_', ' ')}",
                    (20, h - 125), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 3)
        cv2.putText(frame, f"Confidence: {confidence * 100:.1f}%",
                    (20, h - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
    else:
        color = (100, 100, 100)
        cv2.putText(frame, "Waiting for sign...",
                    (20, h - 115), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        if confidence > 0:
            cv2.putText(frame, f"Best confidence: {confidence * 100:.1f}% (need {CONFIDENCE_THRESHOLD * 100:.0f}%)",
                        (20, h - 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 1)

    # ── Sentence display ──
    sentence_text = " ".join(sentence) if sentence else "Your sentence appears here..."
    sentence_color = (255, 255, 255) if sentence else (80, 80, 80)
    cv2.putText(frame, f"Sentence: {sentence_text}",
                (20, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, sentence_color, 2)

    # ── Controls ──
    cv2.putText(frame, "[q] Quit   [c] Clear",
                (20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 1)

    # ── FPS counter (top right) ──
    cv2.putText(frame, f"FPS: {fps:.0f}", (w - 100, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 200), 2)

    # ── Hand status indicator (top left) ──
    hand_color = (0, 255, 100) if hand_detected else (0, 0, 200)
    hand_text = "Hand: Detected" if hand_detected else "Hand: Not Detected"
    cv2.putText(frame, hand_text, (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, hand_color, 2)

    # ── Recording progress bar (when collecting frames) ──
    return frame


def main():
    print("=" * 50)
    print("  SIGN LANGUAGE — REAL-TIME DETECTOR")
    print("=" * 50)

    # Load model
    print("\n  Loading model...\n")
    model, idx_to_label = load_model_and_labels()

    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[✗] Camera not found!")
        return

    print("\n  [✓] Camera opened. Perform signs in front of the camera.")
    print("  [✓] Hold each sign steady for ~1 second for best results.")
    print("  [✓] Press 'q' to quit, 'c' to clear sentence.\n")

    # ─── State variables ───
    sequence = []          # Collects 30 frames of landmarks
    sentence = []          # Accumulates detected words
    last_detection_time = 0
    last_detected_sign = None
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Flip for mirror effect (feels more natural)
        frame = cv2.flip(frame, 1)

        # Calculate FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time

        # ── Process frame with MediaPipe ──
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = mp_hands.process(rgb)

        hand_detected = results.multi_hand_landmarks is not None

        # Draw hand landmarks on frame
        if results.multi_hand_landmarks:
            for hand_lm in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_lm,
                                       mp.solutions.hands.HAND_CONNECTIONS,
                                       LANDMARK_STYLE, CONNECTION_STYLE)

        # ── Collect landmark sequence ──
        landmarks = extract_both_hands(results)
        sequence.append(landmarks)

        # Keep only the last SEQUENCE_LENGTH frames
        if len(sequence) > SEQUENCE_LENGTH:
            sequence = sequence[-SEQUENCE_LENGTH:]

        # ── Predict when we have enough frames ──
        detected_sign = None
        confidence = 0

        if len(sequence) == SEQUENCE_LENGTH:
            cooldown_passed = (curr_time - last_detection_time) >= COOLDOWN_TIME

            if cooldown_passed and hand_detected:
                sign, confidence = predict_sign(model, idx_to_label, sequence)

                if sign and sign != last_detected_sign:
                    detected_sign = sign
                    sentence.append(sign.replace("_", " "))
                    last_detection_time = curr_time
                    last_detected_sign = sign
                    print(f"  [✓] Detected: {sign} (confidence: {confidence * 100:.1f}%)")
                elif sign and sign == last_detected_sign:
                    # Same sign repeated — reset cooldown but don't add again
                    last_detection_time = curr_time
                else:
                    last_detected_sign = None  # Reset if no detection
            else:
                # Show last detected sign while on cooldown
                detected_sign = last_detected_sign

        # ── Draw UI ──
        frame = draw_ui(frame, detected_sign, confidence, sentence, hand_detected, fps)

        # Show frame
        cv2.imshow("Sign Language Detector", frame)

        # ── Key Controls ──
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            sentence = []
            last_detected_sign = None
            print("  [!] Sentence cleared.")

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    mp_hands.close()

    print("\n" + "=" * 50)
    print("  DETECTOR CLOSED")
    print("=" * 50)
    if sentence:
        final_sentence = " ".join(sentence)
        print(f"\n  Final sentence: {final_sentence}\n")


if __name__ == "__main__":
    main()
