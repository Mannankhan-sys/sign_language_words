"""
CUSTOM GESTURE RECORDING
=========================
Record YOUR OWN gestures for each sign.
You don't need to know "real" sign language — just make up
consistent hand movements for each word.

HOW IT WORKS:
1. For each sign, you'll see a prompt on screen
2. Make up ANY hand gesture you want for that sign
3. Repeat the same gesture 30 times
4. The model learns YOUR custom gestures

EXAMPLES:
    "hello" → wave your hand
    "yes" → thumbs up
    "no" → shake your index finger
    "water" → drinking motion
    "food" → hand to mouth
    etc.

Just be CONSISTENT — do the same gesture each time for the same word.

HOW TO USE:
    python record_my_gestures.py
"""

import cv2
import mediapipe as mp
import numpy as np
import os
import time

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
SIGNS = [
    "hello", "thank_you", "please", "yes",
    "no", "bad", "help", "water",
     
]

# Suggested gestures (you can ignore these and do whatever you want!)
GESTURE_SUGGESTIONS = {
    "hello": "Wave your hand side to side",
    "thank_you": "Hand to chest, then forward",
    "please": "Rub chest in circular motion",
    "sorry": "Fist on chest in circular motion",
    "yes": "Thumbs up",
    "no": "Shake index finger left-right",
    "good": "Thumbs up",
    "bad": "Thumbs down",
    "help": "Raise one hand up high",
    "water": "Make drinking motion",
    "food": "Hand to mouth",
    "name": "Point to yourself",
    "how": "Hold hands together, palms up",
    "what": "Shrug shoulders, hands open",
    "where": "Point around with index finger",
    "love": "Cross hands over heart",
    "family": "Make F with hand (thumb+index)",
    "student": "Point to head",
    "teacher": "Salute gesture",
    "pakistan": "Make P with hand or wave flag motion"
}

SAMPLES_PER_SIGN = 30      # Record 30 samples per sign
SEQUENCE_LENGTH = 30       # 30 frames per sample
DATA_DIR = "C:\\MyWorks\\projects\\sign_language_words\\my_custom_dataset"  # Where to save the dataset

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


def extract_both_hands(results):
    """Same as in training scripts."""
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


def count_existing_samples(sign):
    """Count how many samples exist for a sign."""
    path = os.path.join(DATA_DIR, sign)
    if not os.path.exists(path):
        return 0
    return len([f for f in os.listdir(path) if f.endswith(".npy")])


def record_sign(sign, cap):
    """Record samples for one sign."""
    os.makedirs(os.path.join(DATA_DIR, sign), exist_ok=True)
    existing = count_existing_samples(sign)

    if existing >= SAMPLES_PER_SIGN:
        print(f"  [DONE] '{sign}' already has {existing} samples. Skipping.")
        return

    remaining = SAMPLES_PER_SIGN - existing
    suggestion = GESTURE_SUGGESTIONS.get(sign, "Make any gesture you want!")

    print(f"\n{'=' * 60}")
    print(f"  RECORDING: {sign.upper()}")
    print(f"{'=' * 60}")
    print(f"  Suggestion: {suggestion}")
    print(f"  Already recorded: {existing} | Need: {remaining} more")
    print(f"\n  Press SPACE when ready to start recording...")
    print(f"  (Or press 's' to skip this sign)")
    print(f"{'=' * 60}\n")

    # Wait for user to press space
    while True:
        ret, frame = cap.read()
        if not ret:
            return

        frame = cv2.flip(frame, 1)

        # Display instructions
        cv2.putText(frame, f"Sign: {sign.upper()}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
        cv2.putText(frame, suggestion, (30, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(frame, f"Samples: {existing}/{SAMPLES_PER_SIGN}", (30, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100, 255, 100), 2)
        cv2.putText(frame, "Press SPACE to start | 's' to skip", (30, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

        cv2.imshow("Record Your Gestures", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):  # Space bar
            break
        elif key == ord('s'):  # Skip
            print(f"  [SKIPPED] '{sign}'")
            return
        elif key == ord('q'):  # Quit entirely
            return

    # Record samples
    for sample_idx in range(existing, SAMPLES_PER_SIGN):
        # 3-second countdown
        for countdown in range(3, 0, -1):
            ret, frame = cap.read()
            if not ret:
                return
            frame = cv2.flip(frame, 1)

            cv2.putText(frame, f"Get Ready... {countdown}", (150, 250),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 255, 255), 5)
            cv2.putText(frame, f"Sign: {sign.upper()}", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            cv2.putText(frame, suggestion, (30, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

            cv2.imshow("Record Your Gestures", frame)
            cv2.waitKey(1000)

        # Collect 30 frames
        sequence = []
        for frame_idx in range(SEQUENCE_LENGTH):
            ret, frame = cap.read()
            if not ret:
                return

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = mp_hands.process(rgb)

            # Draw landmarks
            if results.multi_hand_landmarks:
                for hand_lm in results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(
                        frame, hand_lm,
                        mp.solutions.hands.HAND_CONNECTIONS,
                        mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2),
                        mp_draw.DrawingSpec(color=(0, 0, 255), thickness=4)
                    )

            # Extract landmarks
            landmarks = extract_both_hands(results)
            sequence.append(landmarks)

            # Progress bar
            progress = int((frame_idx / SEQUENCE_LENGTH) * 100)
            bar_width = int((frame_idx / SEQUENCE_LENGTH) * 500)
            cv2.rectangle(frame, (30, 400), (530, 450), (50, 50, 50), -1)
            cv2.rectangle(frame, (30, 400), (30 + bar_width, 450), (0, 255, 100), -1)
            cv2.putText(frame, f"Recording... {progress}%", (200, 435),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            cv2.putText(frame, f"Sample {sample_idx + 1}/{SAMPLES_PER_SIGN}", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            cv2.putText(frame, f"Sign: {sign.upper()}", (30, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

            cv2.imshow("Record Your Gestures", frame)
            cv2.waitKey(1)

        # Save
        filepath = os.path.join(DATA_DIR, sign, f"{sample_idx}.npy")
        np.save(filepath, np.array(sequence))

        # Brief pause between samples
        time.sleep(0.5)

    print(f"  [✓] Recorded {SAMPLES_PER_SIGN} samples for '{sign}'")


def main():
    print("=" * 60)
    print("  CUSTOM GESTURE RECORDING")
    print("=" * 60)
    print("\n  You're going to create YOUR OWN sign language!")
    print("  Make up any gesture you want for each word.")
    print("  Just be consistent — repeat the same motion each time.\n")
    print("  Controls:")
    print("    SPACE — Start recording a sign")
    print("    s     — Skip this sign")
    print("    q     — Quit entirely\n")
    print("=" * 60)

    input("\n  Press ENTER to begin...")

    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[✗] Camera not found!")
        return

    # Record each sign
    for sign in SIGNS:
        record_sign(sign, cap)

    cap.release()
    cv2.destroyAllWindows()
    mp_hands.close()

    # Summary
    print("\n" + "=" * 60)
    print("  RECORDING COMPLETE")
    print("=" * 60 + "\n")

    total = 0
    for sign in SIGNS:
        count = count_existing_samples(sign)
        total += count
        bar = "█" * int(count / SAMPLES_PER_SIGN * 20) if count > 0 else ""
        print(f"    {sign:>12} : {bar:<20} {count}/{SAMPLES_PER_SIGN}")

    print(f"\n  Total samples recorded: {total}")
    print(f"  Dataset saved in: {os.path.abspath(DATA_DIR)}/")
    print(f"\n  Next steps:")
    print(f"    1. Update 2_train_model.py to use '{DATA_DIR}' instead of 'dataset'")
    print(f"    2. Run: python 2_train_model.py")
    print(f"    3. Run: python 3_run_detector.py")
    print(f"\n  Your model will now recognize YOUR custom gestures!\n")


if __name__ == "__main__":
    main()
