import numpy as np
import cv2

# Load one sample
data = np.load("C:\\MyWorks\\projects\\sign_language_words\\my_custom_dataset\\help\\0.npy")  # change sign if you want

# Window setup
W, H = 640, 480

# MediaPipe hand landmark connections
connections = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20)
]

for frame in data:
    canvas = np.zeros((H, W, 3), dtype=np.uint8)

    # Right hand starts at index 63
    hand = frame[63:]

    points = []
    for i in range(21):
        x = int(hand[i*3] * W)
        y = int(hand[i*3 + 1] * H)
        points.append((x, y))
        cv2.circle(canvas, (x, y), 4, (0, 255, 0), -1)

    # Draw connections
    for a, b in connections:
        cv2.line(canvas, points[a], points[b], (255, 255, 255), 2)

    cv2.imshow("Gesture Visualization", canvas)

    if cv2.waitKey(80) & 0xFF == 27:
        break

cv2.destroyAllWindows()
