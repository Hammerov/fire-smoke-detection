"""
make_test_image.py
Generates a synthetic test image with a fire-colored patch and a smoke-colored
patch, so you can verify the pipeline works without needing real footage.

Usage:
    python make_test_image.py
    python main.py --source test_image.jpg --method classical
"""
import cv2
import numpy as np

frame = np.full((480, 640, 3), (60, 60, 60), dtype=np.uint8)  # dark gray background

# Fire-colored patch (BGR: orange/red)
cv2.rectangle(frame, (100, 250), (250, 400), (10, 100, 230), -1)
cv2.rectangle(frame, (130, 220), (220, 260), (20, 140, 250), -1)

# Smoke-colored patch (grayish-white blob)
cv2.circle(frame, (450, 150), 70, (200, 200, 200), -1)
cv2.circle(frame, (480, 100), 50, (210, 210, 210), -1)

cv2.imwrite("test_image.jpg", frame)
print("Saved test_image.jpg")
