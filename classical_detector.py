"""
classical_detector.py
Color- and motion-based fire and smoke detection. No training or model
weights required -- works out of the box.

Approach
--------
Fire:  HSV color thresholding tuned to red/orange/yellow flame hues,
       lightly reinforced with motion (flames flicker) without requiring it,
       so a static flame at the start of a stream is still caught.
Smoke: Low-saturation, mid-to-high brightness (grayish/white) color range,
       combined with a low-edge-density cue (smoke is soft/blurred) and
       background-subtraction motion (smoke drifts/rises), since a gray
       cue alone is too easily confused with gray walls, roads, etc.
"""
import cv2
import numpy as np


class ClassicalFireSmokeDetector:
    def __init__(self, min_fire_area=400, min_smoke_area=800, use_motion=True):
        self.min_fire_area = min_fire_area
        self.min_smoke_area = min_smoke_area
        self.use_motion = use_motion
        self.bg_subtractor = (
            cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=40, detectShadows=False)
            if use_motion
            else None
        )

    @staticmethod
    def _fire_mask(hsv):
        # Two hue ranges (wraps around 0/180) to capture red-orange-yellow flame colors
        lower1 = np.array([0, 80, 150])
        upper1 = np.array([35, 255, 255])
        lower2 = np.array([160, 80, 150])
        upper2 = np.array([180, 255, 255])
        mask1 = cv2.inRange(hsv, lower1, upper1)
        mask2 = cv2.inRange(hsv, lower2, upper2)
        return cv2.bitwise_or(mask1, mask2)

    @staticmethod
    def _smoke_mask(hsv, gray):
        # Smoke: low saturation, mid-to-high brightness, grayish-white
        lower = np.array([0, 0, 120])
        upper = np.array([180, 60, 230])
        mask = cv2.inRange(hsv, lower, upper)

        # Texture cue: smoke regions are low-contrast / blurred, so
        # suppress areas with strong edges (likely not smoke)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 40, 120)
        edges_dilated = cv2.dilate(edges, None, iterations=2)
        low_edge_mask = cv2.bitwise_not(edges_dilated)
        return cv2.bitwise_and(mask, low_edge_mask)

    @staticmethod
    def _clean(mask, kernel_size=5):
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask

    def detect(self, frame):
        """
        Run detection on a single BGR frame.

        Returns
        -------
        list[dict]: each item is
            {"label": "fire" | "smoke", "box": (x, y, w, h), "confidence": float}
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        fire_mask = self._clean(self._fire_mask(hsv))
        smoke_mask = self._clean(self._smoke_mask(hsv, gray))

        if self.use_motion:
            motion_mask = self.bg_subtractor.apply(frame)
            motion_mask = cv2.dilate(motion_mask, None, iterations=2)

            # Smoke almost always drifts, so require motion confirmation
            smoke_mask = cv2.bitwise_and(smoke_mask, motion_mask)

            # Fire flickers, but don't require motion (a static flame in
            # frame 1 has no motion history yet) -- just add a motion-
            # confirmed boost on top of the raw color mask
            fire_motion_confirmed = cv2.bitwise_and(fire_mask, motion_mask)
            fire_mask = cv2.bitwise_or(fire_mask, fire_motion_confirmed)

        frame_area = frame.shape[0] * frame.shape[1]
        detections = []
        detections += self._contours_to_detections(fire_mask, "fire", self.min_fire_area, frame_area)
        detections += self._contours_to_detections(smoke_mask, "smoke", self.min_smoke_area, frame_area)
        return detections

    @staticmethod
    def _contours_to_detections(mask, label, min_area, frame_area, max_area_fraction=0.5):
        """
        Convert a binary mask into bounding-box detections.

        max_area_fraction guards against flat, uniformly-colored backgrounds
        (e.g. a plain gray wall or overcast sky) being mistaken for smoke --
        real fire/smoke plumes rarely fill more than half the frame.
        """
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        results = []
        max_area = frame_area * max_area_fraction
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area or area > max_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            # Crude confidence proxy from blob size; not a probability
            confidence = min(1.0, area / (min_area * 8))
            results.append(
                {"label": label, "box": (x, y, w, h), "confidence": round(confidence, 2)}
            )
        return results
