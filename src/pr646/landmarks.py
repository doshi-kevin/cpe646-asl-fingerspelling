"""MediaPipe Hand Landmarker wrapper (landmark extraction only; no classification here)."""
import os, numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

MODEL = os.path.join(os.path.dirname(__file__), "..", "..", "models", "hand_landmarker.task")

class HandDetector:
    def __init__(self, conf=0.3):
        opts = vision.HandLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=os.path.abspath(MODEL)),
            num_hands=1, min_hand_detection_confidence=conf,
            running_mode=vision.RunningMode.IMAGE)
        self.det = vision.HandLandmarker.create_from_options(opts)

    def __call__(self, rgb):
        """rgb: HxWx3 uint8. Returns (21,3) array in pixel units (x,y,z all scaled by image width/height), plus handedness, or None."""
        h, w = rgb.shape[:2]
        res = self.det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not res.hand_landmarks: return None
        lm = res.hand_landmarks[0]
        pts = np.array([[p.x * w, p.y * h, p.z * w] for p in lm], dtype=np.float64)
        return pts, res.handedness[0][0].category_name
