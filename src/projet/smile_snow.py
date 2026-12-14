from pathlib import Path
from random import uniform
from time import monotonic

import cv2 as cv
import numpy as np


def head_shoulders_mask(shape, face):
    x, y, w, h = face
    center_x = x + w // 2
    shoulders_y = round(y + 1.4 * h)
    bottom = max(shape[0], shoulders_y + 1)

    mask = np.zeros(shape[:2], dtype=np.uint8)
    cv.ellipse(
        mask, (center_x, round(y + 0.43 * h)),
        (round(0.65 * w), round(0.72 * h)), 0, 0, 360, 255, -1,
    )
    shoulders = np.array([
        [center_x - 0.35 * w, y + 0.9 * h],
        [center_x + 0.35 * w, y + 0.9 * h],
        [center_x + 1.35 * w, shoulders_y],
        [center_x + 1.35 * w, bottom],
        [center_x - 1.35 * w, bottom],
        [center_x - 1.35 * w, shoulders_y],
    ]).round().astype(np.int32)
    cv.fillConvexPoly(mask, shoulders, 255)
    return mask


class SmileSnow:
    def __init__(self):
        cascades = Path(cv.data.haarcascades)
        self._faces = cv.CascadeClassifier(str(cascades / "haarcascade_frontalface_alt.xml"))
        self._smiles = cv.CascadeClassifier(str(cascades / "haarcascade_smile.xml"))
        if self._faces.empty() or self._smiles.empty():
            raise RuntimeError("Impossible de charger les cascades visage et sourire.")

        path = Path(__file__).resolve().parents[2] / "images" / "snowflake.png"
        flake = cv.imread(str(path), cv.IMREAD_UNCHANGED)
        if flake is None or flake.ndim != 3 or flake.shape[2] != 4:
            raise RuntimeError(f"Image de flocon RGBA introuvable ou invalide : {path}")
        self._flake_bgr = flake[:, :, :3].astype(np.float32)
        self._flake_alpha = flake[:, :, 3:4].astype(np.float32) / 255
        self._particles = [
            (uniform(-1.7, 1.7), uniform(0, 1), uniform(0.25, 0.6))
            for _ in range(36)
        ]
        self.reset()

    def reset(self):
        self._smiling_since = None

    def update(self, frame):
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        faces = self._faces.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
        if not len(faces):
            self.reset()
            return None

        face = max(faces, key=lambda box: box[2] * box[3])
        x, y, w, h = face
        mouth = gray[y + h // 2:y + h, x:x + w]
        smiles = self._smiles.detectMultiScale(mouth, scaleFactor=1.1, minNeighbors=18)
        if not len(smiles):
            self.reset()
            return None

        now = monotonic()
        if self._smiling_since is None:
            self._smiling_since = now
        if now - self._smiling_since > 1:
            return face
        return None

    def draw(self, frame, face):
        elapsed = monotonic() - self._smiling_since - 1
        mask = head_shoulders_mask(frame.shape, face)
        x, y, w, h = face
        center_x = x + w / 2

        for offset_x, start_y, speed in self._particles:
            position_y = (start_y + speed * elapsed) % 1
            self._draw_flake(
                frame, mask, round(center_x + offset_x * w),
                round(y + (-1.35 + 3.5 * position_y) * h),
            )

    def _draw_flake(self, frame, mask, center_x, center_y):
        height, width = self._flake_alpha.shape[:2]
        left, top = center_x - width // 2, center_y - height // 2
        x1, y1 = max(0, left), max(0, top)
        x2, y2 = min(frame.shape[1], left + width), min(frame.shape[0], top + height)
        if x1 >= x2 or y1 >= y2:
            return

        crop = np.s_[y1 - top:y2 - top, x1 - left:x2 - left]
        visible = mask[y1:y2, x1:x2] == 0
        alpha = self._flake_alpha[crop] * visible[:, :, None]
        roi = frame[y1:y2, x1:x2]
        roi[:] = self._flake_bgr[crop] * alpha + roi * (1 - alpha)
