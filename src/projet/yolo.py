from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import cv2 as cv
import numpy as np


def post_process(img, outputs, conf):
    height, width = img.shape[:2]
    scale = np.array([width, height, width, height])
    boxes = []
    confidences = []
    class_ids = []

    for output in outputs:
        scores = output[5:]
        class_id = int(np.argmax(scores))
        confidence = float(scores[class_id])
        if confidence > conf:
            x, y, w, h = output[:4] * scale
            boxes.append([int(x - w / 2), int(y - h / 2), int(w), int(h)])
            confidences.append(confidence)
            class_ids.append(class_id)

    indices = cv.dnn.NMSBoxes(boxes, confidences, conf, 0.4)
    return [(boxes[i], class_ids[i], confidences[i]) for i in np.asarray(indices).ravel()]


class YoloDetector:
    """Détection YOLOv3 inspirée de l'exemple yolo3.py de https://opencv-tutorial.readthedocs.io/en/latest/yolo/yolo.html."""

    def __init__(self):
        model_dir = Path(__file__).resolve().parents[2] / "models" / "yolo"
        config = model_dir / "yolov3.cfg"
        weights = model_dir / "yolov3.weights"
        if not weights.is_file():
            raise FileNotFoundError(f"Poids YOLOv3 manquants : {weights}")

        self.classes = (model_dir / "coco.names").read_text(encoding="utf-8").splitlines()
        self.colors = np.random.default_rng(42).integers(0, 256, (len(self.classes), 3))
        self.net = cv.dnn.readNetFromDarknet(str(config), str(weights))
        self.net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
        self.output_layers = self.net.getUnconnectedOutLayersNames()
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.detections = []
        self.next_detection = 0

    def detect(self, frame, threshold):
        if self.pending is not None and self.pending.done():
            completed = self.pending
            self.pending = None
            self.detections = completed.result()
            self.next_detection = monotonic() + 0.4
        if self.pending is None and monotonic() >= self.next_detection:
            self.pending = self.worker.submit(self._detect, frame.copy(), threshold)
        return self.detections

    def _detect(self, img, conf):
        blob = cv.dnn.blobFromImage(img, 1 / 255.0, (416, 416), swapRB=True, crop=False)
        self.net.setInput(blob)
        outputs = self.net.forward(self.output_layers)
        outputs = np.vstack(outputs)
        return post_process(img, outputs, conf)

    def draw(self, frame, detections):
        for (x, y, width, height), class_id, confidence in detections:
            color = tuple(int(channel) for channel in self.colors[class_id])
            cv.rectangle(frame, (x, y), (x + width, y + height), color, 2)
            label = f"{self.classes[class_id]}: {confidence:.2f}"
            cv.putText(
                frame, label, (max(x, 0), max(y - 5, 12)),
                cv.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
            )

    def close(self):
        self.worker.shutdown(cancel_futures=True)
