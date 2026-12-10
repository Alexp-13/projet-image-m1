import cv2
import numpy as np
from src.projet.face_detection import load_cascade, detect_faces


class Filter:
    @staticmethod
    def inverse_colors(frame):
        return cv2.bitwise_not(frame)

    @staticmethod
    def binary_threshold(frame, threshold):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def to_zero(frame, threshold):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, to_zero = cv2.threshold(gray, threshold, 255, cv2.THRESH_TOZERO)
        return cv2.cvtColor(to_zero, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def convolution_2d(frame, kernel_size):
        size = int(kernel_size)
        kernel = np.ones((size, size), dtype=np.float32) / (size ** 2)
        return cv2.filter2D(frame, -1, kernel)

    @staticmethod
    def erosion(frame, kernel_size):
        n = int(kernel_size)
        kernel = np.ones((n, n), np.uint8)
        return cv2.erode(frame, kernel, iterations=1)

    @staticmethod
    def dilation(frame, kernel_size):
        n = int(kernel_size)
        kernel = np.ones((n, n), np.uint8)
        return cv2.dilate(frame, kernel, iterations=1)

    @staticmethod
    def opening(frame, kernel_size):
        n = int(kernel_size)
        kernel = np.ones((n, n), np.uint8)
        return cv2.morphologyEx(frame, cv2.MORPH_OPEN, kernel)

    @staticmethod
    def closing(frame, kernel_size):
        n = int(kernel_size)
        kernel = np.ones((n, n), np.uint8)
        return cv2.morphologyEx(frame, cv2.MORPH_CLOSE, kernel)

    @staticmethod
    def laplacian(frame):
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        img1 = cv2.Laplacian(img, cv2.CV_8U)
        return cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def canny_edge_detection(frame):
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        img1 = cv2.Canny(img, 100, 200)
        return cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def sepia(frame):
        kernel = np.array([
            [0.272, 0.534, 0.131],
            [0.349, 0.686, 0.168],
            [0.393, 0.769, 0.189],
        ], dtype=np.float32)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return cv2.transform(rgb, kernel)

    @staticmethod
    def pencil_sketch(frame):
        _, sketch = cv2.pencilSketch(frame)
        return sketch

    @staticmethod
    def face_filter(frame):
        FACE_CASCADE_PATH = "./haarcascade_frontalface_alt.xml"
        FACE_CASCADE = load_cascade(FACE_CASCADE_PATH)

        faces = detect_faces(frame, FACE_CASCADE)
        filter = cv2.imread("./src/assets/mask2.png", cv2.IMREAD_UNCHANGED)
        for (x, y, w, h) in faces:
            roi = frame[y:y+h, x:x+w]
            filter_resize = cv2.resize(filter, (w, h))
            filtre_bgr = filter_resize[:, :, :3]
            alpha = filter_resize[:, :, 3] / 255.0
            for c in range(3):
                roi[:, :, c] = (alpha * filtre_bgr[:, :, c]) + ((1 - alpha) * roi[:, :, c])
            frame[y:y+h, x:x+w] = roi

        return frame