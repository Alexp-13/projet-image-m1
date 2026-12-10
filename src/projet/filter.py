import cv2
import numpy as np
from src.projet.face_detection import load_cascade, detect_faces, detect_eyes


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

    @staticmethod
    def overlay_sunglasses(frame):
        FACE_CASCADE_PATH = "./haarcascade_frontalface_alt.xml"
        FACE_CASCADE = load_cascade(FACE_CASCADE_PATH)

        EYE_CASCADE_PATH = "./haarcascade_eye_tree_eyeglasses.xml"
        EYE_CASCADE = load_cascade(EYE_CASCADE_PATH)

        faces = detect_faces(frame, FACE_CASCADE)
        for face_x, face_y, face_width, face_height in faces:
            glasses, center_x, center_y, target_width = detect_eyes(frame, face_x, face_y, face_width, face_height, eye_cascade=EYE_CASCADE)

            source_height, source_width = glasses.shape[:2]
            target_height = max(1, round(target_width * source_height / source_width))
            interpolation = cv2.INTER_AREA if target_width < source_width else cv2.INTER_LINEAR
            resized = cv2.resize(glasses, (target_width, target_height), interpolation=interpolation)

            left = center_x - target_width // 2
            top = center_y - target_height // 2
            x1, y1 = max(0, left), max(0, top)
            x2 = min(frame.shape[1], left + target_width)
            y2 = min(frame.shape[0], top + target_height)
            if x1 >= x2 or y1 >= y2:
                return

            glasses_x1, glasses_y1 = x1 - left, y1 - top
            cropped = resized[
                glasses_y1 : glasses_y1 + y2 - y1,
                glasses_x1 : glasses_x1 + x2 - x1,
            ]
            foreground = cropped[:, :, :3].astype("float32")
            alpha = cropped[:, :, 3:4].astype("float32") / 255.0
            background = frame[y1:y2, x1:x2].astype("float32")
            frame[y1:y2, x1:x2] = (foreground * alpha + background * (1.0 - alpha)).astype(
                "uint8"
            )
        return frame